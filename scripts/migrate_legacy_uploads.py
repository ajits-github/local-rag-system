"""Move documents uploaded before per-dataset upload directories into their dataset's directory.

Dry run unless `--apply`. Keeps every `document_id`, chunk, and embedding;
only the stored `source` path and the physical file location change. Files
are copied, never moved or deleted, and a file is copied only when its bytes
match the document's stored checksum.

Usage:
    python scripts/migrate_legacy_uploads.py [--config PATH] [--apply]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import psycopg2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.config import AppConfig, load_config  # noqa: E402
from rag.ingestion.asset_paths import resolve_contained_asset  # noqa: E402
from rag.ingestion.upload_paths import dataset_upload_dir  # noqa: E402

DEFAULT_UPLOAD_DIR = Path("data/uploads")


def _copy(src: Path, dest: Path) -> None:
    """Copy `src` to `dest` via a temporary sibling, so `dest` is never half-written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.migrating")
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)


def _plan_assets(
    anchors: list[str], old_dir: Path, new_dir: Path, file_outcome: str
) -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """Split a document's asset anchors into `(anchor, src, dest)` copies and quarantined anchors.

    Nothing is copied for a document whose own bytes failed verification,
    since its shared assets may belong to another upload. An anchor that
    does not stay inside both directories is quarantined, never copied.
    """
    verified = file_outcome in ("copied", "would_copy")
    copies: list[tuple[str, Path, Path]] = []
    quarantined: list[str] = []
    for anchor in anchors:
        src = resolve_contained_asset(old_dir, anchor)
        dest = resolve_contained_asset(new_dir, anchor)
        if src is None or dest is None:
            quarantined.append(anchor)
        elif not src.is_file() or dest.exists():
            continue
        elif verified:
            copies.append((anchor, src, dest))
        else:
            quarantined.append(anchor)
    return copies, quarantined


def migrate(
    config: AppConfig, *, apply: bool, upload_dir: Path = DEFAULT_UPLOAD_DIR
) -> list[dict[str, Any]]:
    """Plan (and with `apply`, perform) the move of every legacy upload document.

    A legacy upload is a document whose `source` sits directly in
    `upload_dir`. Each document is reported with one `file` outcome:
    `copied`/`would_copy` (bytes match its checksum), `foreign_bytes` (the
    shared file now holds another upload's bytes, or vision folded image
    digests into the checksum; re-upload the original), or `missing`.
    Assets are copied only for a verified document and only when the
    reference stays inside both directories; any other existing asset is
    listed under `assets_quarantined` for manual review and not copied.

    Parameters
    ----------
    config : AppConfig
        Application configuration (database and table names, graph settings).
    apply : bool
        When False, only report. When True, copy verified files and referenced
        assets, then rewrite `documents.source` and `chunks.source` in one
        transaction per document.
    upload_dir : Path, optional
        The API's upload root (`api/routers/ingest.py:UPLOAD_DIR`).

    Returns
    -------
    list[dict[str, Any]]
        One report entry per legacy document.
    """
    upload_root = upload_dir.resolve()
    documents, chunks = config.vectorstore.documents_table, config.vectorstore.chunks_table
    report: list[dict[str, Any]] = []
    conn = psycopg2.connect(config.database_url())
    try:
        with conn, conn.cursor() as cur:
            cur.execute(f"SELECT document_id::text, dataset_id, source, checksum FROM {documents}")
            rows = cur.fetchall()
        for document_id, dataset_id, source, checksum in rows:
            old = Path(source.replace("\\", "/"))
            if old.resolve().parent != upload_root:
                continue
            new = dataset_upload_dir(dataset_id, upload_dir) / old.name
            entry: dict[str, Any] = {
                "document_id": document_id,
                "dataset_id": dataset_id,
                "from": source,
                "to": str(new),
            }
            report.append(entry)
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT 1 FROM {documents} WHERE source = %s AND dataset_id = %s",
                    (str(new), dataset_id),
                )
                if cur.fetchone():
                    entry["status"] = "conflict_target_exists"
                    continue
                cur.execute(
                    f"""SELECT DISTINCT source_anchor FROM {chunks}
                        WHERE document_id = %s AND source_anchor IS NOT NULL""",
                    (document_id,),
                )
                anchors = sorted(row[0] for row in cur.fetchall())
            if not old.is_file():
                entry["file"] = "missing"
            elif hashlib.sha256(old.read_bytes()).hexdigest() != checksum:
                entry["file"] = "foreign_bytes"
            else:
                entry["file"] = "copied" if apply else "would_copy"
            assets, quarantined = _plan_assets(anchors, old.parent, new.parent, entry["file"])
            entry["assets_unverified"] = [anchor for anchor, _, _ in assets]
            entry["assets_quarantined"] = quarantined
            entry["status"] = "migrated" if apply else "planned"
            if not apply:
                continue
            if entry["file"] == "copied":
                _copy(old, new)
            for _, src, dest in assets:
                _copy(src, dest)
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {documents} SET source = %s WHERE document_id = %s",
                    (str(new), document_id),
                )
                cur.execute(
                    f"UPDATE {chunks} SET source = %s WHERE document_id = %s",
                    (str(new), document_id),
                )
            if config.graph.enabled:
                _update_graph_source(config, document_id, str(new))
    finally:
        conn.close()
    return report


def _update_graph_source(config: AppConfig, document_id: str, source: str) -> None:
    """Keep the graph `Document` node's display `source` in step; failures only warn."""
    from rag.graph.client import Neo4jClient

    client = Neo4jClient(config)
    try:
        client.run_write(
            "MATCH (d:Document {document_id: $id}) SET d.source = $source",
            {"id": document_id, "source": source},
        )
    except Exception as exc:
        print(f"warning: graph source not updated for {document_id}: {exc}", file=sys.stderr)
    finally:
        client.close()


def main() -> None:
    """CLI entrypoint: print one JSON line per legacy document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--apply", action="store_true", help="Perform the migration.")
    parser.add_argument("--upload-dir", type=Path, default=DEFAULT_UPLOAD_DIR)
    args = parser.parse_args()
    config = load_config(args.config) if args.config else load_config()
    for entry in migrate(config, apply=args.apply, upload_dir=args.upload_dir):
        print(json.dumps(entry))


if __name__ == "__main__":
    main()
