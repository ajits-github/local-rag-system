"""Change one document's owner tenant, allowed roles, or classification.

The only supported way to change governance on an existing document;
ingestion never does. Dry run unless `--apply`. Each applied change is
written to the `document_governance_audit` table and the audit log.
Authorization is operational: the operator needs this host's database
credentials. There is no API route for it.

Usage:
    python scripts/set_document_governance.py (--document-id ID | --dataset-id DS --source PATH)
        [--tenant-id T | --shared] [--allowed-roles a,b | --no-role-restriction]
        [--classification C] --actor NAME --reason TEXT [--apply]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import psycopg2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.config import AppConfig, load_config  # noqa: E402
from rag.factory import build_vectorstore  # noqa: E402
from rag.vectorstore.base import DocumentGovernance  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--document-id")
    target.add_argument("--source", help="Stored source path; requires --dataset-id.")
    parser.add_argument("--dataset-id")
    tenant = parser.add_mutually_exclusive_group()
    tenant.add_argument("--tenant-id")
    tenant.add_argument("--shared", action="store_true", help="Remove the owner tenant.")
    roles = parser.add_mutually_exclusive_group()
    roles.add_argument("--allowed-roles", help="Comma-separated role list.")
    roles.add_argument("--no-role-restriction", action="store_true")
    parser.add_argument("--classification")
    parser.add_argument("--actor", required=True, help="Operator identity for the audit trail.")
    parser.add_argument("--reason", required=True, help="Justification for the audit trail.")
    parser.add_argument("--apply", action="store_true", help="Perform the change.")
    args = parser.parse_args(argv)
    if args.source and not args.dataset_id:
        parser.error("--source requires --dataset-id")
    return args


def _proposed(current: DocumentGovernance | None, args: argparse.Namespace) -> DocumentGovernance:
    """Apply the requested field changes to `current`, keeping fields not named."""
    base = current or DocumentGovernance()
    update: dict[str, object] = {}
    if args.shared:
        update["tenant_id"] = None
    elif args.tenant_id is not None:
        update["tenant_id"] = args.tenant_id
    if args.no_role_restriction:
        update["allowed_roles"] = None
    elif args.allowed_roles is not None:
        update["allowed_roles"] = [r.strip() for r in args.allowed_roles.split(",") if r.strip()]
    if args.classification is not None:
        update["classification"] = args.classification
    return base.model_copy(update=update)


def _lookup_document_id(config: AppConfig, dataset_id: str, source: str) -> str | None:
    """Resolve `(source, dataset_id)` from the documents table, including chunkless documents."""
    conn = psycopg2.connect(config.database_url())
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT document_id::text FROM {config.vectorstore.documents_table} "
                "WHERE source = %s AND dataset_id = %s",
                (source, dataset_id),
            )
            row = cur.fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: print the current and proposed governance as JSON; apply if asked."""
    args = _parse_args(argv)
    config = load_config(args.config) if args.config else load_config()
    store = build_vectorstore(config)
    document_id = args.document_id or _lookup_document_id(config, args.dataset_id, args.source)
    if document_id is None:
        print(f"no document {args.source!r} in dataset {args.dataset_id!r}", file=sys.stderr)
        return 2
    current = store.get_document_governance_record(document_id)
    proposed = _proposed(current, args)
    report = {
        "document_id": document_id,
        "previous": current.model_dump() if current else None,
        "new": proposed.model_dump(),
        "applied": False,
    }
    if args.apply:
        store.set_document_governance(document_id, proposed, actor=args.actor, reason=args.reason)
        report["applied"] = True
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
