"""Regression tests for ingestion ownership, asset containment, vision caching, and fingerprints.

The fake store mirrors `PgVectorStore`'s contract: governance is resolved
inside `replace_document_chunks` under one lock (the transaction), an
existing document keeps its recorded governance, and a stored pipeline
fingerprint that differs or is missing reports `changed`.
`tests/integration/test_ingestion_concurrency_pg.py` proves the same
properties against real Postgres.
"""

from __future__ import annotations

import os
import threading
from contextlib import nullcontext
from pathlib import Path

import pytest

from rag.config import load_config
from rag.ingestion.asset_paths import resolve_contained_asset
from rag.ingestion.governance import IngestCallerContext, IngestGovernanceError
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.writer import Writer, vision_cache_prompt_key
from rag.schemas import Chunk, ChunkSpan
from rag.vectorstore.base import (
    DocumentGovernance,
    apply_governance,
    resolve_document_governance,
)
from rag.vision.base import VisionProvider

_TENANT_A = IngestCallerContext(tenant_id="tenant_a")
_TENANT_B = IngestCallerContext(tenant_id="tenant_b")


class _PgLikeStore:
    """In-memory store with `PgVectorStore`'s ownership, fingerprint, and checksum semantics."""

    def __init__(self) -> None:
        self.documents: dict[tuple[str, str], dict] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.image_cache: dict[tuple, str] = {}
        self._tx = threading.Lock()

    def _row(self, document_id: str) -> dict:
        return next(r for r in self.documents.values() if r["id"] == document_id)

    def get_or_create_document_id(self, source, checksum, dataset_id, pipeline_fingerprint=None):
        with self._tx:
            row = self.documents.setdefault(
                (source, dataset_id),
                {
                    "id": f"doc-{len(self.documents) + 1}",
                    "checksum": "",
                    "fp": None,
                    "graph": None,
                    "governance": None,
                },
            )
            changed = row["checksum"] != checksum or (
                pipeline_fingerprint is not None and row["fp"] != pipeline_fingerprint
            )
            return row["id"], changed

    def get_document_governance_record(self, document_id):
        return self._row(document_id)["governance"]

    def get_document_owner_tenant_id(self, document_id):
        stored = self.get_document_governance_record(document_id)
        return stored.tenant_id if stored else None

    def replace_document_chunks(
        self,
        document_id,
        checksum,
        chunks,
        *,
        pipeline_fingerprint=None,
        governance=None,
        on_tenant_mismatch="preserve",
    ):
        with self._tx:
            row = self._row(document_id)
            effective = resolve_document_governance(
                document_id,
                row["governance"],
                governance or DocumentGovernance(),
                on_tenant_mismatch,
            )
            row["checksum"], row["fp"] = checksum, pipeline_fingerprint
            row["governance"] = effective
            self.chunks[document_id] = apply_governance(list(chunks), effective)
            return effective

    def set_document_governance(self, document_id, governance, *, actor, reason):
        with self._tx:
            row = self._row(document_id)
            previous, row["governance"], row["graph"] = row["governance"], governance, None
            self.chunks[document_id] = apply_governance(self.chunks[document_id], governance)
            return previous, governance

    def get_chunks_by_source(self, source, dataset_id, auth=None, limit=None):
        row = self.documents.get((source, dataset_id))
        return list(self.chunks.get(row["id"], [])) if row else []

    def get_graph_checksum(self, document_id):
        return self._row(document_id)["graph"]

    def set_graph_checksum(self, document_id, checksum):
        row = self._row(document_id)
        if row["checksum"] == checksum:
            row["graph"] = checksum

    def get_document_checksums_by_id(self, document_ids, dataset_id):
        return {
            r["id"]: r["checksum"]
            for (_, ds), r in self.documents.items()
            if r["id"] in document_ids and ds == dataset_id
        }

    def graph_projection_lock(self, document_id):
        return nullcontext()

    def list_document_versions(self, dataset_id):
        return []

    def get_cached_image_description(self, image_checksum, provider, model_name, prompt_version):
        return self.image_cache.get((image_checksum, provider, model_name, prompt_version))

    def cache_image_description(
        self, image_checksum, source_path, provider, model_name, prompt_version, description
    ):
        self.image_cache[(image_checksum, provider, model_name, prompt_version)] = description


class _Embedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0]


class _Vision(VisionProvider):
    """Records every image it is shown; optionally fails a set number of calls first."""

    provider_name = "fake"
    model_name = "fake-vision"
    prompt_version = "v1"

    def __init__(self, fail_first: int = 0) -> None:
        self.fail_first = fail_first
        self.calls: list[tuple[Path, str | None]] = []

    def describe_image(self, image_path: Path, alt_text: str | None = None) -> str:
        self.calls.append((image_path, alt_text))
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ConnectionError("vision model unavailable")
        return f"description given alt={alt_text!r}"


def _pipeline(store, *, vision=None, model_name=None, embedder=None):
    config = load_config().model_copy(deep=True)
    if model_name is not None:
        config.embedding.model_name = model_name
    return IngestionPipeline(
        config, vectorstore=store, embedder=embedder or _Embedder(), vision_provider=vision
    )


# --- Finding 1: concurrent cross-tenant first ingestion -----------------------


def test_concurrent_first_ingest_by_two_tenants_cannot_overwrite_each_other(tmp_path: Path):
    """Both callers pass the early owner check before either writes; only one may win."""
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    barrier = threading.Barrier(2, timeout=10)
    original = store.get_document_governance_record

    def owner_check_then_wait(document_id):
        stored = original(document_id)
        barrier.wait()
        return stored

    store.get_document_governance_record = owner_check_then_wait
    outcomes: dict[str, object] = {}

    def ingest(name: str, caller: IngestCallerContext) -> None:
        doc = tmp_path / name / "shared.md"
        doc.parent.mkdir()
        doc.write_text(f"Private policy text owned by {caller.tenant_id}.", encoding="utf-8")
        try:
            outcomes[caller.tenant_id] = pipeline.ingest_file(
                doc, "ds", caller=caller, source_override="uploads/shared.md"
            )
        except IngestGovernanceError as exc:
            outcomes[caller.tenant_id] = exc

    threads = [
        threading.Thread(target=ingest, args=("a", _TENANT_A)),
        threading.Thread(target=ingest, args=("b", _TENANT_B)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    rejected = [t for t, o in outcomes.items() if isinstance(o, IngestGovernanceError)]
    accepted = [t for t, o in outcomes.items() if isinstance(o, dict)]
    assert len(rejected) == 1 and len(accepted) == 1
    (stored,) = store.chunks.values()
    assert {c.metadata.tenant_id for c in stored} == set(accepted)
    assert all(accepted[0] in c.content for c in stored)


# --- Finding 4: unchanged bytes must not skip the ownership check -------------


def test_identical_bytes_from_another_tenant_are_rejected(tmp_path: Path):
    """The unchanged-document shortcut runs the ownership check first."""
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    doc = tmp_path / "shared.md"
    doc.write_text("Identical policy bytes.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds", caller=_TENANT_A)

    with pytest.raises(IngestGovernanceError):
        pipeline.ingest_file(doc, "ds", caller=_TENANT_B)


def test_identical_bytes_from_the_owner_are_still_unchanged(tmp_path: Path):
    """The owner's own identical re-upload stays a no-op."""
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    doc = tmp_path / "shared.md"
    doc.write_text("Identical policy bytes.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds", caller=_TENANT_A)

    assert pipeline.ingest_file(doc, "ds", caller=_TENANT_A)["changed"] is False


# --- Finding 2: image references must stay inside the document directory ------


def _outside_image(tmp_path: Path) -> Path:
    secret = tmp_path / "outside" / "secret.png"
    secret.parent.mkdir()
    secret.write_bytes(b"\x89PNG not-for-this-document")
    return secret


@pytest.mark.parametrize("kind", ["parent", "absolute"])
def test_image_reference_outside_the_document_directory_is_never_read(tmp_path: Path, kind):
    """Neither `..` nor an absolute path lets an image's bytes reach the vision model."""
    secret = _outside_image(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    anchor = "../outside/secret.png" if kind == "parent" else secret.as_posix()
    doc = docs / "doc.md"
    doc.write_text(f"# Report\n\n![diagram]({anchor})\n\nBody text.\n", encoding="utf-8")
    vision = _Vision()
    store = _PgLikeStore()
    pipeline = _pipeline(store, vision=vision)

    raw = _load(doc)
    first = pipeline._document_checksum(doc, raw)
    secret.write_bytes(b"\x89PNG changed")
    assert pipeline._document_checksum(doc, raw) == first
    pipeline.ingest_file(doc, "ds")

    assert vision.calls == []
    assert not any(c.metadata.vision_generated for chunks in store.chunks.values() for c in chunks)


def test_symlink_inside_the_document_directory_cannot_point_outside(tmp_path: Path):
    """A link whose target lies outside the document directory is refused."""
    secret = _outside_image(tmp_path)
    docs = tmp_path / "docs"
    (docs / "images").mkdir(parents=True)
    try:
        os.symlink(secret, docs / "images" / "link.png")
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available to this user")
    doc = docs / "doc.md"
    doc.write_text("# Report\n\n![diagram](images/link.png)\n", encoding="utf-8")
    vision = _Vision()
    _pipeline(_PgLikeStore(), vision=vision).ingest_file(doc, "ds")

    assert vision.calls == []


def test_contained_image_reference_is_still_described(tmp_path: Path):
    """The ordinary `images/x.png` layout keeps working."""
    docs = tmp_path / "docs"
    (docs / "images").mkdir(parents=True)
    (docs / "images" / "chart.png").write_bytes(b"\x89PNG chart")
    doc = docs / "doc.md"
    doc.write_text("# Report\n\n![chart](images/chart.png)\n", encoding="utf-8")
    vision = _Vision()
    _pipeline(_PgLikeStore(), vision=vision).ingest_file(doc, "ds")

    assert len(vision.calls) == 1


@pytest.mark.parametrize(
    "anchor",
    ["../x.png", "a/../../x.png", "/etc/x.png", "C:/x.png", "C:x.png", "\\\\host\\share\\x.png"],
)
def test_resolve_contained_asset_refuses_escaping_references(tmp_path: Path, anchor):
    """Every escaping form is refused before any filesystem access."""
    assert resolve_contained_asset(tmp_path, anchor) is None


def _load(path: Path):
    from rag.loaders.registry import get_loader

    return get_loader(path).load(path)


# --- Finding 8: vision cache key covers alt text and tenant --------------------


def _image_span(alt: str) -> ChunkSpan:
    return ChunkSpan(text=f"![{alt}](chart.png)", content_type="image", source_anchor="chart.png")


def _write_image_doc(writer: Writer, tmp_path: Path, alt: str, tenant: str | None):
    from datetime import UTC, datetime

    from rag.schemas import RawDocument

    now = datetime.now(UTC)
    raw = RawDocument(
        content="x",
        source=str(tmp_path / "doc.md"),
        source_type="markdown",
        created_at=now,
        last_modified=now,
        tenant_id=tenant,
    )
    return writer.write(raw, "doc-1", [_image_span(alt)], dataset_id="ds", asset_base_dir=tmp_path)


def test_same_image_with_different_alt_text_is_described_separately(tmp_path: Path):
    """A description produced for one alt text is never replayed for another."""
    (tmp_path / "chart.png").write_bytes(b"\x89PNG same bytes")
    vision = _Vision()
    writer = Writer(_Embedder(), _PgLikeStore(), vision)

    first = _write_image_doc(writer, tmp_path, "Q3 acquisition target: Contoso", "tenant_a")
    second = _write_image_doc(writer, tmp_path, "Public roadmap", "tenant_a")

    assert len(vision.calls) == 2
    assert first[-1].content != second[-1].content


def test_same_image_and_alt_text_is_not_shared_across_tenants(tmp_path: Path):
    """The cache entry is scoped to the owning tenant."""
    (tmp_path / "chart.png").write_bytes(b"\x89PNG same bytes")
    vision = _Vision()
    writer = Writer(_Embedder(), _PgLikeStore(), vision)

    _write_image_doc(writer, tmp_path, "Architecture", "tenant_a")
    _write_image_doc(writer, tmp_path, "Architecture", "tenant_b")
    _write_image_doc(writer, tmp_path, "Architecture", "tenant_a")

    assert [alt for _, alt in vision.calls] == ["Architecture", "Architecture"]


def test_callerless_reingest_keys_the_vision_cache_to_the_stored_owner(tmp_path: Path):
    """AUDIT-06: enrichment uses the owner the write keeps, not the request's missing tenant."""
    (tmp_path / "chart.png").write_bytes(b"\x89PNG chart")
    doc = tmp_path / "doc.md"
    doc.write_text(
        '---\ntenant_id: "tenant_a"\n---\n\n# Report\n\n![Architecture](chart.png)\n',
        encoding="utf-8",
    )
    store = _PgLikeStore()
    pipeline = _pipeline(store, vision=_Vision())
    pipeline.ingest_file(doc, "ds")
    store.image_cache.clear()

    doc.write_text("# Report v2\n\n![Architecture](chart.png)\n", encoding="utf-8")
    assert pipeline.ingest_file(doc, "ds")["changed"] is True

    expected = vision_cache_prompt_key("v1", "Architecture", "tenant_a")
    assert [key[3] for key in store.image_cache] == [expected]


# --- Finding 9: a transient vision failure is retried --------------------------


def test_vision_failure_is_retried_on_the_next_unchanged_ingest(tmp_path: Path):
    """Once the provider recovers, the failed image is described without editing the file."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "chart.png").write_bytes(b"\x89PNG chart")
    doc = tmp_path / "doc.md"
    doc.write_text("# Report\n\n![chart](images/chart.png)\n", encoding="utf-8")
    store = _PgLikeStore()
    pipeline = _pipeline(store, vision=_Vision(fail_first=1))

    first = pipeline.ingest_file(doc, "ds")
    assert not any(c.metadata.vision_generated for c in store.chunks[first["document_id"]])

    second = pipeline.ingest_file(doc, "ds")
    assert second["changed"] is True
    assert any(c.metadata.vision_generated for c in store.chunks[first["document_id"]])

    assert pipeline.ingest_file(doc, "ds")["changed"] is False


# --- Finding 12: processing configuration changes re-embed unchanged bytes -----


def test_embedding_model_change_reembeds_an_unchanged_file(tmp_path: Path):
    """A same-dimension model swap must not leave old vectors next to new ones."""
    doc = tmp_path / "doc.md"
    doc.write_text("Stable bytes.", encoding="utf-8")
    store = _PgLikeStore()
    _pipeline(store, model_name="model-a").ingest_file(doc, "ds")

    embedder = _Embedder()
    result = _pipeline(store, model_name="model-b", embedder=embedder).ingest_file(doc, "ds")

    assert result["changed"] is True
    assert embedder.calls == 1


def test_unchanged_configuration_keeps_the_unchanged_shortcut(tmp_path: Path):
    """The fingerprint does not defeat ordinary incremental ingestion."""
    doc = tmp_path / "doc.md"
    doc.write_text("Stable bytes.", encoding="utf-8")
    store = _PgLikeStore()
    _pipeline(store).ingest_file(doc, "ds")

    embedder = _Embedder()
    assert _pipeline(store, embedder=embedder).ingest_file(doc, "ds")["changed"] is False
    assert embedder.calls == 0


def test_row_without_a_fingerprint_is_rebuilt_not_assumed_compatible(tmp_path: Path):
    """A row whose build configuration is unknown is re-embedded, never silently kept."""
    doc = tmp_path / "doc.md"
    doc.write_text("Stable bytes.", encoding="utf-8")
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    document_id = pipeline.ingest_file(doc, "ds")["document_id"]
    store._row(document_id)["fp"] = None

    embedder = _Embedder()
    assert _pipeline(store, embedder=embedder).ingest_file(doc, "ds")["changed"] is True
    assert embedder.calls == 1
    assert store._row(document_id)["fp"] == pipeline.pipeline_fingerprint


def test_owner_is_kept_for_a_document_with_no_chunks(tmp_path: Path):
    """An empty document still belongs to its tenant; another tenant cannot claim it."""
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    empty = tmp_path / "a" / "notes.md"
    empty.parent.mkdir()
    empty.write_text("", encoding="utf-8")
    document_id = pipeline.ingest_file(
        empty, "ds", caller=_TENANT_A, source_override="uploads/notes.md"
    )["document_id"]
    assert store.chunks[document_id] == []

    other = tmp_path / "b" / "notes.md"
    other.parent.mkdir()
    other.write_text("Tenant B content.", encoding="utf-8")
    with pytest.raises(IngestGovernanceError):
        pipeline.ingest_file(other, "ds", caller=_TENANT_B, source_override="uploads/notes.md")


def test_fingerprint_tracks_chunking_and_vision_configuration():
    """Chunk size and vision prompt version both change the fingerprint."""
    store = _PgLikeStore()
    base = _pipeline(store).pipeline_fingerprint
    config = load_config().model_copy(deep=True)
    config.chunking.chunk_size += 1
    resized = IngestionPipeline(config, vectorstore=store, embedder=_Embedder())
    vision = _pipeline(store, vision=_Vision())

    assert len({base, resized.pipeline_fingerprint, vision.pipeline_fingerprint}) == 3


# --- SEC-027: re-ingestion never changes recorded governance -------------------

_GOVERNED = (
    '---\ntenant_id: "tenant_a"\nallowed_roles: ["finance"]\nclassification: "restricted"\n---\n\n'
)
_RECORDED = DocumentGovernance(
    tenant_id="tenant_a", allowed_roles=["finance"], classification="restricted"
)


def _governed_upload(tmp_path: Path, store: _PgLikeStore) -> tuple[IngestionPipeline, Path, str]:
    """Upload a tenant_a, finance-only, restricted document through an authenticated caller."""
    pipeline = _pipeline(store)
    doc = tmp_path / "policy.md"
    doc.write_text(_GOVERNED + "Quarterly pricing v1.", encoding="utf-8")
    document_id = pipeline.ingest_file(doc, "ds", caller=_TENANT_A)["document_id"]
    assert store.get_document_governance_record(document_id) == _RECORDED
    return pipeline, doc, document_id


def _stored_chunk_governance(store: _PgLikeStore, document_id: str) -> set[tuple]:
    return {
        (c.metadata.tenant_id, tuple(c.metadata.allowed_roles or ()), c.metadata.classification)
        for c in store.chunks[document_id]
    }


@pytest.mark.parametrize(
    "front_matter",
    [
        "",
        '---\ntenant_id: "tenant_b"\nallowed_roles: []\nclassification: "public"\n---\n\n',
    ],
    ids=["no-front-matter", "conflicting-front-matter"],
)
def test_callerless_reingest_keeps_recorded_governance(tmp_path: Path, front_matter: str):
    """CLI/scheduler re-ingest of changed bytes cannot clear or reassign governance."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)

    doc.write_text(front_matter + "Quarterly pricing v2.", encoding="utf-8")
    result = pipeline.ingest_file(doc, "ds")

    assert result["changed"] is True
    assert store.get_document_governance_record(document_id) == _RECORDED
    assert _stored_chunk_governance(store, document_id) == {
        ("tenant_a", ("finance",), "restricted")
    }
    assert all("v2" in c.content for c in store.chunks[document_id])


def test_owner_reupload_updates_content_but_not_roles_or_classification(tmp_path: Path):
    """The authenticated owner changes content; widening roles needs the admin operation."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)

    doc.write_text("Quarterly pricing v2, no front matter.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds", caller=_TENANT_A)

    assert store.get_document_governance_record(document_id) == _RECORDED
    assert _stored_chunk_governance(store, document_id) == {
        ("tenant_a", ("finance",), "restricted")
    }


def test_support_role_reupload_without_a_tenant_keeps_the_owner(tmp_path: Path):
    """A privileged caller's own tenant is not stamped onto another tenant's document."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)
    support = IngestCallerContext(tenant_id="support", is_privileged=True)

    doc.write_text("Corrected pricing.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds", caller=support)

    assert store.get_document_governance_record(document_id) == _RECORDED


def test_support_role_cannot_reassign_an_owner_through_front_matter(tmp_path: Path):
    """Naming a different tenant explicitly is refused; ownership moves only by admin action."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)
    support = IngestCallerContext(tenant_id="support", is_privileged=True)

    doc.write_text('---\ntenant_id: "tenant_b"\n---\n\nMoved.', encoding="utf-8")
    with pytest.raises(IngestGovernanceError):
        pipeline.ingest_file(doc, "ds", caller=support)

    assert store.get_document_governance_record(document_id) == _RECORDED
    assert all("v1" in c.content for c in store.chunks[document_id])


def test_tenant_cannot_claim_a_shared_document(tmp_path: Path):
    """A shared (tenant-less) document stays shared; a tenant upload cannot make it private."""
    store = _PgLikeStore()
    pipeline = _pipeline(store)
    doc = tmp_path / "handbook.md"
    doc.write_text("Shared handbook.", encoding="utf-8")
    document_id = pipeline.ingest_file(doc, "ds")["document_id"]

    doc.write_text("Shared handbook, edited by tenant A.", encoding="utf-8")
    with pytest.raises(IngestGovernanceError):
        pipeline.ingest_file(doc, "ds", caller=_TENANT_A)

    assert store.get_document_governance_record(document_id) == DocumentGovernance()


def test_admin_change_is_kept_by_later_callerless_reingest(tmp_path: Path):
    """After the audited administrative change, ingestion keeps the new governance."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)
    moved = DocumentGovernance(tenant_id="tenant_b", allowed_roles=None, classification="internal")
    store.set_document_governance(document_id, moved, actor="ops", reason="contract transfer")

    doc.write_text(_GOVERNED + "Quarterly pricing v3.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds")

    assert store.get_document_governance_record(document_id) == moved
    assert _stored_chunk_governance(store, document_id) == {("tenant_b", (), "internal")}


def test_concurrent_callerless_and_owner_reingest_never_unowns_the_document(tmp_path: Path):
    """A scheduler re-ingest racing the owner's re-upload leaves tenant_a's governance in place."""
    store = _PgLikeStore()
    pipeline, doc, document_id = _governed_upload(tmp_path, store)
    barrier = threading.Barrier(2, timeout=10)
    original = store.replace_document_chunks

    def replace_after_both_built(*args, **kwargs):
        barrier.wait()
        return original(*args, **kwargs)

    store.replace_document_chunks = replace_after_both_built
    scheduler_copy = tmp_path / "scan" / "policy.md"
    scheduler_copy.parent.mkdir()
    scheduler_copy.write_text("Scheduler copy without front matter.", encoding="utf-8")
    doc.write_text(_GOVERNED + "Owner copy v2.", encoding="utf-8")
    errors: list[BaseException] = []

    def run(fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(
            target=run, args=(lambda: pipeline.ingest_file(doc, "ds", caller=_TENANT_A),)
        ),
        threading.Thread(
            target=run,
            args=(lambda: pipeline.ingest_file(scheduler_copy, "ds", source_override=str(doc)),),
        ),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []
    assert store.get_document_governance_record(document_id) == _RECORDED
    assert _stored_chunk_governance(store, document_id) == {
        ("tenant_a", ("finance",), "restricted")
    }
