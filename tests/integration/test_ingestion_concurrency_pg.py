"""Postgres-backed proof of ingestion ownership, projection fencing, and fingerprint semantics.

Uses a fixed-vector embedder so only Postgres is required (no Ollama, no
embedding model). Each test writes synthetic Markdown into its own
disposable dataset and deletes that dataset afterwards.
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import pytest

from rag.api.routers.ingest import _install_if_current
from rag.factory import build_vectorstore
from rag.ingestion.governance import IngestCallerContext, IngestGovernanceError
from rag.ingestion.pipeline import IngestionPipeline


class _FixedEmbedder:
    """Returns a constant unit vector of the configured dimension."""

    def __init__(self, dimension: int) -> None:
        self._vector = [1.0] + [0.0] * (dimension - 1)

    def embed_documents(self, texts):
        return [list(self._vector) for _ in texts]

    def embed_query(self, text):
        return list(self._vector)


@pytest.fixture
def store_and_dataset(require_postgres, config):
    """Yield a real `PgVectorStore` and a disposable dataset id, deleted afterwards."""
    store = build_vectorstore(config)
    dataset_id = f"pytest-concurrency-{uuid.uuid4()}"
    yield store, dataset_id
    store.delete_dataset(dataset_id)


def _pipeline(config, store, model_name: str | None = None) -> IngestionPipeline:
    local = config.model_copy(deep=True)
    if model_name is not None:
        local.embedding.model_name = model_name
    return IngestionPipeline(
        local, vectorstore=store, embedder=_FixedEmbedder(local.embedding.dimension)
    )


def test_concurrent_cross_tenant_first_ingest_is_serialized_by_postgres(
    config, store_and_dataset, tmp_path: Path
):
    """Both tenants pass the early check before either writes; Postgres lets only one win."""
    store, dataset_id = store_and_dataset
    pipeline = _pipeline(config, store)
    barrier = threading.Barrier(2, timeout=20)
    original = store.get_document_governance_record

    def owner_check_then_wait(document_id):
        stored = original(document_id)
        barrier.wait()
        return stored

    store.get_document_governance_record = owner_check_then_wait
    outcomes: dict[str, object] = {}

    def ingest(tenant: str) -> None:
        doc = tmp_path / tenant / "shared.md"
        doc.parent.mkdir()
        doc.write_text(f"Confidential pricing owned by {tenant}.", encoding="utf-8")
        try:
            outcomes[tenant] = pipeline.ingest_file(
                doc,
                dataset_id,
                caller=IngestCallerContext(tenant_id=tenant),
                source_override="uploads/shared.md",
            )
        except IngestGovernanceError as exc:
            outcomes[tenant] = exc

    threads = [threading.Thread(target=ingest, args=(t,)) for t in ("tenant_a", "tenant_b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    store.get_document_governance_record = original

    accepted = [t for t, o in outcomes.items() if isinstance(o, dict)]
    rejected = [t for t, o in outcomes.items() if isinstance(o, IngestGovernanceError)]
    assert len(accepted) == 1 and len(rejected) == 1
    chunks = store.get_chunks_by_source("uploads/shared.md", dataset_id)
    assert {c.metadata.tenant_id for c in chunks} == set(accepted)
    assert all(accepted[0] in c.content for c in chunks)


def test_graph_checksum_only_advances_for_the_current_revision(
    config, store_and_dataset, tmp_path: Path
):
    """`set_graph_checksum` with a superseded checksum is a no-op."""
    store, dataset_id = store_and_dataset
    doc = tmp_path / "doc.md"
    doc.write_text("Revision one.", encoding="utf-8")
    pipeline = _pipeline(config, store)
    document_id = pipeline.ingest_file(doc, dataset_id)["document_id"]
    current = store.get_document_checksums_by_id([document_id], dataset_id)[document_id]

    store.set_graph_checksum(document_id, "0" * 64)
    assert store.get_graph_checksum(document_id) is None

    store.set_graph_checksum(document_id, current)
    assert store.get_graph_checksum(document_id) == current

    # Same bytes, but a projection built under another processing configuration.
    store.set_graph_checksum(
        document_id, current, pipeline_fingerprint="stale-fp", graph_revision="stale"
    )
    assert store.get_graph_checksum(document_id) == current
    store.set_graph_checksum(
        document_id,
        current,
        pipeline_fingerprint=pipeline.pipeline_fingerprint,
        graph_revision="fresh",
    )
    assert store.get_graph_checksum(document_id) == "fresh"


def test_graph_projection_lock_excludes_a_second_holder(store_and_dataset):
    """A second holder of one document's projection lock waits for the first to release it."""
    store, _ = store_and_dataset
    document_id = str(uuid.uuid4())
    order: list[str] = []
    first_holds = threading.Event()

    def first():
        with store.graph_projection_lock(document_id):
            order.append("first-acquired")
            first_holds.set()
            time.sleep(0.5)
            order.append("first-released")

    def second():
        first_holds.wait(10)
        with store.graph_projection_lock(document_id):
            order.append("second-acquired")

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert order == ["first-acquired", "first-released", "second-acquired"]


def test_pipeline_fingerprint_change_and_unknown_fingerprint_rebuild(
    config, store_and_dataset, tmp_path: Path
):
    """A changed model re-embeds, and a row with no stored fingerprint is rebuilt, not adopted."""
    store, dataset_id = store_and_dataset
    doc = tmp_path / "doc.md"
    doc.write_text("Stable bytes.", encoding="utf-8")
    model_a = _pipeline(config, store, model_name="model-a")
    document_id = model_a.ingest_file(doc, dataset_id)["document_id"]

    assert model_a.ingest_file(doc, dataset_id)["changed"] is False
    model_b = _pipeline(config, store, model_name="model-b")
    assert model_b.ingest_file(doc, dataset_id)["changed"] is True
    assert model_b.ingest_file(doc, dataset_id)["changed"] is False

    _execute(
        store,
        f"UPDATE {config.vectorstore.documents_table} SET pipeline_fingerprint = NULL "
        "WHERE document_id = %s",
        (document_id,),
    )
    # A legacy row built with an unknown model must not be treated as compatible.
    assert model_b.ingest_file(doc, dataset_id)["changed"] is True
    fingerprints = store.get_document_pipeline_fingerprints(dataset_id)
    assert fingerprints[str(doc)] == model_b.pipeline_fingerprint


def _execute(store, sql, params=()):
    with store._connection() as conn, conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall() if cur.description else None


def test_owner_survives_a_document_with_no_chunks(config, store_and_dataset, tmp_path: Path):
    """An empty document's owner is recorded on its row, so another tenant cannot claim it."""
    store, dataset_id = store_and_dataset
    pipeline = _pipeline(config, store)
    empty = tmp_path / "a" / "notes.md"
    empty.parent.mkdir()
    empty.write_text("", encoding="utf-8")
    result = pipeline.ingest_file(
        empty,
        dataset_id,
        caller=IngestCallerContext(tenant_id="tenant_a"),
        source_override="uploads/notes.md",
    )
    assert store.get_chunks_by_source("uploads/notes.md", dataset_id) == []
    assert store.get_document_owner_tenant_id(result["document_id"]) == "tenant_a"

    other = tmp_path / "b" / "notes.md"
    other.parent.mkdir()
    other.write_text("Tenant B content.", encoding="utf-8")
    with pytest.raises(IngestGovernanceError):
        pipeline.ingest_file(
            other,
            dataset_id,
            caller=IngestCallerContext(tenant_id="tenant_b"),
            source_override="uploads/notes.md",
        )
    assert store.get_chunks_by_source("uploads/notes.md", dataset_id) == []


def test_schema_migration_backfills_governance_and_is_idempotent(
    config, store_and_dataset, tmp_path: Path
):
    """Re-running `init_db`'s SQL records a pre-upgrade row's governance from its chunks."""
    import importlib.util

    store, dataset_id = store_and_dataset
    doc = tmp_path / "doc.md"
    doc.write_text(
        '---\nallowed_roles: ["finance"]\nclassification: "restricted"\n---\n\nOwned content.',
        encoding="utf-8",
    )
    document_id = _pipeline(config, store).ingest_file(
        doc, dataset_id, caller=IngestCallerContext(tenant_id="tenant_a")
    )["document_id"]
    table = config.vectorstore.documents_table
    _execute(
        store,
        f"""UPDATE {table} SET owner_tenant_id = NULL, allowed_roles = NULL,
            classification = NULL, governance_recorded = FALSE WHERE document_id = %s""",
        (document_id,),
    )

    spec = importlib.util.spec_from_file_location(
        "init_db", Path(__file__).parents[2] / "scripts" / "init_db.py"
    )
    init_db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(init_db)
    sql = init_db.build_schema_sql(
        documents_table=table,
        chunks_table=config.vectorstore.chunks_table,
        dimension=config.embedding.dimension,
    )
    before = _execute(
        store,
        f"SELECT checksum, pipeline_fingerprint FROM {table} WHERE document_id = %s",
        (document_id,),
    )
    for _ in range(2):
        _execute(store, sql)

    after = _execute(
        store,
        f"""SELECT checksum, pipeline_fingerprint, owner_tenant_id, allowed_roles,
                classification, governance_recorded
            FROM {table} WHERE document_id = %s""",
        (document_id,),
    )
    assert after[0][:2] == before[0]
    assert after[0][2:] == ("tenant_a", ["finance"], "restricted", True)


# --- SEC-027: fail-closed governance on re-ingestion ---------------------------

_GOVERNED = (
    '---\ntenant_id: "tenant_a"\nallowed_roles: ["finance"]\nclassification: "restricted"\n---\n\n'
)


def _recorded():
    from rag.vectorstore.base import DocumentGovernance

    return DocumentGovernance(
        tenant_id="tenant_a", allowed_roles=["finance"], classification="restricted"
    )


def _chunk_governance(store, document_id):
    rows = _execute(
        store,
        "SELECT DISTINCT tenant_id, allowed_roles, classification FROM "
        f"{store._chunks_table} WHERE document_id = %s",
        (document_id,),
    )
    return {(t, tuple(r or ()), c) for t, r, c in rows}


def _visible(store, dataset_id, document_id, tenant_id, roles):
    """Whether a search as `tenant_id` with `roles` returns any chunk of `document_id`."""
    from rag.retrieval.authorization import AuthorizationContext

    auth = AuthorizationContext(tenant_id=tenant_id, roles=roles)
    vector = _FixedEmbedder(_store_dimension(store)).embed_query("")
    results = store.search(vector, 50, filters={"dataset_id": dataset_id}, auth=auth)
    return any(r.chunk.metadata.document_id == document_id for r in results)


def _store_dimension(store):
    """Embedding dimension of the stored chunks."""
    return _execute(store, f"SELECT vector_dims(embedding) FROM {store._chunks_table} LIMIT 1")[0][
        0
    ]


def _governed_upload(config, store, dataset_id, path: Path) -> str:
    path.write_text(_GOVERNED + "Quarterly pricing v1.", encoding="utf-8")
    result = _pipeline(config, store).ingest_file(
        path, dataset_id, caller=IngestCallerContext(tenant_id="tenant_a")
    )
    return result["document_id"]


def test_callerless_reingest_keeps_governance_and_tenant_isolation(
    config, store_and_dataset, tmp_path: Path
):
    """A caller-less re-ingest without front matter keeps the owner, roles, and classification."""
    store, dataset_id = store_and_dataset
    doc = tmp_path / "policy.md"
    document_id = _governed_upload(config, store, dataset_id, doc)

    doc.write_text("Quarterly pricing v2.", encoding="utf-8")
    assert _pipeline(config, store).ingest_file(doc, dataset_id)["changed"] is True

    assert store.get_document_governance_record(document_id) == _recorded()
    assert _chunk_governance(store, document_id) == {("tenant_a", ("finance",), "restricted")}
    assert _visible(store, dataset_id, document_id, "tenant_a", ["finance"])
    assert not _visible(store, dataset_id, document_id, "tenant_a", ["engineering"])
    assert not _visible(store, dataset_id, document_id, "tenant_b", ["finance"])


def test_cli_and_scheduler_reingest_keep_an_uploaded_documents_owner(
    config, store_and_dataset, tmp_path: Path
):
    """`ingest_path` and `scan_source` re-ingest under no caller and keep the recorded owner."""
    from rag.config import ScanSourceConfig, ScheduledScanConfig
    from rag.ingestion.scheduler import scan_source

    store, dataset_id = store_and_dataset
    root = tmp_path / "kb"
    root.mkdir()
    doc = root / "policy.md"
    document_id = _governed_upload(config, store, dataset_id, doc)
    pipeline = _pipeline(config, store)

    doc.write_text("Edited through the CLI.", encoding="utf-8")
    pipeline.ingest_path(root, dataset_id)
    assert _chunk_governance(store, document_id) == {("tenant_a", ("finance",), "restricted")}

    doc.write_text("Edited and picked up by the scheduler.", encoding="utf-8")
    scan_config = ScheduledScanConfig(
        enabled=True, state_dir=str(tmp_path / "state"), settle_seconds=0
    )
    scan_source(
        pipeline, ScanSourceConfig(path=str(root), dataset_id=dataset_id), scan_config, [".md"]
    )
    chunks = store.get_chunks_by_source(str(doc), dataset_id)
    assert chunks and all("scheduler" in c.content for c in chunks)
    assert store.get_document_governance_record(document_id) == _recorded()
    assert _chunk_governance(store, document_id) == {("tenant_a", ("finance",), "restricted")}


def test_admin_change_is_audited_and_never_reverted_by_a_concurrent_reingest(
    config, store_and_dataset, tmp_path: Path
):
    """Whichever commits first, the administrative change is the governance left in place."""
    from rag.vectorstore.base import DocumentGovernance

    store, dataset_id = store_and_dataset
    doc = tmp_path / "policy.md"
    document_id = _governed_upload(config, store, dataset_id, doc)
    pipeline = _pipeline(config, store)
    moved = DocumentGovernance(tenant_id="tenant_b", allowed_roles=None, classification="internal")
    original = store.replace_document_chunks
    try:
        for i in range(4):
            barrier = threading.Barrier(2, timeout=20)

            def replace_together(*args, _barrier=barrier, **kwargs):
                _barrier.wait()
                return original(*args, **kwargs)

            store.replace_document_chunks = replace_together
            doc.write_text(_GOVERNED + f"Revision {i + 2}.", encoding="utf-8")
            errors: list[BaseException] = []

            def reingest(errors=errors):
                try:
                    pipeline.ingest_file(doc, dataset_id)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            def admin(_barrier=barrier, errors=errors):
                try:
                    _barrier.wait()
                    store.set_document_governance(
                        document_id, moved, actor="pytest-operator", reason="transfer"
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=reingest), threading.Thread(target=admin)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
            assert errors == []
            assert store.get_document_governance_record(document_id) == moved
            assert _chunk_governance(store, document_id) == {("tenant_b", (), "internal")}
    finally:
        store.replace_document_chunks = original

    assert not _visible(store, dataset_id, document_id, "tenant_a", ["finance"])
    assert _visible(store, dataset_id, document_id, "tenant_b", [])
    audit = _execute(
        store,
        "SELECT actor, reason, previous->>'tenant_id', new->>'tenant_id' "
        "FROM document_governance_audit WHERE document_id = %s ORDER BY audit_id",
        (document_id,),
    )
    _execute(store, "DELETE FROM document_governance_audit WHERE document_id = %s", (document_id,))
    assert len(audit) == 4
    assert audit[0] == ("pytest-operator", "transfer", "tenant_a", "tenant_b")
    assert store.get_graph_checksum(document_id) is None


def test_admin_change_requires_actor_and_reason(config, store_and_dataset, tmp_path: Path):
    """An unattributed governance change is refused before anything is written."""
    from rag.vectorstore.base import DocumentGovernance

    store, dataset_id = store_and_dataset
    document_id = _governed_upload(config, store, dataset_id, tmp_path / "policy.md")
    with pytest.raises(ValueError):
        store.set_document_governance(document_id, DocumentGovernance(), actor="pytest", reason=" ")
    assert store.get_document_governance_record(document_id) == _recorded()


# --- Graph publication ordering under genuinely concurrent ingestions ----------


def _graph_pipeline(config, store):
    from rag.graph.client import Neo4jClient

    graphed = config.model_copy(deep=True)
    graphed.graph.enabled = True
    graphed.graph.extraction.enabled = True
    graphed.graph.extraction.llm_extraction_enabled = False
    client = Neo4jClient(graphed)
    pipeline = IngestionPipeline(
        graphed,
        vectorstore=store,
        embedder=_FixedEmbedder(graphed.embedding.dimension),
        graph_client=client,
    )
    return pipeline, client


def _two_revisions(tmp_path: Path) -> tuple[Path, Path, str, str]:
    import hashlib

    v1, v2 = tmp_path / "v1" / "policy.md", tmp_path / "v2" / "policy.md"
    for path, body in ((v1, "Retention is 30 days."), (v2, "Retention is 90 days.")):
        path.parent.mkdir()
        path.write_text(body, encoding="utf-8")
    return v1, v2, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in (v1, v2))


def _graph_state(store, client, dataset_id, document_id):
    rows = client.run_read(
        "MATCH (d:Document {document_id: $id}) RETURN d.checksum AS checksum", {"id": document_id}
    )
    return store.get_graph_checksum(document_id), [r["checksum"] for r in rows]


def _wait_for_commit(store, dataset_id, checksum, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if checksum in store.get_document_checksums(dataset_id).values():
            return
        time.sleep(0.05)
    raise AssertionError("newer revision never committed")


@pytest.fixture
def graph_dataset(require_postgres, require_neo4j, config):
    """Yield a real store and a disposable dataset id; delete its rows and graph facts after."""
    store = build_vectorstore(config)
    dataset_id = f"pytest-graph-order-{uuid.uuid4()}"
    yield store, dataset_id
    store.delete_dataset(dataset_id)
    from rag.graph.client import Neo4jClient

    client = Neo4jClient(config)
    try:
        client.run_write("MATCH (n) WHERE n.dataset_id = $ds DETACH DELETE n", {"ds": dataset_id})
    finally:
        client.close()


def test_newer_revision_waits_for_an_in_flight_projection_then_wins(
    config, graph_dataset, tmp_path
):
    """V1 is mid-projection when V2 commits: V2 blocks on the lock, then publishes last."""
    store, dataset_id = graph_dataset
    pipeline, client = _graph_pipeline(config, store)
    v1, v2, c1, c2 = _two_revisions(tmp_path)
    order: list[str] = []
    v1_inside, release_v1 = threading.Event(), threading.Event()
    project = pipeline._project_document

    def recording_project(raw, document_id, ds, category, checksum, chunks, fingerprint):
        label = "v1" if checksum == c1 else "v2"
        order.append(f"{label}-start")
        if label == "v1":
            v1_inside.set()
            release_v1.wait(30)
        stats = project(raw, document_id, ds, category, checksum, chunks, fingerprint)
        order.append(f"{label}-end")
        return stats

    pipeline._project_document = recording_project
    results: dict[str, dict] = {}

    def ingest(label, path):
        results[label] = pipeline.ingest_file(path, dataset_id, source_override="docs/policy.md")

    try:
        first = threading.Thread(target=ingest, args=("v1", v1))
        first.start()
        assert v1_inside.wait(30)
        second = threading.Thread(target=ingest, args=("v2", v2))
        second.start()
        _wait_for_commit(store, dataset_id, c2)
        time.sleep(1.0)
        assert second.is_alive(), "V2 should be waiting on V1's projection lock"
        assert order == ["v1-start"]
        release_v1.set()
        first.join(60)
        second.join(60)

        assert order == ["v1-start", "v1-end", "v2-start", "v2-end"]
        document_id = results["v2"]["document_id"]
        expected = pipeline._graph_revision(c2, pipeline.pipeline_fingerprint)
        assert _graph_state(store, client, dataset_id, document_id) == (expected, [c2])
    finally:
        release_v1.set()
        client.close()


def test_late_older_revision_skips_publication_after_newer_one(config, graph_dataset, tmp_path):
    """V1 commits, stalls before the graph stage, V2 completes; V1 must not republish."""
    store, dataset_id = graph_dataset
    pipeline, client = _graph_pipeline(config, store)
    v1, v2, c1, c2 = _two_revisions(tmp_path)
    v1_waiting, release_v1 = threading.Event(), threading.Event()
    projected: list[str] = []
    project = pipeline._project_document
    lock = store.graph_projection_lock

    def stall_v1_before_lock(document_id):
        if threading.current_thread().name == "v1":
            v1_waiting.set()
            release_v1.wait(30)
        return lock(document_id)

    def recording_project(raw, document_id, ds, category, checksum, chunks, fingerprint):
        projected.append("v1" if checksum == c1 else "v2")
        return project(raw, document_id, ds, category, checksum, chunks, fingerprint)

    store.graph_projection_lock = stall_v1_before_lock
    pipeline._project_document = recording_project
    try:
        first = threading.Thread(
            target=pipeline.ingest_file,
            name="v1",
            args=(v1, dataset_id),
            kwargs={"source_override": "docs/policy.md"},
        )
        first.start()
        assert v1_waiting.wait(30)
        result = pipeline.ingest_file(v2, dataset_id, source_override="docs/policy.md")
        release_v1.set()
        first.join(60)

        assert projected == ["v2"]
        expected = pipeline._graph_revision(c2, pipeline.pipeline_fingerprint)
        assert _graph_state(store, client, dataset_id, result["document_id"]) == (expected, [c2])
    finally:
        release_v1.set()
        client.close()


def test_legacy_upload_migration_keeps_identity_and_never_copies_foreign_bytes(
    require_postgres, config, tmp_path: Path
):
    """Two datasets sharing one legacy file: only the dataset whose bytes it holds gets a copy."""
    import importlib.util

    legacy = tmp_path / "uploads" / "report.md"
    legacy.parent.mkdir()
    store = build_vectorstore(config)
    pipeline = _pipeline(config, store)
    datasets = {name: f"pytest-legacy-{name}-{uuid.uuid4()}" for name in ("finance", "hr")}
    ids = {}
    try:
        for name, body in (("finance", "Finance report."), ("hr", "HR report.")):
            legacy.write_text(body, encoding="utf-8")
            ids[name] = pipeline.ingest_file(legacy, datasets[name])["document_id"]

        spec = importlib.util.spec_from_file_location(
            "migrate_legacy_uploads",
            Path(__file__).parents[2] / "scripts" / "migrate_legacy_uploads.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def entries(apply):
            mine = set(datasets.values())
            return {
                e["dataset_id"]: e
                for e in module.migrate(config, apply=apply, upload_dir=tmp_path / "uploads")
                if e["dataset_id"] in mine
            }

        planned = entries(apply=False)
        assert store.list_document_sources(datasets["finance"]) == [str(legacy)]
        migrated = entries(apply=True)

        assert planned[datasets["finance"]]["file"] == "foreign_bytes"
        assert migrated[datasets["hr"]]["file"] == "copied"
        finance_new = Path(migrated[datasets["finance"]]["to"])
        hr_new = Path(migrated[datasets["hr"]]["to"])
        assert not finance_new.exists()
        assert hr_new.read_text(encoding="utf-8") == "HR report."
        assert legacy.exists()
        for name in datasets:
            assert store.list_document_sources(datasets[name]) == [migrated[datasets[name]]["to"]]
            chunks = store.get_chunks_by_source(migrated[datasets[name]]["to"], datasets[name])
            assert chunks and all(c.metadata.document_id == ids[name] for c in chunks)

        # Re-uploading the original finance file now lands on the same document.
        finance_new.parent.mkdir(parents=True, exist_ok=True)
        staged = tmp_path / "staging" / "report.md"
        staged.parent.mkdir()
        staged.write_text("Finance report.", encoding="utf-8")
        again = pipeline.ingest_file(staged, datasets["finance"], source_override=str(finance_new))
        assert again["document_id"] == ids["finance"]
        assert again["changed"] is False
    finally:
        for dataset_id in datasets.values():
            store.delete_dataset(dataset_id)


# --- Audit 38.4: coordination, publication, and lease semantics ---------------


def test_projection_lock_with_a_one_connection_main_pool(config, store_and_dataset, tmp_path):
    """AUDIT-04: reads and the fenced graph write inside a projection lock get a connection."""
    from rag.vectorstore.pgvector import PgVectorStore

    _, dataset_id = store_and_dataset
    tiny = PgVectorStore(
        dsn=config.database_url(),
        documents_table=config.vectorstore.documents_table,
        chunks_table=config.vectorstore.chunks_table,
        maxconn=1,
        coordination_maxconn=1,
    )
    doc = tmp_path / "doc.md"
    doc.write_text("One connection is enough.", encoding="utf-8")
    pipeline = _pipeline(config, tiny)
    document_id = pipeline.ingest_file(doc, dataset_id)["document_id"]
    checksum, fingerprint = tiny.get_document_revision(document_id)

    with tiny.graph_projection_lock(document_id):
        assert tiny.get_document_governance_record(document_id) is not None
        tiny.set_graph_checksum(
            document_id, checksum, pipeline_fingerprint=fingerprint, graph_revision="done"
        )

    assert tiny.get_graph_checksum(document_id) == "done"


def test_concurrent_projections_leave_retrieval_available(config, store_and_dataset, tmp_path):
    """AUDIT-04: projections beyond the lock pool queue; the main pool keeps serving queries."""
    store, dataset_id = store_and_dataset
    release = threading.Event()
    holding = threading.Barrier(config.vectorstore.coordination_maxconn + 1, timeout=20)

    def hold(document_id: str) -> None:
        with store.graph_projection_lock(document_id):
            holding.wait()
            release.wait(20)

    holders = [
        threading.Thread(target=hold, args=(str(uuid.uuid4()),))
        for _ in range(config.vectorstore.coordination_maxconn)
    ]
    queued = threading.Thread(target=hold, args=(str(uuid.uuid4()),))
    try:
        for t in holders:
            t.start()
        holding.wait()
        queued.start()
        for _ in range(config.vectorstore.maxconn + 2):
            assert store.health_check()
            store.get_document_checksums(dataset_id)
        assert queued.is_alive()
    finally:
        release.set()
        holding.abort()
        for t in [*holders, queued]:
            t.join(20)


def test_superseded_upload_install_keeps_file_and_database_in_agreement(
    config, store_and_dataset, tmp_path
):
    """AUDIT-01: A commits, B commits and installs, then A installs; disk and DB both stay at B."""
    import hashlib

    store, dataset_id = store_and_dataset
    pipeline = _pipeline(config, store)
    dest = tmp_path / "uploads" / "report.md"
    dest.parent.mkdir()
    staged = {}
    for label in ("a", "b"):
        staging = tmp_path / f"staging-{label}"
        staging.mkdir()
        (staging / "report.md").write_text(f"Upload {label}.", encoding="utf-8")
        staged[label] = staging

    result_a = pipeline.ingest_file(
        staged["a"] / "report.md", dataset_id, source_override=str(dest)
    )
    result_b = pipeline.ingest_file(
        staged["b"] / "report.md", dataset_id, source_override=str(dest)
    )
    _install_if_current(pipeline, result_b, staged["b"], dest)
    _install_if_current(pipeline, result_a, staged["a"], dest)

    stored = store.get_document_checksums_by_id([result_b["document_id"]], dataset_id)
    assert dest.read_text(encoding="utf-8") == "Upload b."
    assert stored[result_b["document_id"]] == hashlib.sha256(dest.read_bytes()).hexdigest()


def test_scan_lease_is_exclusive_and_released_when_its_holder_dies(store_and_dataset):
    """AUDIT-05: a second scanner is refused; a crashed holder's lease frees itself."""
    store, _ = store_and_dataset
    name = f"ingestion-scan:pytest-{uuid.uuid4()}"
    holding, release = threading.Event(), threading.Event()

    def holder() -> None:
        with store.exclusive_lease(name) as held:
            assert held
            holding.set()
            release.wait(20)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert holding.wait(20)
        with store.exclusive_lease(name) as second:
            assert second is False
        # Simulate the holding process dying: terminate its backend.
        _execute(
            store,
            "SELECT pg_terminate_backend(pid) FROM pg_locks "
            "WHERE locktype = 'advisory' AND objid = "
            "(hashtextextended(%s, 0) & 4294967295)::oid AND granted",
            (name,),
        )
        deadline = time.time() + 10
        while time.time() < deadline:
            with store.exclusive_lease(name) as taken:
                if taken:
                    break
            time.sleep(0.1)
        else:
            raise AssertionError("lease was not released after its holder died")
    finally:
        release.set()
        thread.join(20)
