"""Durable graph-projection retry (BUG-015).

`documents.graph_checksum` records the last complete projection, and an
unchanged re-ingest repairs a missing or stale one. These tests keep the real
`extract_and_write_for_document` and fake only the external services, because
the real extractor returns normally on an outage rather than raising.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from rag.config import load_config
from rag.graph.client import GraphUnavailableError
from rag.ingestion.pipeline import IngestionPipeline
from rag.loaders.registry import get_loader
from rag.prompts.loader import load_prompt_template
from rag.schemas import Chunk
from rag.vectorstore.base import (
    DocumentGovernance,
    apply_governance,
    resolve_document_governance,
)


class _VectorStore:
    """Tracks document checksums, graph checksums, and stored chunks in memory."""

    def __init__(self) -> None:
        # (source, dataset_id) -> (document_id, checksum, pipeline_fingerprint)
        self._documents: dict[tuple[str, str], tuple[str, str, str | None]] = {}
        self.graph_checksums: dict[str, str | None] = {}
        self.governance: dict[str, DocumentGovernance] = {}
        self.chunks: list[Chunk] = []

    def get_or_create_document_id(self, source, checksum, dataset_id, pipeline_fingerprint=None):
        key = (source, dataset_id)
        if key not in self._documents:
            self._documents[key] = (f"doc-{len(self._documents) + 1}", "", None)
            return self._documents[key][0], True
        doc_id, existing, fingerprint = self._documents[key]
        return doc_id, existing != checksum or fingerprint != pipeline_fingerprint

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
        effective = resolve_document_governance(
            document_id,
            self.governance.get(document_id),
            governance or DocumentGovernance(),
            on_tenant_mismatch,
        )
        key = next(k for k, v in self._documents.items() if v[0] == document_id)
        self._documents[key] = (document_id, checksum, pipeline_fingerprint)
        self.governance[document_id] = effective
        self.chunks = apply_governance(list(chunks), effective)
        return effective

    def get_document_governance_record(self, document_id):
        return self.governance.get(document_id)

    def get_document_owner_tenant_id(self, document_id):
        stored = self.governance.get(document_id)
        return stored.tenant_id if stored else None

    def get_chunks_by_source(self, source, dataset_id, auth=None, limit=None):
        return [c for c in self.chunks if c.metadata.source == source]

    def get_graph_checksum(self, document_id):
        return self.graph_checksums.get(document_id)

    def get_document_revision(self, document_id):
        return next(
            (
                (checksum, fp)
                for doc_id, checksum, fp in self._documents.values()
                if doc_id == document_id
            ),
            None,
        )

    def graph_projection_lock(self, document_id):
        return nullcontext()

    def exclusive_lease(self, name):
        return nullcontext(True)

    def set_graph_checksum(
        self, document_id, checksum, *, pipeline_fingerprint=None, graph_revision=None
    ):
        stored = self.get_document_revision(document_id)
        if stored is None or stored[0] != checksum:
            return
        if pipeline_fingerprint is not None and stored[1] != pipeline_fingerprint:
            return
        self.graph_checksums[document_id] = graph_revision or checksum

    def clear_graph_checksums(self, dataset_id):
        self.graph_checksums = {k: None for k in self.graph_checksums}

    def list_document_versions(self, dataset_id):
        return []


class _Embedder:
    def embed_documents(self, texts):
        return [[0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0]


class _CountingEmbedder(_Embedder):
    """Counts document-embedding calls."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return super().embed_documents(texts)


class _GraphClient:
    """Fake `Neo4jClient`; the real writer and extractor run against it."""

    def __init__(self) -> None:
        self.healthy = True
        self.fail_write_matching: str | None = None
        self.writes: list[str] = []
        self.params: list[dict] = []

    def health_check(self) -> bool:
        return self.healthy

    def run_write(self, cypher, params=None):
        if self.fail_write_matching and self.fail_write_matching in cypher:
            raise GraphUnavailableError("connection lost mid-write")
        self.writes.append(cypher)
        self.params.append(params or {})
        return {"relationships_deleted": 0, "nodes_deleted": 0}

    def projection_runs(self) -> int:
        return sum("n.first_seen_document_id = $document_id" in c for c in self.writes)


class _LLM:
    """Scripted extraction LLM: raises while `down`, else returns `response`."""

    def __init__(self, response: str) -> None:
        self.down = False
        self.response = response

    def generate(self, system, user):
        if self.down:
            raise ConnectionError("Ollama unavailable")
        return self.response


class _Template:
    def render(self, **_):
        return "system", "user"


_RELATIONSHIP_JSON = (
    '{"entities": [], "relationships": [{"subject_type": "Service", '
    '"subject_name": "Document Service", "relationship_type": "DEPENDS_ON", '
    '"object_type": "Database", "object_name": "PostgreSQL", "confidence": 0.9}]}'
)


def _pipeline(llm: _LLM | None = None):
    config = load_config().model_copy(deep=True)
    config.graph.enabled = True
    config.graph.extraction.enabled = True
    config.graph.extraction.llm_extraction_enabled = llm is not None
    store = _VectorStore()
    client = _GraphClient()
    pipeline = IngestionPipeline(
        config, vectorstore=store, embedder=_Embedder(), graph_client=client
    )
    if llm is not None:
        pipeline._graph_llm = llm
        pipeline._graph_extraction_template = _Template()
    return pipeline, store, client


def _doc(tmp_path: Path) -> Path:
    doc = tmp_path / "doc.md"
    doc.write_text("Document Service depends on PostgreSQL.", encoding="utf-8")
    return doc


def _assert_incomplete_then_repaired(pipeline, store, client, doc, restore) -> None:
    first = pipeline.ingest_file(doc, "ds")
    assert first["changed"] is True
    assert store.get_graph_checksum(first["document_id"]) is None

    runs_before = client.projection_runs()
    restore()
    second = pipeline.ingest_file(doc, "ds")
    assert second["changed"] is False
    assert second["chunks_written"] == 0
    assert client.projection_runs() == runs_before + 1
    assert store.get_graph_checksum(first["document_id"]) is not None


def test_failed_health_check_is_retried_on_the_next_unchanged_ingest(tmp_path: Path):
    """Neo4j down at first ingest: nothing is certified, and the identical re-ingest repairs it."""
    pipeline, store, client = _pipeline()
    client.healthy = False

    def restore():
        client.healthy = True

    _assert_incomplete_then_repaired(pipeline, store, client, _doc(tmp_path), restore)


def test_write_lost_during_deterministic_facts_is_retried(tmp_path: Path):
    """A connection lost after the health check leaves the projection uncertified."""
    pipeline, store, client = _pipeline()
    client.fail_write_matching = "MERGE (d:Document"

    def restore():
        client.fail_write_matching = None

    _assert_incomplete_then_repaired(pipeline, store, client, _doc(tmp_path), restore)


def test_failed_relationship_write_is_retried(tmp_path: Path):
    """Deterministic facts landing is not enough; a lost LLM relationship also blocks."""
    pipeline, store, client = _pipeline(_LLM(_RELATIONSHIP_JSON))
    client.fail_write_matching = "DEPENDS_ON"

    def restore():
        client.fail_write_matching = None

    _assert_incomplete_then_repaired(pipeline, store, client, _doc(tmp_path), restore)


def test_llm_outage_is_retried(tmp_path: Path):
    """An LLM outage must not certify a document as fully projected."""
    llm = _LLM(_RELATIONSHIP_JSON)
    llm.down = True
    pipeline, store, client = _pipeline(llm)

    def restore():
        llm.down = False

    _assert_incomplete_then_repaired(pipeline, store, client, _doc(tmp_path), restore)


def test_malformed_llm_output_does_not_block_the_projection(tmp_path: Path):
    """A chunk the model cannot parse would fail every retry, so it is not re-extracted forever."""
    pipeline, store, client = _pipeline(_LLM("not json"))
    doc = _doc(tmp_path)

    result = pipeline.ingest_file(doc, "ds")
    assert store.get_graph_checksum(result["document_id"]) is not None

    runs = client.projection_runs()
    pipeline.ingest_file(doc, "ds")
    assert client.projection_runs() == runs


def test_current_projection_is_not_rebuilt(tmp_path: Path):
    """Once the graph checksum matches, an unchanged re-ingest does no graph work."""
    pipeline, _, client = _pipeline()
    doc = _doc(tmp_path)

    pipeline.ingest_file(doc, "ds")
    pipeline.ingest_file(doc, "ds")

    assert client.projection_runs() == 1


def test_graph_only_reset_is_rebuilt_on_the_next_ingest(tmp_path: Path):
    """`reset_graph` clears the recorded projection, so re-ingest rebuilds it (GRAPH-004)."""
    pipeline, _, client = _pipeline()
    doc = _doc(tmp_path)

    pipeline.ingest_file(doc, "ds")
    pipeline.reset_graph("ds")
    result = pipeline.ingest_file(doc, "ds")

    assert result["changed"] is False
    assert client.projection_runs() == 2


def _document_node_tenants(client) -> list[str | None]:
    return [
        params.get("tenant_id")
        for cypher, params in zip(client.writes, client.params, strict=True)
        if "MERGE (d:Document" in cypher
    ]


def test_late_projection_of_an_older_revision_is_refused(tmp_path: Path):
    """V1's projection reaching the graph after V2 committed must not replace V2's."""
    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    v1 = pipeline.ingest_file(doc, "ds")
    document_id = v1["document_id"]
    v1_checksum, v1_fingerprint = store.get_document_revision(document_id)
    v1_graph = store.get_graph_checksum(document_id)
    v1_chunks = list(store.chunks)
    raw_v1 = get_loader(doc).load(doc)

    doc.write_text("Document Service now depends on Redis.", encoding="utf-8")
    pipeline.ingest_file(doc, "ds")
    v2_graph = store.get_graph_checksum(document_id)
    writes_before = len(client.writes)

    stats = pipeline._run_graph_extraction(
        raw_v1, document_id, "ds", None, v1_checksum, v1_chunks, v1_fingerprint
    )

    assert stats is None
    assert len(client.writes) == writes_before
    assert store.get_graph_checksum(document_id) == v2_graph != v1_graph


def test_late_projection_with_the_same_bytes_but_an_older_pipeline_is_refused(tmp_path: Path):
    """Same content checksum, older processing fingerprint: the stale projection must not publish.

    Models two ingesters with different chunking configurations on the same
    bytes, where the one built with the older configuration projects last.
    """
    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    document_id = pipeline.ingest_file(doc, "ds")["document_id"]
    checksum, old_fingerprint = store.get_document_revision(document_id)
    old_chunks = list(store.chunks)
    key = next(k for k, v in store._documents.items() if v[0] == document_id)
    store._documents[key] = (document_id, checksum, "fp-newer-chunking")
    store.graph_checksums[document_id] = "newer-projection"
    writes_before = len(client.writes)

    stats = pipeline._run_graph_extraction(
        get_loader(doc).load(doc), document_id, "ds", None, checksum, old_chunks, old_fingerprint
    )

    assert stats is None
    assert len(client.writes) == writes_before
    assert store.get_graph_checksum(document_id) == "newer-projection"


def test_graph_config_change_reprojects_without_reembedding(tmp_path: Path):
    """Changing only the graph extraction settings rebuilds the projection from stored chunks."""
    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    pipeline.ingest_file(doc, "ds")
    config = pipeline._config.model_copy(deep=True)
    config.graph.extraction.min_confidence = 0.9
    embedder = _CountingEmbedder()
    retuned = IngestionPipeline(config, vectorstore=store, embedder=embedder, graph_client=client)
    assert retuned.pipeline_fingerprint == pipeline.pipeline_fingerprint
    runs_before = client.projection_runs()

    first = retuned.ingest_file(doc, "ds")
    retuned.ingest_file(doc, "ds")

    assert first["changed"] is False and embedder.calls == 0
    assert client.projection_runs() == runs_before + 1


def test_graph_fingerprint_covers_the_extraction_prompt_and_model():
    """A different prompt text or extraction model yields a different graph fingerprint."""
    pipeline, _, _ = _pipeline()
    config = pipeline._config
    template = load_prompt_template(
        str(config.agent_prompt_template_path(config.graph.extraction.extraction_prompt_path))
    )
    pipeline._graph_llm = object()
    pipeline._graph_extraction_template = template
    baseline = pipeline._compute_graph_fingerprint()

    pipeline._graph_extraction_template = template.model_copy(
        update={"system_template": template.system_template + " Extra rule."}
    )
    reworded = pipeline._compute_graph_fingerprint()
    pipeline._graph_extraction_template = template
    config.generation.model_name = "another-model"
    other_model = pipeline._compute_graph_fingerprint()

    assert len({baseline, reworded, other_model}) == 3


def test_graph_checksum_is_not_advanced_for_a_revision_that_is_no_longer_current(tmp_path):
    """A projection that completes after a newer commit leaves the newer revision unprojected."""
    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    document_id = pipeline.ingest_file(doc, "ds")["document_id"]
    old_checksum = store.get_graph_checksum(document_id)

    doc.write_text("Changed content.", encoding="utf-8")
    client.healthy = False
    pipeline.ingest_file(doc, "ds")
    store.set_graph_checksum(document_id, "stale-revision-checksum")

    assert store.get_graph_checksum(document_id) == old_checksum


def test_repair_uses_the_stored_owner_not_the_requesting_caller(tmp_path: Path):
    """A privileged re-upload of identical bytes repairs the graph under the stored tenant."""
    from rag.ingestion.governance import IngestCallerContext

    pipeline, store, client = _pipeline()
    client.healthy = False
    doc = _doc(tmp_path)
    pipeline.ingest_file(doc, "ds", caller=IngestCallerContext(tenant_id="tenant_a"))
    client.healthy = True

    support = IngestCallerContext(tenant_id="support_tenant", is_privileged=True)
    assert pipeline.ingest_file(doc, "ds", caller=support)["changed"] is False

    assert _document_node_tenants(client) == ["tenant_a"]


def test_scheduler_repairs_a_projection_lost_to_a_graph_outage(tmp_path: Path):
    """With graph extraction active the scheduler never skips loading, so repair runs."""
    from rag.config import ScanSourceConfig, ScheduledScanConfig
    from rag.ingestion.scheduler import scan_source

    pipeline, store, client = _pipeline()
    assert pipeline.checksum_is_file_digest is False
    store.get_document_checksums = lambda dataset_id: {
        source: checksum for (source, _), (_, checksum, _) in store._documents.items()
    }
    root = tmp_path / "kb"
    root.mkdir()
    (root / "doc.md").write_text("Document Service depends on PostgreSQL.", encoding="utf-8")
    source = ScanSourceConfig(path=str(root), dataset_id="ds")
    scan_config = ScheduledScanConfig(
        enabled=True, state_dir=str(tmp_path / "state"), settle_seconds=0
    )

    client.healthy = False
    scan_source(pipeline, source, scan_config, [".md"])
    (document_id,) = {doc_id for doc_id, _, _ in store._documents.values()}
    assert store.get_graph_checksum(document_id) is None

    client.healthy = True
    report = scan_source(pipeline, source, scan_config, [".md"])

    assert report.unchanged == 1
    assert store.get_graph_checksum(document_id) is not None


def test_callerless_reingest_projects_the_recorded_owner(tmp_path: Path):
    """A CLI re-ingest of changed bytes projects the document under its recorded tenant."""
    from rag.ingestion.governance import IngestCallerContext

    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    pipeline.ingest_file(doc, "ds", caller=IngestCallerContext(tenant_id="tenant_a"))

    doc.write_text("Document Service now depends on Redis.", encoding="utf-8")
    assert pipeline.ingest_file(doc, "ds")["changed"] is True

    assert _document_node_tenants(client) == ["tenant_a", "tenant_a"]


def test_projection_reads_governance_changed_by_the_admin_operation(tmp_path: Path):
    """After an administrative change the next repair projects the new owner, not the request's."""
    from rag.ingestion.governance import IngestCallerContext
    from rag.vectorstore.base import DocumentGovernance

    pipeline, store, client = _pipeline()
    doc = _doc(tmp_path)
    document_id = pipeline.ingest_file(doc, "ds", caller=IngestCallerContext(tenant_id="tenant_a"))[
        "document_id"
    ]
    store.governance[document_id] = DocumentGovernance(tenant_id="tenant_b")
    store.graph_checksums[document_id] = None

    pipeline.ingest_file(doc, "ds")

    assert _document_node_tenants(client) == ["tenant_a", "tenant_b"]
