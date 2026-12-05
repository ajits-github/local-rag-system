"""Vector store interface: persists embedded chunks and serves similarity search.

pgvector.py is the v1 implementation. New backends (Chroma, FAISS, ...)
plug in by implementing this class, so pipeline code never depends on a
specific backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from rag.retrieval.authorization import AuthorizationContext
from rag.schemas import Chunk, ChunkMetadata, DocumentVersionInfo, SearchResult

# Metadata fields that retrieval filters are allowed to touch. An explicit
# whitelist so a filters dict can never be used to inject arbitrary SQL
# identifiers/columns. These are exact-match convenience filters; tenant,
# role, freshness, and trust enforcement are handled by AuthorizationContext
# and backend-specific authorization predicates.
ALLOWED_FILTER_FIELDS = {
    "document_id",
    "source",
    "source_type",
    "title",
    "author",
    "url",
    "language",
    "category",
    "dataset_id",
    "content_type",
    "tenant_id",
    "classification",
    "status",
    "trust_level",
    "doc_source_type",
}


class DocumentOwnershipConflict(Exception):
    """A write was refused because it would change the document's recorded owner tenant."""

    def __init__(self, document_id: str, existing_tenant_id: str | None) -> None:
        """Record the conflicting document and its recorded owner (`None` for shared)."""
        self.document_id = document_id
        self.existing_tenant_id = existing_tenant_id
        super().__init__(
            f"document_id={document_id!r} already belongs to tenant_id={existing_tenant_id!r}"
        )


class DocumentGovernance(BaseModel):
    """Access-control governance recorded on a document row.

    Set when the document is first written and kept by every later
    re-ingestion; only `VectorStore.set_document_governance` changes it.
    `tenant_id=None` is a shared document, visible to every tenant.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str | None = None
    allowed_roles: list[str] | None = None
    classification: str | None = None


GOVERNANCE_FIELDS = ("tenant_id", "allowed_roles", "classification")

TenantMismatchPolicy = Literal["reject", "preserve"]


def resolve_document_governance(
    document_id: str,
    stored: DocumentGovernance | None,
    requested: DocumentGovernance,
    on_tenant_mismatch: TenantMismatchPolicy,
) -> DocumentGovernance:
    """Return the governance a write to `document_id` must persist.

    A document with nothing recorded takes `requested`. Otherwise the
    stored governance always wins, so no ingestion path can change an
    existing document's owner, roles, or classification.

    Parameters
    ----------
    document_id : str
        The document being written.
    stored : DocumentGovernance | None
        Recorded governance, or `None` when nothing is recorded yet.
    requested : DocumentGovernance
        Governance of the content being written.
    on_tenant_mismatch : {"reject", "preserve"}
        What to do when `requested.tenant_id` differs from the stored
        owner: raise, or keep the stored owner.

    Returns
    -------
    DocumentGovernance
        The governance to persist.

    Raises
    ------
    DocumentOwnershipConflict
        If the tenants differ and `on_tenant_mismatch` is `"reject"`.
    """
    if stored is None:
        return requested
    if requested.tenant_id != stored.tenant_id and on_tenant_mismatch == "reject":
        raise DocumentOwnershipConflict(document_id, stored.tenant_id)
    return stored


def apply_governance(chunks: list[Chunk], governance: DocumentGovernance) -> list[Chunk]:
    """Return `chunks` with their access-control metadata set to `governance`."""
    update = governance.model_dump()
    return [c.model_copy(update={"metadata": c.metadata.model_copy(update=update)}) for c in chunks]


class VectorStore(ABC):
    """Persists embedded chunks and serves similarity search over them.

    pgvector.py is the v1 implementation. New backends (Chroma, FAISS,
    ...) plug in by implementing this class, so pipeline code never
    depends on a specific backend.
    """

    @abstractmethod
    def health_check(self) -> bool:
        """Cheap connectivity check used by GET /health.

        Returns
        -------
        bool
            True if the backend is reachable.
        """

    @abstractmethod
    def get_or_create_document_id(
        self,
        source: str,
        checksum: str,
        dataset_id: str,
        pipeline_fingerprint: str | None = None,
    ) -> tuple[str, bool]:
        """Look up (or register) the stable document_id for (source, dataset_id).

        document_id itself never changes across edits to the same source.
        Identity is scoped per dataset_id, so the same relative path can
        exist in two different datasets without colliding. Implementations
        must resolve a brand-new `(source, dataset_id)` race-safely: two
        concurrent first-time callers for the same new document must both
        return successfully and agree on the same document_id, never raise
        an unhandled uniqueness-constraint error.

        Deliberately does not durably commit `checksum` itself (a real
        backend may register the row under a placeholder/pending checksum
        instead). The real checksum is only ever committed by
        `replace_document_chunks`, atomically with the chunks it belongs
        to, so a failure between resolving the document_id and finishing
        the chunk write can never leave a checksum "ahead of" its chunks
        (which would make every future re-ingestion attempt wrongly see
        `changed=False` and silently skip repairing itself). Callers
        should treat `changed` as relative to the last checksum actually
        committed via `replace_document_chunks`, not merely the last value
        passed to this method.

        Parameters
        ----------
        source : str
            The document's path, as recorded at ingestion time.
        checksum : str
            sha256 of the current file bytes.
        dataset_id : str
            Namespace this document belongs to.
        pipeline_fingerprint : str | None, optional
            Identity of the processing configuration (embedding model,
            chunking, vision). When given, a stored fingerprint that differs,
            or none at all, also reports `changed=True`: a row whose build
            configuration is unknown is never assumed compatible.

        Returns
        -------
        tuple[str, bool]
            ``(document_id, changed)`` where `changed` is True when this is
            a new source, its checksum differs from the last checksum
            successfully committed via `replace_document_chunks`, or its
            stored pipeline fingerprint differs from `pipeline_fingerprint`. i.e. the
            writer stage should (re)embed and replace that document's
            chunks.
        """

    @abstractmethod
    def get_document_owner_tenant_id(self, document_id: str) -> str | None:
        """Return the tenant that owns `document_id`, if any.

        Parameters
        ----------
        document_id : str
            The document to check.

        Returns
        -------
        str | None
            `get_document_governance_record(document_id).tenant_id`, or
            `None` for a shared document or one with nothing recorded.
        """

    def get_document_governance_record(self, document_id: str) -> DocumentGovernance | None:
        """Return the governance recorded on `document_id`, or `None` if none is.

        The document row is authoritative. A row written before governance
        was recorded there falls back to its first chunk. The default
        derives only the owner from `get_document_owner_tenant_id`.

        Parameters
        ----------
        document_id : str
            The document to read.

        Returns
        -------
        DocumentGovernance | None
            The recorded governance; `None` for a new document with nothing
            written yet.
        """
        owner = self.get_document_owner_tenant_id(document_id)
        return DocumentGovernance(tenant_id=owner) if owner is not None else None

    def set_document_governance(
        self, document_id: str, governance: DocumentGovernance, *, actor: str, reason: str
    ) -> tuple[DocumentGovernance | None, DocumentGovernance]:
        """Change a document's recorded governance: the one administrative path that may.

        Updates the document row and every chunk in one transaction,
        records an audit row, and clears the graph checksum so the next
        ingest re-projects the graph with the new governance. Callers are
        responsible for authorizing the operator; the store only requires
        that `actor` and `reason` are given.

        Parameters
        ----------
        document_id : str
            The document to change.
        governance : DocumentGovernance
            The new governance.
        actor : str
            Operator identity recorded in the audit trail.
        reason : str
            Justification recorded in the audit trail.

        Returns
        -------
        tuple[DocumentGovernance | None, DocumentGovernance]
            The previous and the new governance.

        Raises
        ------
        ValueError
            If `actor` or `reason` is empty.
        KeyError
            If `document_id` does not exist.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot change document governance")

    @abstractmethod
    def delete_chunks_by_document_id(self, document_id: str) -> None:
        """Remove all chunks for a document, keeping its `documents` row.

        A standalone primitive kept for callers that need to clear a
        document's chunks without also touching its checksum (e.g. test
        doubles, or `delete_document`-adjacent cleanup). Normal
        re-ingestion should prefer `replace_document_chunks`, which folds
        this same delete into one atomic transaction with the checksum
        commit and the new chunk insert. NOT for full teardown; use
        `delete_document` for that.

        Parameters
        ----------
        document_id : str
            The document whose chunks should be removed.
        """

    @abstractmethod
    def replace_document_chunks(
        self,
        document_id: str,
        checksum: str,
        chunks: list[Chunk],
        *,
        pipeline_fingerprint: str | None = None,
        governance: DocumentGovernance | None = None,
        on_tenant_mismatch: TenantMismatchPolicy = "preserve",
    ) -> DocumentGovernance:
        """Atomically commit a document's checksum and replace its chunks.

        The one write path `IngestionPipeline.ingest_file` uses once a
        document's content has been (re)embedded: commits `checksum`,
        deletes any existing chunks for `document_id`, and inserts
        `chunks`, all as one atomic unit of work. Implementations that can
        back this with a single database transaction MUST do so -- this is
        what makes the checksum and chunk state agree even if the process
        is interrupted mid-write; see `get_or_create_document_id`'s
        docstring for the corruption this prevents. A failure partway
        through must leave neither the checksum nor the chunks changed, so
        a retry correctly sees `changed=True` again and repairs itself.

        Governance is resolved in the same transaction, with the document
        row locked, by `resolve_document_governance`: an existing
        document keeps its recorded owner, roles, and classification, and
        the stored chunks are written with them whatever `chunks` carry.

        Parameters
        ----------
        document_id : str
            The document whose checksum/chunks are being replaced.
        checksum : str
            sha256 of the content `chunks` were derived from. Committed
            together with `chunks`, never independently.
        chunks : list[Chunk]
            The new chunks to persist, replacing any existing ones for
            `document_id`. Each chunk must already have its embedding set.
        pipeline_fingerprint : str | None, optional
            Processing-configuration identity committed with the chunks
            (see `get_or_create_document_id`).
        governance : DocumentGovernance | None, optional
            Governance of the content being written; recorded only for a
            document with none recorded yet. Defaults to the first chunk's.
        on_tenant_mismatch : {"preserve", "reject"}, optional
            See `resolve_document_governance`. Defaults to keeping the
            stored owner.

        Returns
        -------
        DocumentGovernance
            The governance persisted on the document and its chunks.

        Raises
        ------
        DocumentOwnershipConflict
            If `on_tenant_mismatch` is `"reject"` and the requested tenant
            differs from the recorded owner. Nothing is written.
        """

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        """Fully remove a document's `documents` row (cascading to all its chunks).

        For test teardown / dataset cleanup. Never called during normal
        re-ingestion of an unchanged-identity document.

        Parameters
        ----------
        document_id : str
            The document to remove.
        """

    @abstractmethod
    def delete_dataset(self, dataset_id: str) -> None:
        """Remove every document (and cascade its chunks) tagged with dataset_id.

        Bulk equivalent of `delete_document` for clearing/re-ingesting a
        whole namespace.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to clear.
        """

    @abstractmethod
    def list_document_sources(self, dataset_id: str) -> list[str]:
        """List every currently-persisted document's `source` within a dataset.

        Used by `IngestionPipeline.ingest_path` to detect deleted documents
        (a `source` persisted here but no longer discovered on disk).
        `ingest_path` only ever walks files that currently exist, so this is
        the other half of "new/changed/unchanged/**deleted**" incremental
        ingestion.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to list.

        Returns
        -------
        list[str]
            Every persisted `source` value for this dataset.
        """

    @abstractmethod
    def delete_documents_by_source(self, dataset_id: str, sources: list[str]) -> int:
        """Delete documents (and cascade their chunks) by exact `source` match, within one dataset.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to delete from.
        sources : list[str]
            Exact `source` values to delete.

        Returns
        -------
        int
            Number of documents deleted.
        """

    @abstractmethod
    def count_chunks_by_document(self, dataset_id: str) -> dict[str, int]:
        """Count persisted chunks per `document_id`, within one dataset.

        Used by `IngestionPipeline.ingest_path` to report `chunks_reused`
        (the chunk count of every document skipped this run because its
        checksum was unchanged) without a per-document query.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to count within.

        Returns
        -------
        dict[str, int]
            `{document_id: chunk_count}`, one entry per document that has
            at least one chunk.
        """

    @abstractmethod
    def list_document_versions(self, dataset_id: str | None) -> list[DocumentVersionInfo]:
        """List one governance-metadata row per document within a dataset.

        Used by `retrieval/freshness.py` to resolve document-version
        families. Governance fields (`status`/`document_version`/
        `effective_from`/`supersedes_source`) are uniform across every
        chunk of a document (see `ingestion/writer.py`), so they are read
        from the chunks table, not a separate document-level table.

        Parameters
        ----------
        dataset_id : str | None
            The dataset namespace to list; `None` lists every dataset, with
            each row's `dataset_id` set so families stay per dataset.

        Returns
        -------
        list[DocumentVersionInfo]
            One entry per document_id that has at least one chunk in scope.
        """

    @abstractmethod
    def count_chunks_by_content_type(self, dataset_id: str) -> dict[str, int]:
        """Count persisted chunks per `content_type`, within one dataset.

        Used by `eval/corpus_lineage.py` for the recorded "image count"
        (`counts.get("image", 0)`) and general corpus-composition reporting.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to count within.

        Returns
        -------
        dict[str, int]
            `{content_type: chunk_count}`.
        """

    @abstractmethod
    def get_document_checksums(self, dataset_id: str) -> dict[str, str]:
        """Return every document's `(source, checksum)` pair within a dataset.

        Used by `eval/corpus_lineage.py` to compute a deterministic corpus
        digest (sha256 over sorted `"{source}:{checksum}"` lines).
        `checksum` lives on the `documents` table (see
        `get_or_create_document_id`), not on `chunks`.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to read.

        Returns
        -------
        dict[str, str]
            `{source: checksum}`, one entry per document.
        """

    @abstractmethod
    def get_graph_checksum(self, document_id: str) -> str | None:
        """Return the document checksum last projected into the graph, or `None` if never.

        Parameters
        ----------
        document_id : str
            The document to look up.

        Returns
        -------
        str | None
            The value last passed to `set_graph_checksum` (the graph
            revision when one was given). Anything other than the caller's
            expected revision means the projection is missing or stale.
        """

    @abstractmethod
    def set_graph_checksum(
        self,
        document_id: str,
        checksum: str,
        *,
        pipeline_fingerprint: str | None = None,
        graph_revision: str | None = None,
    ) -> None:
        """Record that the document's current revision was successfully projected.

        Implementations must record it only while `checksum` (and, when
        given, `pipeline_fingerprint`) still match the document's stored
        values, so an older projection that finishes late cannot mark a
        newer revision as projected.

        Parameters
        ----------
        document_id : str
            The document that was projected.
        checksum : str
            The content checksum the projection was built from.
        pipeline_fingerprint : str | None, optional
            The stored pipeline fingerprint the projection was built from.
        graph_revision : str | None, optional
            The value to record; `checksum` when omitted.
        """

    def get_document_revision(self, document_id: str) -> tuple[str, str | None] | None:
        """Return the document's stored `(checksum, pipeline_fingerprint)`, or `None` if absent.

        Parameters
        ----------
        document_id : str
            The document to look up.

        Returns
        -------
        tuple[str, str | None] | None
        """
        raise NotImplementedError

    @contextmanager
    def graph_projection_lock(self, document_id: str) -> Iterator[None]:
        """Hold an exclusive, cross-process lock on one document's graph projection.

        The default is a no-op for backends without a shared lock service.

        Parameters
        ----------
        document_id : str
            The document whose projection is being rebuilt.
        """
        yield

    @contextmanager
    def document_install_lock(self, document_id: str) -> Iterator[str | None]:
        """Serialize publishing an upload's file, yielding the document's stored checksum.

        The caller installs its file only if the yielded checksum is the one
        its own ingestion committed, so an upload that lost a race never
        overwrites a newer upload's file. The default takes no lock.

        Parameters
        ----------
        document_id : str
            The document whose file is being installed.

        Yields
        ------
        str | None
            The stored checksum, or `None` if the document no longer exists.
        """
        revision = self.get_document_revision(document_id)
        yield revision[0] if revision else None

    @contextmanager
    def exclusive_lease(self, name: str) -> Iterator[bool]:
        """Try to take a named, cross-process lease without waiting; yield whether it was taken.

        The lease is held until the context exits, and released by the
        backend if the holding process dies. The default always grants it,
        which is only correct for a single process.

        Parameters
        ----------
        name : str
            The lease name.

        Yields
        ------
        bool
            `True` if this caller holds the lease.
        """
        yield True

    def get_document_pipeline_fingerprints(self, dataset_id: str) -> dict[str, str | None]:
        """Return each document's stored pipeline fingerprint, keyed by `source`.

        The default reports none, which callers treat as "unknown, reprocess".

        Parameters
        ----------
        dataset_id : str
            Namespace to read.

        Returns
        -------
        dict[str, str | None]
            `source` to stored fingerprint (`None` when never recorded).
        """
        return {}

    @abstractmethod
    def clear_graph_checksums(self, dataset_id: str) -> None:
        """Mark every document in `dataset_id` as not projected, after a graph-only reset.

        Parameters
        ----------
        dataset_id : str
            The dataset whose graph projection was cleared.
        """

    @abstractmethod
    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Persist chunks; each chunk must already have its embedding set.

        Parameters
        ----------
        chunks : list[Chunk]
            Chunks to upsert.
        """

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
        auth: AuthorizationContext | None = None,
    ) -> list[SearchResult]:
        """Similarity search, optionally restricted by metadata filters and authorization.

        Parameters
        ----------
        query_embedding : list[float]
            The query's embedding vector.
        top_k : int
            Maximum number of results to return.
        filters : dict[str, Any] | None, optional
            Exact-match metadata filters; keys must be in
            `ALLOWED_FILTER_FIELDS`.
        auth : AuthorizationContext | None, optional
            Caller identity/date context (see `retrieval/authorization.py`).
            `None` means fully unrestricted. Passing a context can only
            ever narrow results (ANDed with `filters`), never broaden them.
            Applied in SQL, before any row leaves the database.

        Returns
        -------
        list[SearchResult]
            Matching chunks with similarity scores, ranked best-first.

        Raises
        ------
        ValueError
            If `filters` contains a key not in `ALLOWED_FILTER_FIELDS`.
        """

    @abstractmethod
    def search_keyword(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        auth: AuthorizationContext | None = None,
    ) -> list[SearchResult]:
        """Lexical (BM25) search over chunk content, optionally restricted by filters/authorization.

        Parameters
        ----------
        query : str
            The raw query text (tokenized internally; not an embedding).
        top_k : int
            Maximum number of results to return.
        filters : dict[str, Any] | None, optional
            Exact-match metadata filters; keys must be in
            `ALLOWED_FILTER_FIELDS`.
        auth : AuthorizationContext | None, optional
            Same semantics as `search`'s `auth` parameter, applied
            to the same underlying SQL fetch before BM25 ranking runs.

        Returns
        -------
        list[SearchResult]
            Matching chunks with BM25 scores, ranked best-first. `.score`
            is the raw BM25 score (unbounded, not comparable across
            queries). Callers that need a comparable ranking signal
            across dense and keyword results should fuse via
            `rag.retrieval.fusion.reciprocal_rank_fusion`, not compare
            `.score` directly.

        Raises
        ------
        ValueError
            If `filters` contains a key not in `ALLOWED_FILTER_FIELDS`.
        """

    @abstractmethod
    def count_excluded_by_authorization(
        self, filters: dict[str, Any] | None, auth: AuthorizationContext
    ) -> int:
        """Count chunks that `filters` alone would match but `auth`'s predicate excludes.

        A diagnostic method, not part of the hot retrieval path: intended
        to be called only when a caller (`RetrievalPipeline`) already
        suspects authorization is masking a genuine retrieval miss (an
        empty or notably small result set), to distinguish "nothing
        relevant exists" from "something relevant exists but was denied."
        Two `COUNT(*)` queries (with and without the authorization
        predicate applied), never a full row fetch.

        Parameters
        ----------
        filters : dict[str, Any] | None
            The same exact-match metadata filters passed to `search`/
            `search_keyword` for this query.
        auth : AuthorizationContext
            The resolved authorization context whose predicate's effect
            should be measured. Never `None` -- a caller with no
            authorization context has nothing to measure the exclusion
            of.

        Returns
        -------
        int
            Number of chunks matching `filters` that `auth`'s predicate
            excludes. `0` means authorization excluded nothing (a thin
            result set reflects a genuine retrieval miss, not a denial).
        """

    @abstractmethod
    def get_chunks_by_ids(
        self,
        chunk_ids: list[str],
        dataset_id: str | None,
        auth: AuthorizationContext | None = None,
    ) -> list[Chunk]:
        """Fetch chunks by primary key within one dataset, under the authorization predicate.

        Used by relationship expansion and `get_related_context`. A chunk id
        from another dataset, or one `auth` excludes, is not returned.

        Parameters
        ----------
        chunk_ids : list[str]
            Chunk ids to fetch.
        dataset_id : str | None
            Dataset the chunks must belong to; `None` matches only chunks
            stored without a dataset.
        auth : AuthorizationContext | None, optional
            See `search`'s `auth` parameter.

        Returns
        -------
        list[Chunk]
            Matching chunks, in no particular order; other ids are omitted.
        """

    @abstractmethod
    def get_document_governance(
        self, document_ids: list[str], dataset_id: str, auth: AuthorizationContext | None = None
    ) -> dict[str, ChunkMetadata]:
        """Return current governance metadata for each document `auth` may still read.

        Used to revalidate graph-derived evidence against Postgres, the
        authoritative store, rather than the ACL copy written into Neo4j.

        Parameters
        ----------
        document_ids : list[str]
            Documents to resolve.
        dataset_id : str
            Dataset namespace the documents must belong to.
        auth : AuthorizationContext | None, optional
            See `search`'s `auth` parameter.

        Returns
        -------
        dict[str, ChunkMetadata]
            `{document_id: metadata}` from each document's first visible
            chunk. A deleted document, one outside `dataset_id`, or one
            `auth` excludes is absent.
        """

    @abstractmethod
    def get_document_checksums_by_id(
        self, document_ids: list[str], dataset_id: str
    ) -> dict[str, str]:
        """Return the current content checksum of each given document in `dataset_id`.

        Not filtered by authorization, so callers must not surface these values.

        Returns
        -------
        dict[str, str]
            `{document_id: checksum}`; unknown or deleted ids are absent.
        """

    @abstractmethod
    def get_chunks_by_section(
        self,
        document_id: str,
        section_path: str | None,
        dataset_id: str | None,
        auth: AuthorizationContext | None = None,
    ) -> list[Chunk]:
        """Fetch every chunk of one document's section, ordered by `chunk_index`.

        Used by relationship expansion to compute a retrieved chunk's
        immediate neighbors (previous/next by `chunk_index`) within the
        same section. Scoped by `dataset_id` and `auth` like
        `get_chunks_by_ids`.

        Parameters
        ----------
        document_id : str
            The document to fetch chunks from.
        section_path : str | None
            The `section_path` value to match exactly (including `None`,
            for chunks with no section context).
        dataset_id : str | None
            Dataset the chunks must belong to (see `get_chunks_by_ids`).
        auth : AuthorizationContext | None, optional
            See `search`'s `auth` parameter.

        Returns
        -------
        list[Chunk]
            Matching chunks, ordered by `chunk_index` ascending.
        """

    @abstractmethod
    def get_chunks_by_source(
        self,
        source: str,
        dataset_id: str,
        auth: AuthorizationContext | None = None,
        limit: int | None = None,
    ) -> list[Chunk]:
        """Fetch every chunk of one document by its exact `source` path, ordered by `chunk_index`.

        Used by the agent `get_document`/`get_latest_document` tools
        (`rag/agent/tools.py`) to fetch a specific document's content
        directly, rather than via similarity search. `auth` is applied
        defensively, identically to `get_chunks_by_section`.

        Parameters
        ----------
        source : str
            Exact `source` value to match.
        dataset_id : str
            The dataset namespace to search within.
        auth : AuthorizationContext | None, optional
            See `search`'s `auth` parameter.
        limit : int | None, optional
            Maximum number of chunks to return (a SQL-level `LIMIT`,
            applied before any caller-side selection). Callers needing a
            bounded read regardless of document size (e.g. agent tools)
            should always pass this; `None` returns every chunk.

        Returns
        -------
        list[Chunk]
            Matching chunks, ordered by `chunk_index` ascending.
        """

    @abstractmethod
    def get_cached_image_description(
        self, image_checksum: str, provider: str, model_name: str, prompt_version: str
    ) -> str | None:
        """Look up a previously-generated vision description.

        Keyed by image checksum *and* provider/model/prompt_version (see
        `cache_image_description`), so switching any of the three always
        misses instead of replaying a description generated under
        different instructions.

        Parameters
        ----------
        image_checksum : str
            sha256 of the image file's bytes.
        provider : str
            `VisionProvider.provider_name` of the *current* provider.
        model_name : str
            `VisionProvider.model_name` of the *current* provider.
        prompt_version : str
            `VisionProvider.prompt_version` of the *current* provider.

        Returns
        -------
        str | None
            The cached description, or `None` on a cache miss.
        """

    @abstractmethod
    def cache_image_description(
        self,
        image_checksum: str,
        source_path: str,
        provider: str,
        model_name: str,
        prompt_version: str,
        description: str,
    ) -> None:
        """Persist a vision-generated description.

        Keyed by image checksum plus provider/model/prompt_version, so an
        unchanged image is never reprocessed as long as all three stay
        the same (see `get_cached_image_description`).

        Parameters
        ----------
        image_checksum : str
            sha256 of the image file's bytes.
        source_path : str
            Path the image was read from, for provenance/debugging.
        provider : str
            The `VisionProvider.provider_name` that produced this description.
        model_name : str
            The `VisionProvider.model_name` that produced this description.
        prompt_version : str
            The `VisionProvider.prompt_version` that produced this description.
        description : str
            The generated description text.
        """
