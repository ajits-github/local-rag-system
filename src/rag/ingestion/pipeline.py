"""Explicit ingestion pipeline: loader -> cleaner -> chunker -> embedder -> writer.

Also runnable as a CLI: `python -m rag.ingestion.pipeline <path> --dataset-id <id>`
(used by `make ingest FILE=... DATASET_ID=...`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

from rag.chunkers.registry import get_chunker
from rag.cleaners.default_cleaner import DefaultCleaner
from rag.config import AppConfig, load_config
from rag.embedders.base import Embedder
from rag.factory import (
    build_embedder,
    build_graph_client,
    build_llm,
    build_vectorstore,
    build_vision_provider,
)
from rag.graph.client import Neo4jClient
from rag.graph.extraction import GraphExtractionStats, extract_and_write_for_document
from rag.graph.upsert import GraphWriter
from rag.ingestion.asset_paths import resolve_contained_asset
from rag.ingestion.governance import (
    IngestCallerContext,
    IngestGovernanceError,
    resolve_ingest_tenant_id,
)
from rag.ingestion.writer import Writer
from rag.loaders.registry import get_loader
from rag.path_matching import source_matches_relevant
from rag.prompts.loader import load_prompt_template
from rag.schemas import Chunk, IngestionStats, RawDocument
from rag.vectorstore.base import (
    DocumentGovernance,
    DocumentOwnershipConflict,
    TenantMismatchPolicy,
    VectorStore,
    resolve_document_governance,
)
from rag.vision.base import VisionProvider

logger = logging.getLogger(__name__)

# A Markdown image reference's target, as the structured chunker reads it.
_IMAGE_REFERENCE_RE = re.compile(r"!\[[^\]\[]*\]\(([^()\s]+)\)")

# Bump when loader or cleaner output changes, so stored chunks are rebuilt.
_PROCESSING_REVISION = 1

# Bump when graph extraction code changes, so stored projections are rebuilt.
_GRAPH_PROCESSING_REVISION = 1

# Appended to a stored fingerprint when an image's vision description failed,
# so the next ingest of the unchanged file retries the enrichment.
_VISION_INCOMPLETE_SUFFIX = "+vision-incomplete"


# Editor swap/backup files, Office lock files, and partial downloads.
_IGNORED_PREFIXES = ("~$", ".#")
_IGNORED_SUFFIXES = ("~", ".tmp", ".swp", ".swx", ".part", ".crdownload")


class DiscoveredFiles(NamedTuple):
    """Result of walking one ingestion root.

    Attributes
    ----------
    files : list[Path]
        Eligible files, as `root / relative_path`, in sorted walk order.
    errors : list[str]
        Directories the walk could not read; any entry makes the walk
        incomplete, so deletion reconciliation must not run.
    ignored : int
        Hidden, temporary, or lock files skipped.
    outside_root : int
        Symlinked files whose target resolves outside the root; skipped.
    """

    files: list[Path]
    errors: list[str]
    ignored: int
    outside_root: int = 0


def is_ignored_name(name: str) -> bool:
    """Whether `name` is a hidden, temporary, or editor/Office lock file."""
    return (
        name.startswith(".")
        or name.startswith(_IGNORED_PREFIXES)
        or name.lower().endswith(_IGNORED_SUFFIXES)
    )


def discover_files(root: Path, extensions: Iterable[str]) -> DiscoveredFiles:
    """Walk `root` for files with one of `extensions` (case-insensitive), recording errors.

    Hidden directories and `is_ignored_name` files are skipped, and so is
    any file whose resolved path is outside `root` (a symlink to a file
    elsewhere). Directory symlinks are not followed. Unlike `Path.rglob`,
    an unreadable directory is reported in `errors` rather than silently
    skipped.

    Parameters
    ----------
    root : Path
        Directory to walk.
    extensions : Iterable[str]
        Extensions to include, with the leading dot.

    Returns
    -------
    DiscoveredFiles
        Eligible files, walk errors, and the ignored-file count.
    """
    wanted = {ext.lower() for ext in extensions}
    resolved_root = root.resolve()
    files: list[Path] = []
    errors: list[str] = []
    ignored = 0
    outside_root = 0

    def on_error(exc: OSError) -> None:
        errors.append(f"{type(exc).__name__}: {exc.filename}")

    for dirpath, dirnames, filenames in os.walk(root, onerror=on_error):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if is_ignored_name(name):
                ignored += 1
            elif Path(name).suffix.lower() in wanted:
                candidate = root / (Path(dirpath) / name).relative_to(root)
                if not candidate.resolve().is_relative_to(resolved_root):
                    outside_root += 1
                    logger.warning(
                        "ingestion_file_outside_root",
                        extra={"path": str(candidate), "root": str(root)},
                    )
                    continue
                files.append(candidate)
    return DiscoveredFiles(files, errors, ignored, outside_root)


def file_category(root: Path, file_path: Path) -> str | None:
    """Folder path of `file_path` relative to `root`, or `None` at the root itself."""
    relative_dir = file_path.relative_to(root).parent
    return None if relative_dir == Path(".") else relative_dir.as_posix()


def deletion_blocked_reason(
    enumeration_errors: list[str],
    present: int,
    existing: int,
    missing: int,
    max_delete_fraction: float,
    allow_mass_delete: bool = False,
) -> str | None:
    """Return why deleting `missing` stored documents must be withheld, or `None`.

    An incomplete walk always blocks deletion. Otherwise a walk that found
    no files, or one that would delete more than `max_delete_fraction` of
    the `existing` documents, blocks it unless `allow_mass_delete` is set.

    Parameters
    ----------
    enumeration_errors : list[str]
        Walk errors (see `discover_files`).
    present, existing, missing : int
        Files found, stored documents under the root, and stored documents
        whose files were not found.
    max_delete_fraction : float
        Largest share of `existing` one run may delete.
    allow_mass_delete : bool, optional
        Explicit operator override for the last two guards.

    Returns
    -------
    str | None
        `enumeration_incomplete`, `no_files_found`,
        `delete_fraction_exceeded`, or `None`.
    """
    if not missing:
        return None
    if enumeration_errors:
        return "enumeration_incomplete"
    if allow_mass_delete:
        return None
    if not present:
        return "no_files_found"
    if missing / existing > max_delete_fraction:
        return "delete_fraction_exceeded"
    return None


def resolved_source_path(source: str) -> str | None:
    """Resolve a persisted or discovered source path for spelling-insensitive comparison."""
    try:
        return str(Path(source.replace("\\", "/")).resolve())
    except OSError:
        return None


def _source_is_under_root(source: str, root: Path) -> bool:
    """Return whether a persisted `source` path resolves to `root` or one of its descendants.

    Limits deletion detection to documents that could have come from this
    root. A document ingested from another root is never treated as deleted.
    Matching compares resolved paths, not string prefixes, so `knowledge_base2`
    is not a child of `knowledge_base`.

    Parameters
    ----------
    source : str
        A persisted document's `source` value.
    root : Path
        The directory currently being walked by `ingest_path`.

    Returns
    -------
    bool
        True if `source` lies at or under `root`.
    """
    try:
        resolved_source = Path(source.replace("\\", "/")).resolve()
        resolved_root = root.resolve()
    except OSError:
        return False
    return resolved_source.is_relative_to(resolved_root)


class IngestionPipeline:
    """Runs a document through loader -> cleaner -> chunker -> embedder -> writer."""

    def __init__(
        self,
        config: AppConfig,
        vectorstore: VectorStore | None = None,
        embedder: Embedder | None = None,
        vision_provider: VisionProvider | None = None,
        graph_client: Neo4jClient | None = None,
    ) -> None:
        """Wire up the pipeline's stages from config (or injected instances).

        Parameters
        ----------
        config : AppConfig
            Application configuration.
        vectorstore : VectorStore | None, optional
            Vector store to write to; built from `config` if omitted.
        embedder : Embedder | None, optional
            Embedder to use; built from `config` if omitted.
        vision_provider : VisionProvider | None, optional
            Vision provider passed to `Writer`; built from
            `config.vision.provider` if omitted (`None` when the
            configured provider is `"none"`). Inject a test mock here to
            exercise vision-mode ingestion without config changes.
        graph_client : Neo4jClient | None, optional
            Graph client for the optional graph-ingestion stage (see
            `_run_graph_extraction`); built from `config.graph.enabled`
            if omitted (`None` when disabled). Inject a test double or
            `None` to exercise ingestion without a real Neo4j instance.
        """
        self._config = config
        self._vectorstore = vectorstore or build_vectorstore(config)
        self._embedder = embedder or build_embedder(config)
        self._cleaner = DefaultCleaner()
        self._chunker = get_chunker(config.chunking)
        self._writer = Writer(
            self._embedder, self._vectorstore, vision_provider or build_vision_provider(config)
        )
        self._graph_client = (
            graph_client if graph_client is not None else build_graph_client(config)
        )
        self._graph_writer = (
            GraphWriter(self._graph_client) if self._graph_client is not None else None
        )
        self._graph_llm = None
        self._graph_extraction_template = None
        self._pipeline_fingerprint = self._compute_pipeline_fingerprint()
        if (
            self._graph_client is not None
            and config.graph.extraction.enabled
            and config.graph.extraction.llm_extraction_enabled
        ):
            self._graph_llm = build_llm(config)
            self._graph_extraction_template = load_prompt_template(
                str(
                    config.agent_prompt_template_path(
                        config.graph.extraction.extraction_prompt_path
                    )
                )
            )
        self._graph_fingerprint = self._compute_graph_fingerprint()

    @property
    def vectorstore(self) -> VectorStore:
        """The `VectorStore` this pipeline writes to."""
        return self._vectorstore

    @property
    def pipeline_fingerprint(self) -> str:
        """Digest of the configuration that determines stored chunks and embeddings."""
        return self._pipeline_fingerprint

    def _compute_pipeline_fingerprint(self) -> str:
        """Hash the embedding, chunking, cleaner, and vision settings that shape stored chunks."""
        embedding = self._config.embedding
        vision = self._writer.vision_provider
        identity = {
            "revision": _PROCESSING_REVISION,
            "embedding": [
                embedding.provider,
                embedding.model_name,
                embedding.dimension,
                embedding.normalize,
            ],
            "chunking": self._config.chunking.model_dump(mode="json"),
            "cleaner": type(self._cleaner).__qualname__,
            "vision": (
                [vision.provider_name, vision.model_name, vision.prompt_version]
                if vision is not None
                else None
            ),
        }
        encoded = json.dumps(identity, sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _compute_graph_fingerprint(self) -> str:
        """Hash the graph extraction settings, prompt, and model that shape projected facts."""
        generation = self._config.generation
        template = self._graph_extraction_template
        identity = {
            "revision": _GRAPH_PROCESSING_REVISION,
            "extraction": self._config.graph.extraction.model_dump(mode="json"),
            "prompt": template.model_dump(mode="json") if template is not None else None,
            "llm": (
                [
                    generation.provider,
                    generation.model_name,
                    generation.temperature,
                    generation.seed,
                ]
                if self._graph_llm is not None
                else None
            ),
        }
        encoded = json.dumps(identity, sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _graph_revision(self, checksum: str, pipeline_fingerprint: str) -> str:
        """Return the value recorded for a complete projection of one stored revision."""
        encoded = json.dumps([checksum, pipeline_fingerprint, self._graph_fingerprint]).encode()
        return hashlib.sha256(encoded).hexdigest()

    def reset_graph(self, dataset_id: str) -> None:
        """Clear only the graph side of `dataset_id`, so the next ingest re-projects it.

        Deletes the dataset's graph facts and its recorded graph checksums;
        the vector store's chunks and checksums are untouched, so re-running
        ingestion rebuilds the graph from stored chunks without re-embedding.

        Parameters
        ----------
        dataset_id : str
            The dataset whose graph projection to clear.
        """
        if self._graph_writer is not None:
            self._graph_writer.delete_facts_by_dataset(dataset_id)
        self._vectorstore.clear_graph_checksums(dataset_id)

    def clear_dataset(self, dataset_id: str) -> None:
        """Remove every document (and cascade its chunks) tagged with dataset_id.

        For re-ingesting a namespace from a clean slate.

        Parameters
        ----------
        dataset_id : str
            The dataset namespace to clear.
        """
        self._vectorstore.delete_dataset(dataset_id)
        if self._graph_writer is not None:
            try:
                self._graph_writer.delete_facts_by_dataset(dataset_id)
            except Exception:
                logger.warning(
                    "Failed to clear graph facts for dataset %s", dataset_id, exc_info=True
                )

    def ingest_file(
        self,
        path: Path,
        dataset_id: str,
        category: str | None = None,
        caller: IngestCallerContext | None = None,
        source_override: str | None = None,
    ) -> dict[str, Any]:
        """Load, clean, chunk, embed, and persist a single file.

        Skips re-writing chunks if the file's checksum is unchanged since
        the last ingestion of the same (source, dataset_id).

        Parameters
        ----------
        path : Path
            File to read content and governance front matter from. Not
            necessarily the persisted document identity; see
            `source_override`.
        dataset_id : str
            Namespace tag stored on every chunk.
        category : str | None, optional
            Folder-derived category tag, by default None.
        caller : IngestCallerContext | None, optional
            The authenticated caller's governance identity, if any. `None`
            (the default) for the CLI, the scheduler, and `POST /ingest`
            when JWT auth is disabled or `insecure_dev_mode` let an
            unauthenticated request through. A new document takes its
            governance from the loaded front matter, with `tenant_id`
            resolved by `resolve_ingest_tenant_id` when `caller` is set. An
            existing document always keeps its recorded owner, roles, and
            classification (see `VectorStore.replace_document_chunks`); a
            caller-less ingest cannot change or clear them.
        source_override : str | None, optional
            When set, overrides the loaded document's `source` (normally
            `str(path)`) before it's persisted or used to resolve
            `document_id`. `POST /ingest` reads upload bytes from a
            temporary file but must persist the stable, caller-facing
            upload path as `source`. This keeps that path's `document_id`
            identity stable across re-uploads regardless of the temp
            filename any single request happened to stream through.

        Returns
        -------
        dict[str, Any]
            ``{"document_id", "chunks_written", "changed", "checksum"}``;
            `checksum` is the value this call found or committed.

        Raises
        ------
        ValueError
            If `path`'s extension isn't in `config.ingestion.supported_extensions`.
        IngestGovernanceError
            If `caller` is set and either: the loaded document's
            `tenant_id` names a different tenant than `caller.tenant_id`
            without `caller` holding a cross-tenant support role (see
            `rag.ingestion.governance.resolve_ingest_tenant_id`); or the
            existing document's recorded owner differs from the resolved
            tenant (see `_tenant_mismatch_policy`). The check runs before
            the unchanged-document shortcut and again inside the
            chunk-replacement transaction, so neither identical bytes nor
            a concurrent upload can bypass it.
        """
        path = Path(path)
        if path.suffix.lower() not in self._config.ingestion.supported_extensions:
            raise ValueError(f"Unsupported extension '{path.suffix}' for {path}")

        raw_document = get_loader(path).load(path)
        on_tenant_mismatch = self._tenant_mismatch_policy(caller, raw_document.tenant_id)
        updates: dict[str, Any] = {}
        if source_override is not None:
            updates["source"] = source_override
        if caller is not None:
            updates["tenant_id"] = resolve_ingest_tenant_id(raw_document.tenant_id, caller)
        if updates:
            raw_document = raw_document.model_copy(update=updates)
        checksum = self._document_checksum(path, raw_document)
        document_id, changed = self._vectorstore.get_or_create_document_id(
            source=raw_document.source,
            checksum=checksum,
            dataset_id=dataset_id,
            pipeline_fingerprint=self._pipeline_fingerprint,
        )

        requested = DocumentGovernance(
            tenant_id=raw_document.tenant_id,
            allowed_roles=raw_document.allowed_roles,
            classification=raw_document.classification,
        )
        stored: DocumentGovernance | None = None
        if on_tenant_mismatch == "reject" or self._writer.vision_provider is not None:
            stored = self._vectorstore.get_document_governance_record(document_id)
        # Checked even for unchanged bytes, so a refused caller gets the same
        # answer either way; the write below repeats it under the row lock.
        if on_tenant_mismatch == "reject":
            try:
                resolve_document_governance(document_id, stored, requested, "reject")
            except DocumentOwnershipConflict as exc:
                raise self._ownership_error(
                    document_id, raw_document.source, exc.existing_tenant_id
                ) from exc

        if not changed:
            logger.info(
                "skip_unchanged_document",
                extra={
                    "source": raw_document.source,
                    "document_id": document_id,
                    "dataset_id": dataset_id,
                },
            )
            self._repair_graph_projection(raw_document, document_id, dataset_id, category, checksum)
            return {
                "document_id": document_id,
                "chunks_written": 0,
                "changed": False,
                "checksum": checksum,
            }

        cleaned = self._cleaner.clean(raw_document.content)
        chunk_spans = self._chunker.split(cleaned, source_type=raw_document.source_type)
        # Enrichment (the vision cache key) uses the governance the write will
        # keep, not the request's; the write re-resolves it under the row lock.
        effective = resolve_document_governance(document_id, stored, requested, "preserve")
        chunks, vision_failures = self._writer.write_with_status(
            raw_document.model_copy(update=effective.model_dump()),
            document_id,
            chunk_spans,
            dataset_id=dataset_id,
            category=category,
            asset_base_dir=path.parent,
        )
        stored_fingerprint = self._pipeline_fingerprint + (
            _VISION_INCOMPLETE_SUFFIX if vision_failures else ""
        )
        # One transaction: the checksum and the chunk replacement commit together,
        # so a failure cannot leave the checksum ahead of the stored chunks.
        try:
            self._vectorstore.replace_document_chunks(
                document_id,
                checksum,
                chunks,
                pipeline_fingerprint=stored_fingerprint,
                governance=requested,
                on_tenant_mismatch=on_tenant_mismatch,
            )
        except DocumentOwnershipConflict as exc:
            raise self._ownership_error(
                document_id, raw_document.source, exc.existing_tenant_id
            ) from exc

        logger.info(
            "ingested_document",
            extra={
                "source": raw_document.source,
                "document_id": document_id,
                "chunk_count": len(chunks),
                "category": category,
                "dataset_id": dataset_id,
            },
        )
        # Runs after the Postgres commit. Postgres is the source of truth, and a
        # graph failure never fails this ingestion.
        self._run_graph_extraction(
            raw_document, document_id, dataset_id, category, checksum, chunks, stored_fingerprint
        )
        return {
            "document_id": document_id,
            "chunks_written": len(chunks),
            "changed": True,
            "checksum": checksum,
        }

    @staticmethod
    def _tenant_mismatch_policy(
        caller: IngestCallerContext | None, parsed_tenant_id: str | None
    ) -> TenantMismatchPolicy:
        """Decide whether a tenant differing from an existing document's owner is refused.

        Without a caller there is no identity to refuse, so the stored owner
        is kept. A support-role caller updating content without naming a
        tenant keeps it too. Any other caller is refused rather than
        silently reassigned, since ownership changes only through
        `VectorStore.set_document_governance`.
        """
        if caller is None or (caller.is_privileged and parsed_tenant_id is None):
            return "preserve"
        return "reject"

    @staticmethod
    def _ownership_error(
        document_id: str, source: str, existing_tenant_id: str | None
    ) -> IngestGovernanceError:
        """Build the error raised when a write would change `document_id`'s owner."""
        owner = "shared (no tenant)" if existing_tenant_id is None else repr(existing_tenant_id)
        return IngestGovernanceError(
            f"document_id={document_id!r} (source={source!r}) is owned by {owner}; "
            "ingestion cannot change a document's owner. Use the administrative "
            "governance operation (scripts/set_document_governance.py)."
        )

    def _document_checksum(self, path: Path, raw_document: RawDocument) -> str:
        """Return the change-detection checksum for `path`.

        The sha256 of the file's bytes. When a vision provider is configured,
        each referenced local image's digest (or `missing`) is folded in too,
        so replacing or removing an image re-ingests the document and drops
        its stale vision chunk; a document with no image references keeps
        its plain-bytes checksum. A reference outside the document's
        directory is never read (see `resolve_contained_asset`).
        """
        digest = hashlib.sha256(path.read_bytes())
        if self._writer.vision_provider is None:
            return digest.hexdigest()
        for anchor in sorted(set(_IMAGE_REFERENCE_RE.findall(raw_document.content))):
            if "://" in anchor:
                continue
            asset = resolve_contained_asset(path.parent, anchor)
            if asset is None:
                asset_digest = "outside"
            elif asset.is_file():
                asset_digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            else:
                asset_digest = "missing"
            digest.update(f"|{anchor}|{asset_digest}".encode())
        return digest.hexdigest()

    def _graph_extraction_active(self) -> bool:
        """Whether graph extraction is configured and its client/writer exist."""
        return (
            self._config.graph.enabled
            and self._config.graph.extraction.enabled
            and self._graph_client is not None
            and self._graph_writer is not None
        )

    def _repair_graph_projection(
        self,
        raw_document: RawDocument,
        document_id: str,
        dataset_id: str,
        category: str | None,
        checksum: str,
    ) -> None:
        """Re-project an unchanged document whose recorded graph checksum is behind.

        Covers a graph write that failed after the vector commit, a graph-only
        reset, graph extraction enabled after the document was ingested, and
        a changed graph extraction configuration or prompt.
        Uses the stored chunks, so nothing is re-embedded, and their
        lifecycle metadata rather than the current request's;
        `_run_graph_extraction` applies the recorded access governance.
        """
        if not self._graph_extraction_active():
            return
        try:
            # An unchanged document's stored fingerprint is the current one.
            expected = self._graph_revision(checksum, self._pipeline_fingerprint)
            if self._vectorstore.get_graph_checksum(document_id) == expected:
                return
            chunks = self._vectorstore.get_chunks_by_source(raw_document.source, dataset_id)
        except Exception:
            # e.g. a database not yet migrated by scripts/init_db.py; never fail the ingest.
            logger.warning("Graph projection check failed for %s", document_id, exc_info=True)
            return
        if chunks:
            stored = chunks[0].metadata
            raw_document = raw_document.model_copy(
                update={
                    "status": stored.status,
                    "document_version": stored.document_version,
                    "trust_level": stored.trust_level,
                    "supersedes_source": stored.supersedes_source,
                    "title": stored.title,
                }
            )
        logger.info(
            "graph_projection_repair",
            extra={"document_id": document_id, "dataset_id": dataset_id, "chunks": len(chunks)},
        )
        self._run_graph_extraction(
            raw_document,
            document_id,
            dataset_id,
            category,
            checksum,
            chunks,
            self._pipeline_fingerprint,
        )

    def _run_graph_extraction(
        self,
        raw_document: RawDocument,
        document_id: str,
        dataset_id: str,
        category: str | None,
        checksum: str,
        chunks: list[Chunk],
        pipeline_fingerprint: str,
    ) -> GraphExtractionStats | None:
        """Run graph extraction for one document. Returns `None` when graph extraction is disabled.

        Resolves `supersedes_document_id` with the path-suffix rule that
        `retrieval/freshness.py` uses, then delegates to
        `extract_and_write_for_document`. Any exception is logged and
        swallowed, so a graph failure never fails the ingestion. Only a
        complete projection (`GraphExtractionStats.complete`) records
        `checksum` as the document's graph checksum, so a failure leaves
        it behind and the next unchanged re-ingest retries (see
        `_repair_graph_projection`).

        Runs under `VectorStore.graph_projection_lock` and only while
        `checksum` and `pipeline_fingerprint` are still the document's
        stored values, so an older ingestion that reaches this stage late,
        including one with the same bytes but an older processing
        configuration, cannot replace a newer revision's projection. The
        owner, roles, and classification are read from the document record
        under that lock, never taken from the request, and a document with
        none recorded is not projected.

        Returns
        -------
        GraphExtractionStats | None
            `None` when graph extraction is disabled, otherwise the stats
            from `extract_and_write_for_document`.
        """
        if not self._graph_extraction_active():
            return None
        assert self._graph_client is not None and self._graph_writer is not None
        try:
            with self._vectorstore.graph_projection_lock(document_id):
                revision = self._vectorstore.get_document_revision(document_id)
                if revision != (checksum, pipeline_fingerprint):
                    logger.info(
                        "graph_projection_superseded",
                        extra={"document_id": document_id, "dataset_id": dataset_id},
                    )
                    return None
                governance = self._vectorstore.get_document_governance_record(document_id)
                if governance is None:
                    logger.warning(
                        "graph_projection_skipped_no_governance",
                        extra={"document_id": document_id, "dataset_id": dataset_id},
                    )
                    return None
                raw_document = raw_document.model_copy(update=governance.model_dump())
                return self._project_document(
                    raw_document,
                    document_id,
                    dataset_id,
                    category,
                    checksum,
                    chunks,
                    pipeline_fingerprint,
                )
        except Exception:
            logger.warning("Graph extraction failed for %s", document_id, exc_info=True)
            return None

    def _project_document(
        self,
        raw_document: RawDocument,
        document_id: str,
        dataset_id: str,
        category: str | None,
        checksum: str,
        chunks: list[Chunk],
        pipeline_fingerprint: str,
    ) -> GraphExtractionStats:
        """Write one document's graph projection; the caller holds its projection lock."""
        assert self._graph_client is not None and self._graph_writer is not None
        supersedes_document_id = None
        if raw_document.supersedes_source:
            versions = self._vectorstore.list_document_versions(dataset_id)
            supersedes_document_id = next(
                (
                    v.document_id
                    for v in versions
                    if source_matches_relevant(v.source, raw_document.supersedes_source)
                ),
                None,
            )
        stats = extract_and_write_for_document(
            self._graph_writer,
            self._graph_client,
            self._config,
            self._graph_llm,
            self._graph_extraction_template,
            document_id=document_id,
            dataset_id=dataset_id,
            tenant_id=raw_document.tenant_id,
            source=raw_document.source,
            title=raw_document.title,
            category=category,
            classification=raw_document.classification,
            status=raw_document.status,
            document_version=raw_document.document_version,
            trust_level=raw_document.trust_level,
            allowed_roles=raw_document.allowed_roles,
            checksum=checksum,
            supersedes_document_id=supersedes_document_id,
            chunks=chunks,
        )
        if stats.complete:
            self._vectorstore.set_graph_checksum(
                document_id,
                checksum,
                pipeline_fingerprint=pipeline_fingerprint,
                graph_revision=self._graph_revision(checksum, pipeline_fingerprint),
            )
        else:
            logger.warning("Graph projection incomplete for %s", document_id)
        return stats

    def ingest_path(
        self, path: Path, dataset_id: str, *, allow_mass_delete: bool = False
    ) -> IngestionStats:
        """Ingest a single file, or recursively ingest a directory tree.

        Every chunk is tagged with `dataset_id`; walking a directory also
        tags each chunk's `category` from the file's path relative to
        `path` (see `discover_files` for which files are included).

        For a directory target only, also deletes stored documents under
        this root whose files are gone (see `_source_is_under_root`), unless
        `deletion_blocked_reason` withholds it: the walk had errors, found
        no files, or would delete more than
        `ingestion.max_delete_fraction` of the root's documents.

        Parameters
        ----------
        path : Path
            A single file, or a directory to walk recursively.
        dataset_id : str
            Namespace tag stored on every chunk.
        allow_mass_delete : bool, optional
            Delete even when the walk found no files or the fraction is
            exceeded. An incomplete walk still never deletes.

        Returns
        -------
        IngestionStats
            Aggregate counts plus one `ingest_file`-shaped entry (with an
            added `"status"` key: `"new"`/`"changed"`/`"unchanged"`) per
            file processed, in `.results`, and any withheld deletion.
        """
        path = Path(path)
        existing_sources = set(self._vectorstore.list_document_sources(dataset_id))

        if not path.is_dir():
            result = self.ingest_file(path, dataset_id)
            discovered = [str(path)]
            return self._aggregate_ingestion_stats(
                [result], discovered, dataset_id, existing_sources, detect_deletions=False
            )

        discovery = discover_files(path, self._config.ingestion.supported_extensions)
        scoped_existing_sources = {
            source for source in existing_sources if _source_is_under_root(source, path)
        }
        # Reuse an earlier spelling of the same file (relative vs absolute,
        # either separator), so its document_id never churns.
        spelling_by_resolved = {resolved_source_path(s): s for s in scoped_existing_sources}
        results = []
        discovered = []
        for file_path in discovery.files:
            persisted = spelling_by_resolved.get(
                resolved_source_path(str(file_path)), str(file_path)
            )
            results.append(
                self.ingest_file(
                    file_path,
                    dataset_id,
                    category=file_category(path, file_path),
                    source_override=persisted if persisted != str(file_path) else None,
                )
            )
            discovered.append(persisted)
        missing = scoped_existing_sources - set(discovered)
        blocked = deletion_blocked_reason(
            discovery.errors,
            len(discovered),
            len(scoped_existing_sources),
            len(missing),
            self._config.ingestion.max_delete_fraction,
            allow_mass_delete,
        )
        if blocked is not None:
            logger.warning(
                "ingest_deletion_withheld",
                extra={"dataset_id": dataset_id, "candidates": len(missing), "reason": blocked},
            )
        stats = self._aggregate_ingestion_stats(
            results,
            discovered,
            dataset_id,
            scoped_existing_sources,
            detect_deletions=blocked is None,
        )
        return stats.model_copy(
            update={
                "deletion_candidates": len(missing),
                "deletion_blocked_reason": blocked,
                "enumeration_errors": discovery.errors,
            }
        )

    def delete_sources(self, dataset_id: str, sources: set[str]) -> int:
        """Hard-delete the documents at `sources` (chunks cascade) and their graph facts.

        Graph cleanup failures are logged, never raised; the Postgres delete
        has already removed the document from every retrieval path.

        Parameters
        ----------
        dataset_id : str
            Dataset the sources belong to.
        sources : set[str]
            Persisted `source` values to delete.

        Returns
        -------
        int
            Number of `documents` rows deleted.
        """
        if not sources:
            return 0
        deleted_document_ids: list[str] = []
        if self._graph_writer is not None:
            # Resolved before the Postgres delete, which returns only a count.
            versions = self._vectorstore.list_document_versions(dataset_id)
            deleted_document_ids = [v.document_id for v in versions if v.source in sources]
        deleted_count = self._vectorstore.delete_documents_by_source(dataset_id, sorted(sources))
        if self._graph_writer is not None:
            for document_id in deleted_document_ids:
                try:
                    self._graph_writer.delete_facts_by_document(document_id)
                except Exception:
                    logger.warning(
                        "Failed to delete graph facts for removed document %s",
                        document_id,
                        exc_info=True,
                    )
        return deleted_count

    @property
    def checksum_is_file_digest(self) -> bool:
        """Whether a document's stored checksum is exactly the sha256 of its file bytes.

        True when no vision provider folds image digests into the checksum
        and no graph projection could need repair, so an unchanged file whose
        stored `pipeline_fingerprint` also matches can be skipped without
        loading it.
        """
        return self._writer.vision_provider is None and not self._graph_extraction_active()

    def _aggregate_ingestion_stats(
        self,
        results: list[dict[str, Any]],
        discovered_sources: list[str],
        dataset_id: str,
        existing_sources_before: set[str],
        detect_deletions: bool,
    ) -> IngestionStats:
        """Classify each file's status, delete removed documents, and total chunk counts."""
        deleted_count = 0
        if detect_deletions:
            # A file may have reappeared since the walk.
            missing = existing_sources_before - set(discovered_sources)
            deleted_count = self.delete_sources(
                dataset_id, {s for s in missing if not Path(s.replace("\\", "/")).exists()}
            )

        new_count = changed_count = unchanged_count = 0
        chunks_embedded = 0
        reused_document_ids: list[str] = []
        for source, result in zip(discovered_sources, results, strict=True):
            if not result["changed"]:
                status = "unchanged"
                unchanged_count += 1
                reused_document_ids.append(result["document_id"])
            elif source in existing_sources_before:
                status = "changed"
                changed_count += 1
                chunks_embedded += result["chunks_written"]
            else:
                status = "new"
                new_count += 1
                chunks_embedded += result["chunks_written"]
            result["status"] = status

        chunks_reused = 0
        if reused_document_ids:
            counts = self._vectorstore.count_chunks_by_document(dataset_id)
            chunks_reused = sum(counts.get(doc_id, 0) for doc_id in reused_document_ids)

        return IngestionStats(
            discovered=len(discovered_sources),
            new=new_count,
            changed=changed_count,
            unchanged=unchanged_count,
            deleted=deleted_count,
            chunks_embedded=chunks_embedded,
            chunks_reused=chunks_reused,
            results=results,
            vision_stats=self._writer.vision_stats if self._writer.vision_provider else None,
        )


def main() -> None:
    """CLI entrypoint: parse args and run `IngestionPipeline.ingest_path`."""
    from rag.logging_config import configure_logging

    parser = argparse.ArgumentParser(description="Ingest a file or directory into the vector store")
    parser.add_argument("path", help="File or directory to ingest")
    parser.add_argument(
        "--dataset-id",
        required=True,
        help="Namespace tag stored on every chunk (e.g. 'techfusion'). Required; "
        "isolates this ingestion from every other dataset at retrieval/eval time.",
    )
    parser.add_argument("--config", default=None, help="Override config/default.yaml")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete every existing document/chunk tagged with --dataset-id before ingesting.",
    )
    parser.add_argument(
        "--allow-mass-delete",
        action="store_true",
        help="Delete documents whose files are gone even if the directory is empty or more "
        "than ingestion.max_delete_fraction of them would go. An incomplete walk never deletes.",
    )
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    configure_logging(config.app.log_level)

    pipeline = IngestionPipeline(config)
    if args.clear:
        pipeline.clear_dataset(args.dataset_id)
        print(f"Cleared dataset '{args.dataset_id}'")
    stats = pipeline.ingest_path(
        Path(args.path), args.dataset_id, allow_mass_delete=args.allow_mass_delete
    )
    for result in stats.results:
        print(result)
    print(
        f"discovered={stats.discovered} new={stats.new} changed={stats.changed} "
        f"unchanged={stats.unchanged} deleted={stats.deleted} "
        f"chunks_embedded={stats.chunks_embedded} chunks_reused={stats.chunks_reused}"
    )
    if stats.vision_stats is not None:
        v = stats.vision_stats
        avg_ms = v.total_latency_ms / v.cache_misses if v.cache_misses else 0.0
        print(
            f"vision: images_processed={v.images_processed} cache_hits={v.cache_hits} "
            f"cache_misses={v.cache_misses} avg_call_latency_ms={avg_ms:.1f}"
        )
    for error in stats.enumeration_errors:
        print(f"walk error: {error}", file=sys.stderr)
    if stats.deletion_blocked_reason is not None:
        print(
            f"deletion withheld ({stats.deletion_blocked_reason}): "
            f"{stats.deletion_candidates} stored document(s) have no file. "
            "Re-run with --allow-mass-delete to delete them.",
            file=sys.stderr,
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
