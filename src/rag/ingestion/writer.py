"""Ingestion stage 5: embed chunk texts and build persistable Chunk objects.

Deliberately does NOT persist the built chunks itself (previously it did,
via `VectorStore.add_chunks`, called separately from and non-atomically
with `IngestionPipeline.ingest_file`'s checksum commit). Persistence now
happens as one atomic step, `VectorStore.replace_document_chunks`, called
by `ingest_file` once this stage's chunks are ready -- see that method's
docstring for the data-loss bug this closes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

from rag.embedders.base import Embedder
from rag.ingestion.asset_paths import resolve_contained_asset
from rag.retrieval.field_policy import combine_scannable_fields, detect_sensitive_field_ids
from rag.schemas import Chunk, ChunkMetadata, ChunkSpan, RawDocument, VisionCallStats
from rag.vectorstore.base import VectorStore
from rag.vision.base import VisionProvider

logger = logging.getLogger(__name__)

_IMAGE_ALT_TEXT_RE = re.compile(r"^!\[([^\]\[]*)\]")


def vision_cache_prompt_key(
    prompt_version: str, alt_text: str | None, tenant_id: str | None
) -> str:
    """Return the cache's `prompt_version` key: the provider's version plus a context digest.

    The digest covers every per-document input to the vision prompt (alt
    text) and the owning tenant, so a description is never reused across
    different alt text or across tenants. Only the digest is stored.
    """
    context = json.dumps([tenant_id, alt_text], ensure_ascii=True)
    return f"{prompt_version}|ctx={hashlib.sha256(context.encode()).hexdigest()[:32]}"


class Writer:
    """Embeds chunk texts and builds the resulting `Chunk` objects.

    Does not persist them; see the module docstring for why persistence
    was moved to `VectorStore.replace_document_chunks`.
    """

    def __init__(
        self,
        embedder: Embedder,
        vectorstore: VectorStore,
        vision_provider: VisionProvider | None = None,
    ) -> None:
        """Store the embedder/vectorstore/vision provider this writer will use.

        Parameters
        ----------
        embedder : Embedder
            Embedder used to vectorize chunk texts.
        vectorstore : VectorStore
            Vector store the resulting chunks are persisted to.
        vision_provider : VisionProvider | None, optional
            When set, a vision-generated sibling chunk is added for every
            image span (see `_with_vision_siblings`). `None` (the default)
            means text-only image handling: no image bytes are read, no
            network call is made.
        """
        self._embedder = embedder
        self._vectorstore = vectorstore
        self._vision_provider = vision_provider
        self.vision_stats = VisionCallStats()

    @property
    def vision_provider(self) -> VisionProvider | None:
        """The configured `VisionProvider`, or `None` for text-only image handling."""
        return self._vision_provider

    def write(
        self,
        document: RawDocument,
        document_id: str,
        chunk_spans: list[ChunkSpan],
        dataset_id: str,
        category: str | None = None,
        asset_base_dir: Path | None = None,
    ) -> list[Chunk]:
        """Embed `chunk_spans` and build `Chunk`s from `document`'s metadata.

        Does not persist the result; the caller (`IngestionPipeline.
        ingest_file`) is responsible for passing the returned chunks to
        `VectorStore.replace_document_chunks` so the checksum commit and
        chunk write happen atomically.

        Parameters
        ----------
        document : RawDocument
            The source document these chunks were split from.
        document_id : str
            Stable id of `document`, used as the `Chunk.id`/`chunk_id` prefix.
        chunk_spans : list[ChunkSpan]
            Chunk spans (text plus structural hints), in document order.
        dataset_id : str
            Namespace tag stored on every chunk.
        category : str | None, optional
            Folder-derived category tag, by default None.
        asset_base_dir : Path | None, optional
            Directory image `source_anchor`s are read from: the physical
            file's own directory (a staged upload's staging directory, not
            its final location). Defaults to `document.source`'s directory.

        Returns
        -------
        list[Chunk]
            The built chunks, each with its embedding set, not yet persisted.
        """
        return self.write_with_status(
            document, document_id, chunk_spans, dataset_id, category, asset_base_dir
        )[0]

    def write_with_status(
        self,
        document: RawDocument,
        document_id: str,
        chunk_spans: list[ChunkSpan],
        dataset_id: str,
        category: str | None = None,
        asset_base_dir: Path | None = None,
    ) -> tuple[list[Chunk], int]:
        """Like `write`, also returning how many vision calls failed.

        Returns
        -------
        tuple[list[Chunk], int]
            The built chunks, and the number of images whose vision
            description could not be produced this call. A non-zero count
            means the document's vision enrichment is incomplete.
        """
        vision_failures = 0
        if self._vision_provider is not None:
            base_dir = asset_base_dir or Path(document.source).parent
            chunk_spans, vision_failures = self._with_vision_siblings(
                chunk_spans, document, base_dir
            )
        texts = [span.text for span in chunk_spans]
        embeddings = self._embedder.embed_documents(texts)
        chunk_ids = [f"{document_id}_{i}" for i in range(len(chunk_spans))]
        parent_chunk_ids = self._compute_parent_chunk_ids(chunk_spans, chunk_ids)
        chunks = [
            Chunk(
                id=chunk_ids[i],
                content=span.text,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    chunk_id=chunk_ids[i],
                    source=document.source,
                    source_type=document.source_type,
                    title=document.title,
                    author=document.author,
                    url=document.url,
                    created_at=document.created_at,
                    last_modified=document.last_modified,
                    language=document.language,
                    chunk_index=i,
                    category=category,
                    dataset_id=dataset_id,
                    content_type=span.content_type or "prose",
                    section_path=span.section_path,
                    code_language=span.code_language,
                    table_headers=span.table_headers,
                    attachment_name=span.attachment_name,
                    source_anchor=span.source_anchor,
                    parent_chunk_id=parent_chunk_ids[i],
                    vision_generated=span.vision_generated,
                    vision_description=span.vision_description,
                    sensitive_field_ids=detect_sensitive_field_ids(
                        combine_scannable_fields(
                            span.text,
                            source=document.source,
                            section_path=span.section_path,
                            attachment_name=span.attachment_name,
                            source_anchor=span.source_anchor,
                        )
                    )
                    or None,
                    tenant_id=document.tenant_id,
                    allowed_roles=document.allowed_roles,
                    classification=document.classification,
                    status=document.status,
                    document_version=document.document_version,
                    effective_from=document.effective_from,
                    trust_level=document.trust_level,
                    doc_source_type=document.doc_source_type,
                    supersedes_source=document.supersedes_source,
                    page=span.page,
                ),
                embedding=embedding,
            )
            for i, (span, embedding) in enumerate(zip(chunk_spans, embeddings, strict=True))
        ]
        return chunks, vision_failures

    @staticmethod
    def _compute_parent_chunk_ids(
        chunk_spans: list[ChunkSpan], chunk_ids: list[str]
    ) -> list[str | None]:
        """Link each non-prose span to the nearest preceding prose chunk in its section.

        One linear pass over `chunk_spans` in document order. A table/code/
        configuration/chart/image span's `parent_chunk_id` is the most
        recently seen prose chunk sharing its `section_path`, approximating
        "the paragraph introducing this section" without a full parse tree.
        Prose spans get `None`, as does a non-prose span with no preceding
        prose in its section (e.g. a table opening a section before any
        paragraph).

        Parameters
        ----------
        chunk_spans : list[ChunkSpan]
            Chunk spans, in document order.
        chunk_ids : list[str]
            Chunk ids in the same order/length as `chunk_spans`.

        Returns
        -------
        list[str | None]
            One parent chunk id (or None) per span, same order.
        """
        parent_ids: list[str | None] = []
        last_prose_id_by_section: dict[str | None, str] = {}
        for span, chunk_id in zip(chunk_spans, chunk_ids, strict=True):
            if (span.content_type or "prose") == "prose":
                parent_ids.append(None)
                last_prose_id_by_section[span.section_path] = chunk_id
            else:
                parent_ids.append(last_prose_id_by_section.get(span.section_path))
        return parent_ids

    def _with_vision_siblings(
        self, chunk_spans: list[ChunkSpan], document: RawDocument, asset_base_dir: Path
    ) -> tuple[list[ChunkSpan], int]:
        """Insert a vision-generated sibling span immediately after each image span.

        Only called when a `VisionProvider` is configured. For each
        `content_type="image"` span, resolves `source_anchor` inside
        `asset_base_dir` (see `resolve_contained_asset`; a reference that
        could escape it is never read), and consults the image-description
        cache before calling `VisionProvider.describe_image`. The cache key
        covers the image bytes, provider, model, prompt version, alt text,
        and tenant (see `vision_cache_prompt_key`). The original
        caption/alt-text span is never modified.

        A `describe_image` failure (unreachable provider, timeout,
        unparsable response) is logged and counted rather than propagated:
        that one image gets no vision sibling, and the caller records the
        document as needing another attempt.

        Parameters
        ----------
        chunk_spans : list[ChunkSpan]
            Chunk spans, in document order, before vision expansion.
        document : RawDocument
            Source document; its `source` is the citation-facing path
            recorded in the description cache.
        asset_base_dir : Path
            Directory the image bytes are actually read from.

        Returns
        -------
        tuple[list[ChunkSpan], int]
            `chunk_spans` with a vision-generated sibling inserted after
            each image span whose asset file was found on disk and whose
            `describe_image` call succeeded, and the number of failed calls.
        """
        assert self._vision_provider is not None  # only called from write() when set
        provider = self._vision_provider
        result: list[ChunkSpan] = []
        failures = 0
        for span in chunk_spans:
            result.append(span)
            if span.content_type != "image" or not span.source_anchor:
                continue
            image_path = resolve_contained_asset(asset_base_dir, span.source_anchor)
            if image_path is None:
                logger.warning(
                    "vision_asset_outside_document_directory",
                    extra={"source_anchor": span.source_anchor},
                )
                continue
            if not image_path.is_file():
                continue

            checksum = hashlib.sha256(image_path.read_bytes()).hexdigest()
            self.vision_stats.images_processed += 1
            alt_match = _IMAGE_ALT_TEXT_RE.match(span.text)
            alt_text = alt_match.group(1) if alt_match else None
            prompt_key = vision_cache_prompt_key(
                provider.prompt_version, alt_text, document.tenant_id
            )
            description = self._vectorstore.get_cached_image_description(
                checksum, provider.provider_name, provider.model_name, prompt_key
            )
            if description is None:
                self.vision_stats.cache_misses += 1
                call_start = time.perf_counter()
                try:
                    description = provider.describe_image(image_path, alt_text=alt_text)
                except Exception:
                    logger.warning(
                        "vision_provider_call_failed",
                        extra={
                            "source_anchor": span.source_anchor,
                            "provider": provider.provider_name,
                        },
                        exc_info=True,
                    )
                    failures += 1
                    continue
                self.vision_stats.total_latency_ms += (time.perf_counter() - call_start) * 1000
                self._vectorstore.cache_image_description(
                    image_checksum=checksum,
                    source_path=str(Path(document.source).parent / span.source_anchor),
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    prompt_version=prompt_key,
                    description=description,
                )
            else:
                self.vision_stats.cache_hits += 1

            result.append(
                ChunkSpan(
                    text=description,
                    content_type="image",
                    section_path=span.section_path,
                    attachment_name=span.attachment_name,
                    source_anchor=span.source_anchor,
                    vision_generated=True,
                    vision_description=description,
                    page=span.page,
                )
            )
        return result, failures
