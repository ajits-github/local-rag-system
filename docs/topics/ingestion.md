# Ingestion & Chunking

Documents are loaded per source type (Markdown, plain text, HTML, PDF,
DOCX), normalized by a cleaner, then split into chunks by a chunker. The
default chunker, `structured_markdown`, keeps tables, fenced code/config
blocks, and standalone images atomic instead of letting a naive
recursive-character splitter cut through them, and tags each chunk with
structural metadata (`content_type`, `section_path`, `page`,
`parent_chunk_id`) rather than treating a document as one flat string.

Ingestion is incremental and idempotent: re-ingesting an unchanged file is
a no-op (checksum-based), unless the embedding, chunking, cleaner, or vision
configuration changed since it was stored (`documents.pipeline_fingerprint`),
in which case it is rebuilt; an edited file is re-chunked under its existing
`document_id`, and documents removed from a directory target are detected
and deleted from the vector store on the next run. An opt-in scheduler
(`python -m rag.ingestion.scheduler`) repeats this on a timer with guards
against empty or unreadable directories; see
[Freshness & Document Lifecycle](freshness-lifecycle.md#scheduled-directory-ingestion).

For the full design (element model, relationship linkage between a table/
image and its nearest preceding prose, layout-aware PDF/DOCX extraction),
see:

- [Multimodal + Relationship-Aware Ingestion](../architecture.md#multimodal-relationship-aware-ingestion)
- [Layout-Aware Document Ingestion and Vision](../architecture.md#layout-aware-document-ingestion-and-vision)
- API reference: [Loaders](../reference/loaders.md), [Chunkers](../reference/chunkers.md), [Ingestion](../reference/ingestion.md)

## Metadata: category, dataset_id, and structured-content tags

`ChunkMetadata.category` is the ingested file's folder path relative to
whatever root `ingest_path()` walked (e.g. `security`, or `security/sub`
for nested folders); `None` for a single-file ingest or an API upload,
which have no folder context. Derived in `ingestion/pipeline.py`'s
`ingest_path()`, not by any loader.

Beyond `category`/`dataset_id`, `ChunkMetadata` also carries structural
hints originating from `ChunkSpan` (`schemas.py`): `content_type`
(`"prose"` default, or `"table"`/`"code"`/`"configuration"`/`"chart"`),
`section_path` (the Markdown heading breadcrumb, e.g. `"Setup > Docker"`),
`code_language`, `table_headers`, and `attachment_name`/`source_anchor`
(local asset links, e.g. an embedded `.svg`/`.png`/`.pdf`). Only the
`structured_markdown` chunker (`chunkers/structured_markdown.py`, the
default `chunking.provider`) populates these beyond the prose default,
it walks Markdown line-by-line keeping fenced code/config blocks and
tables atomic instead of letting `RecursiveCharacterChunker` slice through
them, and tags chart-like fenced blocks (a ` ```text ` fence immediately
followed by an emphasis-wrapped caption paragraph) as `content_type:
chart`. `Writer.write` backfills `content_type="prose"` for any span that
leaves it unset, so a persisted chunk's `content_type` is never `None`.
`eval/content_type.py` re-runs this same chunker over gold-referenced
documents to bucket eval questions by structured-content type (table /
code_configuration / chart / prose / multi_hop / unanswerable) for
`eval/report_content_type.py`'s breakdown report, it reuses the real
loader→cleaner→chunker chain rather than a separate classifier, so it
stays correct as chunking logic evolves.

`category`, `dataset_id`, and `content_type` are all in
`VectorStore.base`'s `ALLOWED_FILTER_FIELDS` (an explicit whitelist, so a
`filters` dict can never inject an arbitrary SQL column), so `POST
/query`'s `filters` can restrict retrieval to any of them directly.

For Markdown with a YAML front-matter block (`title`/`owner`/
`last_reviewed`), `loaders/text_loader.py` parses it for
`title`/`author`/`last_modified` and strips the block before chunking;
plain `.txt` or front-matter-less `.md` fall back to filename/filesystem
timestamps as before.

## Upgrading an existing database

The release that added `documents.pipeline_fingerprint`, the recorded governance
columns (`owner_tenant_id`, `allowed_roles`, `classification`,
`governance_recorded`), the `document_governance_audit` table, and per-dataset
upload directories needs a one-time upgrade. Run it with ingestion
stopped, so nothing writes while rows and files move.

1. Back up PostgreSQL (`pg_dump`) and `data/uploads/`.
2. Stop the API and any scheduled scan.
3. Run `python scripts/init_db.py`. It adds the columns and the audit table, and
   records each document's governance from its first chunk. It is idempotent.
4. Run `python scripts/migrate_legacy_uploads.py` (a dry run) and review each line:
   - `would_copy`: the file's bytes match the document; it will be copied into the
     dataset's directory.
   - `foreign_bytes`: the shared legacy file now holds another dataset's upload.
     The document's chunks are intact, but its original file is gone; re-upload it
     after the migration.
   - `missing`: no file on disk; only the stored path changes.
   - `assets_unverified`: referenced images that will be copied as found, only for
     a document whose own bytes verified. Legacy extracted images shared one
     folder, so check them if vision is on.
   - `assets_quarantined`: referenced images that will not be copied, because the
     document failed verification or the reference leaves the upload directory.
     Review them by hand.
   - `conflict_target_exists`: a document already uses the new path; resolve it by hand.
5. Run it again with `--apply`. Every `document_id`, chunk, and embedding is kept,
   so a later re-upload of the same filename to the same dataset replaces that
   document instead of creating a duplicate. Legacy files are copied, never
   deleted; remove `data/uploads/<name>` files yourself once verified.
6. Restart, then rebuild. Every existing document has no fingerprint, so its next
   ingest re-chunks and re-embeds it once (and re-projects its graph when graph
   extraction is on). Directory datasets rebuild on the next `make ingest` or
   scheduled scan. API uploads are only rebuilt when re-uploaded: re-upload them
   through the authenticated API. A caller-less re-ingest keeps each document's
   recorded owner, roles and classification (`KNOWN_ISSUES.md` SEC-027), so
   re-ingesting `data/uploads/<dataset dir>/` with the CLI is safe for governance
   once step 3 has backfilled it. Check that first:
   `SELECT count(*) FROM documents d WHERE NOT governance_recorded AND EXISTS
   (SELECT 1 FROM chunks c WHERE c.document_id = d.document_id)` must be 0.
7. Check what is still unrebuilt:
   `SELECT dataset_id, count(*) FROM documents WHERE pipeline_fingerprint IS NULL GROUP BY 1`.

With graph extraction on, `documents.graph_checksum` now holds a graph revision
rather than the plain content checksum, so each document's graph projection is
rebuilt once, from its stored chunks, on its next ingest. No re-embedding is
involved. The scheduler's `lock_stale_seconds` setting no longer exists (its scan
lease is a Postgres advisory lock) and is ignored if still present.

Rollback: restore the backup, or run the previous release against the migrated
database (it ignores the new columns, but it looks for uploads directly under
`data/uploads/`, so re-uploads would create new documents).
