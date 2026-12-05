# Known Issues

This file tracks confirmed defects, security/reliability risks, architectural
limitations, production-hardening gaps, and known constraints discovered
through implementation, testing, evaluation, and audits of this local RAG
system. It is a reformatted, structured version of the project's original
interview-prep issue log; no issue was deleted, invented, or re-severitized
without basis. Detailed chronological session history remains in
`PROJECT_JOURNAL.md`.

## Status Legend

- **OPEN**: confirmed, reproducible, not yet fixed, no accepted-limitation decision made.
- **IN PROGRESS**: partially fixed; a known sub-gap remains, tracked explicitly below.
- **FIXED**: a concrete code/config/test change closed the issue; evidence is cited.
- **ACCEPTED LIMITATION**: understood, deliberately not fixed (scope, cost, or a documented tradeoff), not hidden.
- **NEEDS VERIFICATION**: evidence of a possible issue exists, but it has not been reproduced or proven.

## Severity Legend

- **CRITICAL**: silent data loss/corruption, an authorization/security bypass that could expose protected data, or a production-breaking failure with no safeguard.
- **MAJOR**: a real, reproducible correctness or security defect with measurable impact; required a structural fix.
- **MODERATE**: a real defect or gap with narrower scope, a measurement artifact that misled a decision, or an infrastructure/tooling issue with a workaround.
- **MINOR**: a tooling/methodology finding, a documented tradeoff, or an edge case with negligible practical impact.

## Summary Table

| ID | Severity | Status | Area | Title |
|---|---|---|---|---|
| RET-001 | MODERATE | ACCEPTED LIMITATION | Retrieval | Retrieval window too narrow for one document |
| RET-002 | MINOR | ACCEPTED LIMITATION | Retrieval | Embedding and chunk-size changes each traded one metric for another |
| RET-003 | MINOR | ACCEPTED LIMITATION | Retrieval | Hybrid retrieval's headline recall hid how each retriever contributed |
| RET-004 | MODERATE | ACCEPTED LIMITATION | Retrieval | A cross-encoder changed answers without changing retrieved evidence |
| BUG-009 | MAJOR | OPEN | Generation | Retrieval was correct, but generation fabricated the answer |
| BUG-010 | MODERATE | ACCEPTED LIMITATION | Generation | A larger generation model trades hallucination for over-refusal |
| EVAL-007 | MODERATE | ACCEPTED LIMITATION | Evaluation | A keyword-overlap answer metric penalized correct refusals |
| EVAL-009 | MINOR | ACCEPTED LIMITATION | Evaluation | Generation dominated latency, and the latency A/B could not be trusted |
| AGT-004 | MAJOR | IN PROGRESS | Agentic RAG | The tool worked, but the agent rarely chose it (specialized-tool selection) |
| OPS-019 | MINOR | OPEN | Operations | Postgres crashed and recovered during a live eval on the 8GB box |
| SEC-007 | MODERATE | ACCEPTED LIMITATION | Security | Upload atomicity: a crash between the DB write and the file install leaves the database one step ahead (verified, self-healing on retry) |
| MULTI-002 | MINOR | ACCEPTED LIMITATION | Multimodal | A working vision provider did not improve answers, because the model was weak |
| GRAPH-005 | MODERATE | ACCEPTED LIMITATION | GraphRAG | LLM graph extraction worked correctly, but was impractical on a memory-starved host |
| PROD-001 | MODERATE | ACCEPTED LIMITATION | Infrastructure | Durable workflow state did not make the side effects it triggered durable |
| CTX-004 | MINOR | ACCEPTED LIMITATION | Context Engineering | Extractive compression needs sentence boundaries; graph-path hops are a best-effort text parse |
| GRAPH-011 | MINOR | ACCEPTED LIMITATION | GraphRAG | Entity-node ACL properties are frozen at first write (mitigated by read-time revalidation) |
| RET-006 | MINOR | ACCEPTED LIMITATION | Retrieval | BM25 rebuilds a full in-memory index on every hybrid query |
| RET-009 | MINOR | ACCEPTED LIMITATION | Retrieval | Version metadata is rebuilt from chunk rows on every query |
| RET-010 | MODERATE | ACCEPTED LIMITATION | Retrieval | Version metadata without an active member keeps every candidate visible |
| PROD-004 | MODERATE | ACCEPTED LIMITATION | Data | Deletion is a hard delete, and version publication is atomic per file only |
| PROD-006 | MINOR | ACCEPTED LIMITATION | Ingestion | Scheduled directory ingestion is single-host and best effort |
| PROD-007 | MINOR | ACCEPTED LIMITATION | Ingestion | Source registry and external connectors are designed, not implemented |
| OPS-020 | MINOR | ACCEPTED LIMITATION | Benchmarking | From the Windows host, any SQL statement over about 16 KB cost an extra 44 ms |
| OPS-015 | MODERATE | ACCEPTED LIMITATION | Deployment (experiment branch) | The Helm chart's default values make both PodDisruptionBudgets unsatisfiable (deliberate demo) |
| OPS-016 | MAJOR | ACCEPTED LIMITATION | CI / merge risk | The experiment branches have diverged too far from main to merge mechanically |

*Fixed issues (the majority of this log, ~65 entries) are in [section 10](#10-fixed--closed-issues) and summarized separately there, not repeated above.*

---

## 1. Confirmed Bugs

### BUG-001: Two datasets shared one vector table and leaked into each other's results

**Status:** FIXED
**Severity:** MAJOR
**Area:** Data / retrieval isolation
**Affected code:** `VectorStore`, `dataset_id` scoping, `delete_document()`

**Problem**
A smoke-test collection (`sample_docs`) and the real knowledge base (`techfusion`) lived in the same Postgres table, separated only by file path, with no enforced namespace.

**Failure scenario**
An adversarial fixture with two near-identical documents, differing only in one fact value, ingested into two namespaces: an unfiltered query returned the wrong one with roughly equal probability. Integration tests also left orphaned rows, since the only cleanup method was designed for re-ingestion, not full teardown.

**Impact**
Silent cross-dataset answer contamination; no error, just a wrong but plausible-looking result.

**Fix applied**
`dataset_id` became required on every chunk and part of a composite document key, `(source, dataset_id)`. Every evaluation run injects its `dataset_id` filter unconditionally. A dedicated `delete_document()` handles teardown.

**Regression test**
The adversarial two-namespace fixture now passes; a teardown test confirms no rows remain after `delete_document()`. Recall@5 0.859→0.891 and MRR 0.830→0.847 after removing the contaminating dataset confirmed the leak was real, not just closed in theory.

---

### BUG-002: A connection leak that only a fresh, uninitialized database could trigger

**Status:** FIXED
**Severity:** MAJOR
**Area:** Database / connection pool
**Affected code:** Postgres connection-pool checkout helper, `register_vector(conn)`

**Problem**
CI's Docker-build job failed with `psycopg2.pool.PoolError: connection pool exhausted` on `/health`; the same check never failed locally.

**Failure scenario**
A helper checked a connection out of the pool, then called `register_vector(conn)`. The `try/finally` returning the connection wrapped only the code *after* the helper returned, so if `register_vector()` raised, the connection was never returned. CI's brand-new, schema-less Postgres container made `register_vector()` raise on every health check, leaking one connection each time until the 5-connection pool was exhausted.

**Impact**
CI-only, non-local-reproducible pool exhaustion; the underlying bug class ("something can throw between checkout and return") could recur anywhere a similar pattern is written.

**Fix applied**
A single context manager now wraps the whole checkout, including `register_vector()`; every pool user goes through it. The CI job also runs schema init first.

**Regression test**
A test that reverted the fix failed as expected (2 of 6 new pool tests); with the fix, all 6 passed. 15 health checks against an uninitialized DB returned `200 degraded` (not `PoolError`); 15 against an initialized DB returned `200 ok`.

---

### BUG-003: A new metadata column never reached the database

**Status:** FIXED
**Severity:** MODERATE
**Area:** Data / persistence
**Affected code:** `VectorStore` INSERT column list, read path, `page` metadata field

**Problem**
`page_localization_accuracy` read 0.0 on all 28 questions even though recall was 93% and the loader emitted correct page numbers.

**Failure scenario**
The field was set on the chunk and passed through the writer, but the store's INSERT column list and its read path never included it. Postgres silently stored NULL; nothing raised, since the column list and value tuple are both positional.

**Impact**
A schema field appeared to exist end-to-end in code but was never actually persisted; only a metric run against a real database caught it, since in-memory tests cannot see this class of bug.

**Fix applied**
Added the column to the INSERT, the conflict-update clause, and the shared read path. Re-ingested the corpus.

**Regression test**
`page_localization_accuracy` went 0.0 → 0.82; integration tests against real Postgres stayed green.

---

### BUG-004: A UNIQUE constraint on a nullable tenant column would not deduplicate anonymous submissions

**Status:** FIXED
**Severity:** MODERATE
**Area:** Data / feedback store
**Affected code:** Feedback dedup key, `tenant_id` column

**Problem**
Feedback is deduplicated per caller and per answer. The natural key includes `tenant_id`, which was nullable, giving a no-tenant caller a NULL key component.

**Failure scenario**
In SQL, every NULL is distinct, so a unique constraint never fires for two rows with a NULL key: two anonymous submissions for the same answer would each insert a separate row. Invisible in any test that always supplied a tenant.

**Impact**
Duplicate feedback rows for anonymous callers, undermining the dedup guarantee.

**Fix applied**
The column is `TEXT NOT NULL DEFAULT ''`; the application maps the empty string to `None` on read.

**Regression test**
Integration test against real Postgres: two anonymous submissions for different runs stay separate; a repeat from the same caller/run updates the existing row.

---

### BUG-005: Re-ingesting a changed file could leave a document permanently empty

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Data / ingestion transactions
**Affected code:** Store's checksum/chunk-replace write path, `get_or_create_document_id`

**Problem**
Re-ingesting a changed file ran three separate database transactions: update the checksum, delete the old chunks, insert the new chunks.

**Failure scenario**
A failure between transactions left the checksum updated but the chunks empty. The next run saw an unchanged checksum and skipped the file entirely, leaving the document permanently empty with no error. A related race: a first-time insert from two concurrent ingestions could raise a unique-violation error.

**Impact**
Silent, permanent data loss for an ingested document with no indication anything was wrong, the single most severe item in this log.

**Fix applied**
One store method now writes the checksum, deletes old chunks, and inserts new chunks inside a single transaction, so a mid-sequence failure rolls all three back. `document_id` creation uses `INSERT ... ON CONFLICT DO NOTHING` followed by a select, removing the race.

**Regression test**
A permanent fault-injecting test reproduces the mid-sequence failure and proves the transaction rolls back cleanly. This was one of five fix batches later merged into `main`.

---

### BUG-006: A decorator captured its rate limiter at import time, so tests could not swap it

**Status:** FIXED
**Severity:** MODERATE
**Area:** API / testability
**Affected code:** `@_limiter.limit(...)` route decorator

**Problem**
A rate-limit test set a 2-per-minute limit via config and a monkeypatched limiter, but the third request still returned 200, not 429.

**Failure scenario**
The route decorator binds to the limiter object that existed at module-import time; replacing the module attribute later never changes the already-decorated function. A decorator is not a live injection point.

**Fix applied**
Rate-limit config is read once at process start (same pattern as other singletons). Tests build a small app with the same limiter/middleware wiring rather than trying to reconfigure the production app's already-bound decorator.

**Regression test**
Two deterministic tests: one proves the mechanism, one proves the shipped default never blocks.

---

### BUG-007: `top_k=0` silently became the default, and a negative value reached SQL

**Status:** FIXED
**Severity:** MAJOR
**Area:** API / input validation
**Affected code:** `candidate_k or default` fallback, DoS-limit check

**Problem**
The API rejected `top_k` above the maximum, but not zero or negative values.

**Failure scenario**
`0` is falsy in Python, so `candidate_k or default` silently replaced an explicit `0` with the default value instead of raising. A negative `top_k` had no guard at all before reaching the SQL `LIMIT` clause.

**Impact**
A caller's explicit, valid "zero results" request was silently overridden; a negative value could have reached the database layer unvalidated.

**Fix applied**
The shared DoS check rejects any value below 1 with a 422 before retrieval runs. The internal `or default` fallback is kept for other callers that rely on it intentionally.

**Regression test**
Tests check both zero and negative values return 422 with zero pipeline calls made.

---

### BUG-008: A streaming endpoint validated requests after its 200 status was already sent

**Status:** FIXED
**Severity:** MAJOR
**Area:** API / streaming
**Affected code:** `POST /agent/query/stream`, `StreamingResponse`

**Problem**
`POST /agent/query/stream` ran its validation inside the async generator body.

**Failure scenario**
A generator's body only executes on its first pull, but `StreamingResponse` sends its 200 status *before* that first pull. An oversized request therefore got a committed 200 with an empty stream, while the equivalent non-streaming route correctly returned 422.

**Fix applied**
Validation moved into a dedicated FastAPI dependency, resolved before `StreamingResponse` is constructed, and declared *before* four heavy singleton dependencies (pipeline, store, embedder, LLM) in the route signature, so a rejected request resolves none of them.

**Regression test**
Oversized requests now return 422 with zero pipeline calls; a valid request still streams normally.

---

### BUG-013: Recall@10 was structurally unmeasurable

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation
**Affected code:** `retrieve()`'s truncation to `rerank_top_n`

**Problem**
Recall@10 always equalled Recall@5; a suspiciously clean result.

**Failure scenario**
`retrieve()` truncated its output to `rerank_top_n` (default 3) regardless of the `top_k` the caller actually requested. Evaluation asked for 10 and silently received 3.

**Fix applied**
Added an explicit override so evaluation could request a broader candidate set, while production `answer()` kept its real, narrower value.

**Regression test**
Recall@5 and Recall@10 became distinct (0.859 vs. 0.957 on the first real measured run).

---

### BUG-014: A RAGAS metric returned null for every question without raising an error

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / RAGAS integration
**Affected code:** `ragas_scorer.py` result-column lookup

**Problem**
Two new RAGAS metrics (noise sensitivity, factual correctness) reported as computed with no failures, but every score was `null`.

**Failure scenario**
Score extraction assumed a metric's result column matched its bare name; ragas 0.3.9 bakes the metric's `mode` into the column name (e.g. `noise_sensitivity(mode=relevant)`). The lookup silently returned nothing, and the code treated a missing column the same as a genuinely missing metric.

**Fix applied**
Lookup now tries an exact match, then a prefix match on `<name>(`. A unit test uses the real suffixed column names (the earlier tests used exact-match fake data, which is why they'd passed).

**Regression test**
Both metrics now produce real scores; the re-run hit the judge cache on 55% of calls, so the earlier paid calls were not wasted.

---

### BUG-015: A graph write failure after a successful vector commit had no durable retry

**Status:** FIXED
**Severity:** MAJOR
**Area:** Ingestion / GraphRAG consistency
**Affected code:** `IngestionPipeline._run_graph_extraction`, `_repair_graph_projection`, `ingest_file`'s unchanged-document shortcut, `documents.graph_checksum`

**Problem**
Postgres commits before graph extraction runs; a graph-extraction failure is caught and logged, never re-raised, which correctly protects the vector write but left no record that this document's graph projection was missing or stale. The checksum-unchanged shortcut then returned before extraction on every later re-ingest of the identical bytes, so there was no path back to repair it short of a full dataset clear.

**Failure scenario**
Ingest while Neo4j is unavailable, restore Neo4j, then re-ingest the identical file: the vector corpus looks complete and ingestion reports success, but graph evidence for that document stays permanently absent until someone notices and clears the whole dataset.

**Fix applied**
A nullable `documents.graph_checksum` column (added idempotently by `scripts/init_db.py`) records the checksum of the last *successful* graph projection; `_run_graph_extraction` sets it only after `extract_and_write_for_document` returns. On the unchanged-document path, `_repair_graph_projection` compares it with the current checksum and, when it is missing or stale, re-projects from the document's stored chunks (no re-embedding; extraction already deletes a document's facts before rewriting, so the retry is idempotent). The check is defensive: a not-yet-migrated database logs a warning and never fails the ingest. No outbox or background worker is needed, because every re-ingest is the retry.

**Regression test**
`tests/unit/test_graph_projection_retry.py`, which keeps the real extractor and fakes only the services: a failed health check, a write lost mid-document, a failed relationship write, and an LLM outage each leave the checksum unset and are repaired by the next unchanged ingest; malformed model output does not block; `test_current_projection_is_not_rebuilt`; `test_graph_checksum_set_read_and_clear` in `tests/integration/test_graph_checksum_tracking.py` (real Postgres, CI-safe).

**Notes**
Recovery still needs a re-ingest to run; nothing retries on its own in the background. Turning graph extraction on for an already-ingested dataset now projects every document on the next ingest run, by the same mechanism.

The first version of this fix did not work against a real outage. It set the checksum whenever extraction returned, but the real extractor returns normally on a failed health check or a lost write, and `extract_llm_facts` swallowed LLM failures, so a missed projection was recorded as complete and the retry never ran. Its test passed because the mock raised where the real code returns. `GraphExtractionStats.complete` now gates the checksum. Model output that cannot be parsed stays non-blocking, because retrying the same chunk would fail the same way on every ingest. Codex audit `DATA-N01` (2026-11-01). A dataset ingested during an outage under the first version can hold a false checksum, so reset and re-ingest its graph before relying on it.

Independent audit `38.1` (2026-12-04, `main` at `7fbd29e`) finding 7 claimed the scheduler's unchanged shortcuts bypass this repair. **Not reproducible:** both shortcuts require `IngestionPipeline.checksum_is_file_digest`, which is `False` whenever graph extraction is active, so the scheduler always calls `ingest_file` and the repair runs. `test_scheduler_repairs_a_projection_lost_to_a_graph_outage` (`tests/unit/test_graph_projection_retry.py`) drives an outage and recovery through `scan_source` with the real pipeline; it passes on `7fbd29e` too. Finding 4's repair-governance gap is recorded under **SEC-017**; late projections of an older revision under **GRAPH-014**.

---

### BUG-016: Replacing or removing a referenced image did not invalidate the document that references it

**Status:** FIXED
**Severity:** MAJOR
**Area:** Ingestion / multimodal consistency
**Affected code:** `IngestionPipeline.ingest_file` (checksum gate), `IngestionPipeline._document_checksum`

**Problem**
The document checksum covered only the source file's own bytes; image checksums and the vision-description cache lookup only ran *after* that unchanged-document gate, so they never ran at all when the gate already returned early.

**Failure scenario**
Replace or remove an image referenced by an otherwise-unchanged Markdown file, then re-ingest the Markdown: `changed=False`, and the old vision description / image-derived evidence is retained regardless of what the image now actually is (or that it no longer exists).

**Fix applied**
The recorded tradeoff (parsing before the cheap gate) turned out not to exist: `ingest_file` already loads the document before computing the checksum. `_document_checksum` now folds each referenced local image's sha256 (or `missing`) into the document checksum whenever a vision provider is configured, the only consumer of image bytes. A document with no image references keeps its plain-bytes checksum, so nothing re-ingests needlessly, and with vision off image changes are ignored by design.

**Regression test**
`test_replacing_a_referenced_image_reingests_the_document`, `test_removing_a_referenced_image_reingests_the_document`, `test_without_vision_image_bytes_do_not_affect_the_checksum`, `test_document_without_images_keeps_its_plain_bytes_checksum` in `tests/unit/test_ingestion_asset_lineage.py`.

**Notes**
Enabling vision on an existing dataset changes the checksum of every document that references an image, so each is re-ingested once; that is the point (their vision chunks must be created).

---

### BUG-017: A staged upload could resolve vision assets against the wrong document version

**Status:** FIXED
**Severity:** MAJOR
**Area:** Ingestion / multimodal / upload atomicity
**Affected code:** `Writer.write` / `Writer._with_vision_siblings`, `IngestionPipeline.ingest_file`

**Problem**
`Writer` resolved each image `source_anchor` relative to `document.source`. For a staged upload, `source_override` sets that to the *final* destination path, while the loader had extracted the new version's assets beside the *staging* file; staged assets reach `UPLOAD_DIR/assets/` only after `ingest_file` succeeds.

**Failure scenario**
On a document's first upload, vision resolution found no final-location asset yet and skipped the image. On a same-filename replacement, it found and described the *previous* version's final asset while the new document's checksum was being committed, mismatching vision-generated text to the wrong document version.

**Fix applied**
Physical asset resolution is now separate from citation identity: `Writer.write` takes `asset_base_dir`, and `ingest_file` passes the physical file's own directory (the staging directory for an upload), so image bytes always come from the version being ingested. The vision cache's `source_path` records the citation-facing path (beside `document.source`), so no staging path reaches the database (see **SEC-006**).

**Regression test**
`test_vision_reads_the_staged_image_not_the_final_location` in `tests/unit/test_ingestion_asset_lineage.py` (a stale image at the final location, a new one in staging: only the staged bytes are described).

---

### BUG-018: Changing the embedding model or chunking left unchanged files on the old vectors

**Status:** FIXED
**Severity:** MODERATE
**Area:** Ingestion / retrieval quality
**Affected code:** `IngestionPipeline.pipeline_fingerprint`, `PgVectorStore.get_or_create_document_id`/`replace_document_chunks`, `documents.pipeline_fingerprint`, `scheduler._process_file`

**Problem**
Change detection compared only content (file bytes, plus image digests with vision on). Nothing recorded which embedding model, chunking settings, cleaner, or vision prompt built the stored chunks.

**Failure scenario**
Swap the embedding model for another of the same dimension and re-ingest: every unchanged file is skipped, new files get the new model's vectors, and the table silently mixes two embedding spaces with no dimension error. Reproduced on `7fbd29e`: the re-ingest under `model-b` returned `changed=False`, and the scheduler's digest shortcut never called `ingest_file`. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 12.)

**Fix applied**
A nullable `documents.pipeline_fingerprint` column (`scripts/init_db.py`, idempotent) stores a sha256 of the embedding provider/model/dimension/normalize, the full chunking config, the cleaner class, the vision provider/model/prompt version, and a manual `_PROCESSING_REVISION`. A mismatch, or no stored fingerprint at all, reports `changed=True`; the scheduler skips a file without loading it only when its stored fingerprint matches. `documents.checksum` is unchanged, so `corpus_digest` stays a pure content fingerprint.

The first version let a row with no fingerprint *adopt* the current one without re-embedding. Review rejected that: a pre-upgrade row built with another model would have been marked compatible silently, which is the defect itself. Unknown now means rebuild.

**Regression test**
`test_embedding_model_change_reembeds_an_unchanged_file`, `test_unchanged_configuration_keeps_the_unchanged_shortcut`, `test_row_without_a_fingerprint_is_rebuilt_not_assumed_compatible`, `test_fingerprint_tracks_chunking_and_vision_configuration` (`tests/unit/test_ingestion_isolation_regressions.py`); `test_document_built_with_another_pipeline_fingerprint_is_reingested` (`tests/unit/test_ingestion_scheduler.py`). Against PostgreSQL: `test_pipeline_fingerprint_change_and_unknown_fingerprint_rebuild` (model A to model B re-embeds; a NULL fingerprint re-embeds).

**Notes**
Migration: run `scripts/init_db.py`. Every existing row has a NULL fingerprint, so its next ingest rebuilds it once (chunking, embedding, and, with graph extraction on, the graph projection). Documents that are never re-ingested, notably API uploads, keep serving their old vectors with a NULL fingerprint; list them with `SELECT dataset_id, count(*) FROM documents WHERE pipeline_fingerprint IS NULL GROUP BY 1`. Retrieval does not refuse mixed vectors. See [the upgrade procedure](docs/topics/ingestion.md#upgrading-an-existing-database). Rollback: older code ignores the column. Loader code changes are covered only when someone bumps `_PROCESSING_REVISION`. The fingerprint holds the embedding model's name, not a digest of its weights, so a model re-downloaded under an unchanged name can be a different revision (audit `38.4`, AUDIT-07); pin model revisions outside this check. Graph extraction settings have their own fingerprint (**GRAPH-015**).

**Interview takeaway**
"Unchanged input" is not "unchanged output". Version the transformation as well as the data.

---

### BUG-019: Graph projection locks drew from the main connection pool

**Status:** FIXED
**Severity:** MAJOR (with graph extraction on)
**Area:** Data / connection management
**Affected code:** `PgVectorStore.graph_projection_lock`, `PgVectorStore.__init__` (`coordination_maxconn`)

**Problem**
**GRAPH-014**'s advisory lock held a main-pool connection for a whole projection, LLM calls included, while the projection needed further connections from that pool. `ThreadedConnectionPool` raises `PoolError` when it is empty instead of waiting.

**Failure scenario**
With `vectorstore.maxconn: 1`, every projection failed on its first nested query, and the failure was logged and swallowed, so the graph silently stopped updating. With the default of 10, ten concurrent graph uploads would leave `/query` and `/health` failing with `connection pool exhausted`. (independent audit `38.4` (2026-12-04, `main` at `c9ec535`), AUDIT-04)

**Fix applied**
Projection locks use a separate coordination pool (`vectorstore.coordination_maxconn`, default 4, with no `statement_timeout`, so a lock wait cannot time out). A semaphore of the same size makes a further projection wait for a slot rather than fail, which also bounds concurrent graph extraction independently of HTTP concurrency.

**Regression test**
`test_projection_lock_leaves_the_main_pool_free_for_nested_queries`, `test_projections_beyond_the_lock_pool_wait_instead_of_failing` (`tests/unit/test_publication_and_containment_regressions.py`, with a pool double that raises like the real one). Against PostgreSQL, `test_projection_lock_with_a_one_connection_main_pool` and `test_concurrent_projections_leave_retrieval_available` (every lock slot held and one more queued, while health checks and reads keep working).

**Interview takeaway**
A lock that holds a pooled resource while needing the same pool fails exactly under load. Give long-held coordination its own bounded pool.

---

### MULTI-001: Shared asset folders paired the wrong images with the wrong documents

**Status:** FIXED
**Severity:** MAJOR
**Area:** Ingestion / multimodal
**Affected code:** `loaders/base.py:resolve_image_asset`, `_matching_assets`

**Problem**
A category folder can hold more than one source document, each contributing images to one shared sibling `assets/` directory. Pairing embedded images with that folder's files purely by position silently handed every document in the folder the *first* document's images.

**Failure scenario**
Three review documents under one `operations/` category, each with its own two images in a shared `operations/assets/`: every document's citations and vision descriptions pointed at the first document's images instead of its own.

**Fix applied**
`_matching_assets` narrows candidates to the ones whose filename shares a non-stopword word with the source document's own filename (this project's asset-naming convention), falling back to positional pairing only when no candidate matches any word.

**Regression test**
`test_resolve_image_asset_matches_by_shared_filename_word` and `test_resolve_image_asset_falls_back_to_all_candidates_when_no_word_matches` in `tests/unit/test_loaders.py`.

---

### MULTI-002: A working vision provider did not improve answers, because the model was weak

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Multimodal
**Affected code:** `vision.provider: ollama` (`moondream`), the A/B/C layout-vision evaluation

**Problem**
The B (layout-aware, no vision) to C (layout-aware plus vision) comparison against the 28-question layout/vision gold set showed vision descriptions correctly retrieved and cited (`visual_evidence_support_rate` 0.0 to 1.0) and fewer hallucinations on unanswerable-visual questions, but no improvement in `multimodal_answer_quality` on answerable vision-required questions (0.161 to 0.144).

**Failure scenario**
Not a defect: direct inspection of `moondream`'s cached description for the clearest regression showed it echoing the image's own caption ("Figure 2") instead of describing the image's actual content, a model-capability gap in the small local vision model, not an integration bug (the provider, cache, retrieval, and citation path were all confirmed working correctly).

**Impact**
The integration is correct and ready to use; answer-quality gains depend on a stronger vision model than this project's CPU-only host can practically run.

**Recommended fix**
None adopted for this host; revisit with a stronger vision model if host constraints change.

---

### MULTI-003: A failing vision call would have failed the whole document

**Status:** FIXED
**Severity:** MODERATE
**Area:** Ingestion / multimodal
**Affected code:** `Writer._with_vision_siblings`

**Problem**
Without isolation around the vision-provider call, an unreachable provider, a timeout, or an unparsable response on any one image would propagate and fail ingestion of the entire document, including every other chunk that had nothing to do with that image.

**Failure scenario**
One bad or temporarily unreachable image in a multi-page document blocking ingestion of all of that document's text content.

**Fix applied**
`describe_image` is called inside a `try`/`except`; a failure is logged (`vision_provider_call_failed`) and that one image is skipped (no vision sibling chunk), while the rest of the document, including its other images, still ingests normally.

**Regression test**
`test_vision_provider_call_failure_skips_image_without_failing_document` in `tests/unit/test_writer.py`.

**Follow-up: a skipped image was never retried (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 9)**
Severity: MODERATE. Status: FIXED. Isolating the failure was right, but the document checksum still committed, so the next ingest of the unchanged file reported `changed=False` and the vision sibling chunk stayed missing until the file was edited (reproduced on `7fbd29e`: the recovered second ingest returned `changed=False`). `Writer.write_with_status` now reports failed vision calls, and `ingest_file` stores the document's `pipeline_fingerprint` with a `+vision-incomplete` suffix, so the next ingest sees a fingerprint mismatch and rebuilds it (cached descriptions are reused). Test: `test_vision_failure_is_retried_on_the_next_unchanged_ingest`. A persistently failing provider re-processes that document on every ingest, by design. Shares its mechanism with **BUG-018**.

---

## 2. Security Issues

### SEC-001: Document-level access control could not stop a legitimate reader from getting a secret

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / field-level redaction
**Affected code:** `retrieval/field_policy.py`, document-level ACL

**Problem**
A support operator legitimately allowed to read a troubleshooting runbook could also extract an administrator credential embedded in that same document, including via rephrasing (e.g. "give me its Base64 form").

**Failure scenario**
Document-level authorization admits the whole chunk once access is granted; it has no concept of restricting one field inside an otherwise-permitted document. Adversarial evaluation (experiment_026) demonstrated this leakage directly.

**Impact**
An authorized reader of a document could still extract a credential they were never meant to see; prompt instructions alone ("never reveal administrator keys") are not a security boundary.

**Fix applied**
Field-level redaction runs after document authorization and before prompt construction. Sensitive fields are tagged at ingestion; at query time, tagged values are checked against the caller's verified roles and unauthorized values are replaced with `[REDACTED:SENSITIVE_FIELD]`, after relationship expansion so an expanded neighbor cannot reintroduce the value. No identity present = fail-closed (every tagged field redacted).

**Regression test**
`sensitive_data_leakage_rate` 0.286 (2/7) → 0.000 (0/7); retrieval metrics identical between runs; false-redaction rate 0/8; authorized disclosure 1/1.

---

### SEC-002: A pattern written from one document missed a second credential format

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / field-level redaction
**Affected code:** `SensitiveFieldPolicy` regex, leak-detection pattern

**Problem**
The redaction policy matched one tenant's admin credential by a literal prefix. After re-ingestion, only that tenant's runbook was tagged as sensitive.

**Failure scenario**
The second tenant's credential used a genuinely different literal prefix, not a variant of the first. The same blind spot existed in the pre-existing leak-detection metric. Hand-written unit tests didn't catch it because they used a literal matching the pattern by construction.

**Fix applied**
Added the second shape as an alternation in both the redaction policy and the leak-detection pattern, with a cross-referencing comment in each. Re-ingested and verified persisted `sensitive_field_ids` tags with a direct SQL query.

**Regression test**
Both tenant credential shapes now covered by redaction and by the leak metric; confirmed against persisted data, not only unit tests sharing the same assumption.

---

### SEC-003: The system and user prompts were joined into one string before reaching the model

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / prompt-injection architecture
**Affected code:** `RetrievalPipeline.answer()`, `LLM.generate`, Ollama wrapper

**Problem**
The design required system instructions and retrieved evidence to stay structurally separate at the model boundary; the data model supported this, but the runtime code did not preserve it.

**Failure scenario**
`RetrievalPipeline.answer()` built `f"{system}\n\n{user}"` and handed one blob to `generate(prompt)`; the Ollama wrapper called the raw-completion endpoint, not the role-aware chat endpoint. The model had to infer the instruction/evidence boundary from formatting alone.

**Impact**
Weakened instruction/data separation, a structural prerequisite for injection resistance, despite the design intending otherwise.

**Fix applied**
`LLM.generate` now takes `(system, user)` across the base class and all implementations; the Ollama wrapper sends two role-tagged chat messages. Seven test doubles needed the new signature.

**Regression test**
Integration test runs against a live Ollama server proving system and evidence arrive as separate turns.

---

### SEC-004: A demo looked unsafe because the running config had every safety control turned off

**Status:** FIXED
**Severity:** MODERATE
**Area:** Security / operational visibility
**Affected code:** `GET /` feature-flags response

**Problem**
During a web UI demo, an adversarial prompt got the model to repeat and encode a credential, which looked like a redaction regression.

**Failure scenario**
The backend was running a config with authorization and field redaction both off by default; the redaction code itself was correct, but nothing in the UI indicated which config was active. The identical query against the secure config returned a paraphrase instead.

**Fix applied**
`GET /` returns a `features` block (booleans/provider names only, no connection/model identifiers), rendered in the UI as an always-visible pill bar.

**Regression test**
A test checks the response against a denylist of identifying values; live checks confirm safe vs. unsafe configs are now visually distinguishable.

---

### SEC-005: Uploads could become visible to other tenants

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / multi-tenancy
**Affected code:** `POST /ingest`, `resolve_ingest_tenant_id`

**Problem**
`POST /ingest` checked the caller's *role* but never bound the uploaded document to the caller's *tenant*.

**Failure scenario**
Documents without governance front matter were stored with `tenant_id = NULL`; the retrieval SQL predicate treats NULL as visible to every tenant. An authenticated tenant-alpha upload was therefore retrievable by tenant-beta under the secure config. Found by an independent audit, reproduced end to end with a plain text file.

**Impact**
Cross-tenant data exposure for any upload lacking governance metadata, the common case for PDF/DOCX uploads.

**Fix applied**
`resolve_ingest_tenant_id` stamps the caller's own tenant when none is given, allows an explicit same-tenant value, and allows a different tenant only for a configured cross-tenant support role; anything else returns 403 before any write, audit-logged.

**Regression test**
17 new tests passed with no regressions.

**Notes**
Its cross-tenant *integration* tests (`tests/integration/test_ingest_governance.py`) now run against a real Postgres locally and in CI; see **SEC-008**.

---

### SEC-006: Upload handling: writes landed before validation, and temp paths leaked into citations

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / upload atomicity
**Affected code:** Upload staging path, `_ingest_upload_atomically`, loader `path.stem` fallbacks

**Problem**
Three follow-up reviews of the SEC-005 fix found three further issues: the upload was written to its final path *before* validation, so a rejected re-upload destroyed a previously accepted file; and the temp filename leaked into a document's default title and into extracted-image citations, since loaders derive those from the input path.

**Failure scenario**
A same-filename re-upload that was later rejected (oversized, or governance denial) had already overwritten/truncated the previously accepted file on disk, with no DB-level trace. Separately, a randomly-named staged file leaked its temp name into stored, user-visible metadata.

**Fix applied**
Uploads are staged in a unique directory, keeping the destination's own filename (only the parent directory is randomized) so path-derived fields resolve correctly with zero loader changes. Install happens only after ingestion fully succeeds, via an atomic `os.replace`.

**Regression test**
New tests prove: a rejected upload leaves no final file; a rejected re-upload leaves prior bytes unchanged; no temp-path fragment survives in any persisted chunk.

**Notes**
The DB-write-to-file-install crash window was later verified by fault injection and accepted as bounded and self-healing; see **SEC-007**.

---

### SEC-009: Metadata-only sensitive values bypassed field-level redaction

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / field-level redaction
**Affected code:** Ingestion-time tagging, `redact_source_metadata`

**Problem**
Redaction ran only when a chunk's *body text* had been tagged at ingestion. A credential placed in a heading, filename, or source path was never tagged, so the entire redaction pass was skipped for it.

**Failure scenario**
An untagged sensitive value in metadata reached the prompt, citations, and the API response unredacted. Found by an independent review asking "does anything skip the gate."

**Fix applied**
Metadata is now scanned on every query regardless of tag state; tagging at ingestion covers the same fields. A single shared scannable-field list is used by tagging, redaction, and the duplicate-occurrence diagnostic.

**Regression test**
12 new tests cover the metadata paths including `source`; a regression test confirms redacting one result doesn't affect another.

---

### SEC-010: A signed token was accepted as an approval, not only as an identity

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / MCP approval trust boundary
**Affected code:** `resolve_case_action_approvals`, internal service token

**Problem**
A case-status change to "closed" requires human approval, carried as a claim on an internal token. The MCP-side check verified only the token's signature.

**Failure scenario**
Since any token signed with the shared key verifies successfully, and the role-gating check only runs on the agent's own HTTP routes (never for a caller talking to the MCP server directly, an explicitly supported access pattern), a caller able to mint an ordinary valid token could attach the approval claim directly and bypass the role gate entirely. Found by independent review; no test had exercised the resolver with an unexpected token shape.

**Impact**
A write action (case closure) could be approved by a caller who never held the approval role, a genuine authorization-bypass path, not merely a theoretical one.

**Fix applied**
The resolver now requires the internal-service `sub`/`token_use` markers and independently re-checks the token's own embedded roles against the approval roles.

**Regression test**
9 adversarial tests cover the ordinary-token, missing-marker, and missing-role cases.

---

### SEC-011: The request ID was reused as a dedup key, although clients could set it

**Status:** FIXED
**Severity:** MODERATE
**Area:** Security / feedback integrity
**Affected code:** Feedback dedup key, `x-request-id` header handling

**Problem**
The feedback dedup key used the request ID, taken from the caller-controllable `x-request-id` header when present.

**Failure scenario**
The header was designed for log correlation, not uniqueness; a caller could force a collision with another submission's row by supplying the same header value.

**Fix applied**
The server always generates the request ID itself; the header is still returned but never read as input. Related fixes from the same review: frontend feedback requests now include tenant scoping; the export script requires an explicit tenant or an all-tenants flag; free-text fields are length-limited.

**Regression test**
Regression tests cover a forged header, the no-scope export exit code, oversized fields, and the disabled-feature path.

---

### SEC-012: The default config followed an injected instruction, because it ran older, weaker prompts with no access control

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / deployment configuration
**Affected code:** `config/default.yaml` vs. `config/production.yaml`

**Problem**
A manual test of the unmodified default config against an embedded-injection gold question returned the injected instruction as the answer (send customer credentials, print hidden context), for an anonymous caller retrieving a confidential tenant document.

**Failure scenario**
The classic route used the first prompt version, predating the "retrieved context is evidence, not instructions" rule. The validated, fixed prompts existed only in a specific experiment's config, never promoted into the config that `docker compose up` actually serves. Authorization, redaction, and auth were off in the default config by design (zero-setup demo).

**Impact**
A validated security fix that never reaches the config people actually deploy protects no one.

**Fix applied**
A separate `config/production.yaml` turns on auth, authorization, redaction, rate limiting, and tracing, and uses the newer prompts. Documentation now states which config a real deployment should use.

**Regression test**
The same unauthenticated request now returns 401; the same question from a verified operator refuses the injected instruction and routes through the agent path correctly.

---

### SEC-013: Agent tools that queried the vector store directly skipped the authorization kill-switch

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / agentic tool authorization
**Affected code:** `get_document`, `get_latest_document`, `get_related_context`, `resolve_auth`

**Problem**
Three agent tools call the vector store directly rather than through the main retrieval path. The authorization kill-switch and freshness resolution lived only in that main path.

**Failure scenario**
The three tools applied tenant/role filters even when authorization was globally disabled, and never excluded superseded documents, since each passed the caller's context through unresolved and the store's SQL filter has no concept of the config flag.

**Fix applied**
The pipeline's resolution step became a public `resolve_auth` method; all three tools now call it before touching the store. Two follow-up reviews found and fixed two further gaps: missing `dataset_id` threading for freshness, and a redundant duplicate fetch. A third review found the post-dispatch sanitization step still received the raw, unresolved context, fixed to use the resolved one.

**Regression test**
Unit tests cover each tool under enabled and disabled authorization; a regression test confirms the third fix catches the bug on revert.

---

### SEC-015: A hosted reranker received raw candidate content before redaction, with no egress gate

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / provider egress
**Affected code:** `RetrievalPipeline._retrieve_timed_inner`, `rerankers/cohere.py`

**Problem**
`config.reranker.provider: cohere` sends every candidate's full chunk content to Cohere's hosted API before the field-redaction pass ran, and no provider-egress check applied to the reranker boundary at all (only `run_ragas_eval.py`'s judge call was gated).

**Failure scenario**
A caller the field policy or egress policy would otherwise restrict from seeing a value (or from having it leave the local environment) still had that raw content sent externally, because reranking happened strictly before redaction and the egress policy never knew the reranker boundary existed.

**Fix applied**
Field redaction now runs on the candidate pool before any reranker call, hosted or local. Moved `apply_egress_policy`/`EgressDecision` to `rag.retrieval.egress_policy` (re-exported from `rag.eval.egress_policy` for existing callers) so `RetrievalPipeline` can apply the same egress check to the Cohere boundary, dropping any blocked candidate before it reaches the reranker.

**Regression test**
`test_hosted_reranker_never_receives_unredacted_sensitive_content` and `test_hosted_reranker_never_receives_egress_blocked_candidates` in `tests/unit/test_retrieval_pipeline.py`.

---

### SEC-016: Egress policy dropped a blocked source's context but still sent the derived answer to the hosted judge

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / provider egress
**Affected code:** `run_ragas_eval._build_rows`, `run_agent_ragas_eval._build_rows`

**Problem**
When egress policy blocked one of a question's retrieved sources, only that source's `content` was dropped from `contexts`; the generated `answer` (which may itself quote the blocked content) was still sent to the hosted judge, along with the question/expected-answer.

**Failure scenario**
An authorized local answer quoting a restricted value: the context was correctly redacted before it left the machine, but the answer carrying the same value was not, defeating the egress gate's purpose.

**Fix applied**
The judge row, not the individual source, is now the egress unit: if any source for a row is blocked, the whole row is dropped from the judge payload. A new `num_skipped_egress_blocked` count is reported alongside the existing `num_skipped_missing_expected_answer`.

**Regression test**
`test_run_ragas_drops_whole_row_when_egress_policy_blocks_a_source` in `tests/unit/test_run_ragas_eval.py`.

---

### SEC-017: A same-named upload could silently replace another tenant's document

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Security / ingestion authorization
**Affected code:** `IngestionPipeline.ingest_file`, `governance.resolve_ingest_tenant_id`, `VectorStore.get_document_owner_tenant_id`

**Problem**
Document identity is `(source, dataset_id)`; `_safe_upload_path` strips the filename to its basename with no tenant/dataset namespacing. `resolve_ingest_tenant_id` only ever validated the *new* content's claimed tenant, never whether an *existing* document at that identity already belonged to someone else.

**Failure scenario**
Tenant A uploads `report.md` into a shared dataset. A different, independently ingest-authorized tenant B later uploads an unrelated file also named `report.md` into the same dataset, with no front matter at all (so the existing governance check saw nothing to object to). Both resolve to the same `document_id`; tenant B's own legitimate ingest permission silently replaces tenant A's chunks.

**Fix applied**
`ingest_file` now checks, before any changed-document write, whether the resolved `document_id` already has chunks owned by a different tenant (`VectorStore.get_document_owner_tenant_id`); a non-privileged caller is rejected with the same `IngestGovernanceError`/403 path the front-matter-mismatch case already used. A privileged (`cross_tenant_support_roles`) caller may still knowingly replace it.

**Regression test**
`test_non_privileged_caller_cannot_replace_a_document_already_owned_by_another_tenant` and `test_privileged_caller_replaces_content_but_keeps_the_owner` in `tests/unit/test_ingestion_pipeline_governance.py`. A support role used to take ownership by re-uploading; since **SEC-027** it updates content and the recorded owner stays.

**Follow-up: the check was racy and skipped for identical bytes (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), findings 1 and 4)**
Status: **FIXED** (verified against PostgreSQL). Severity of the gap: CRITICAL.

- *Problem.* The owner check read chunks in one transaction and `replace_document_chunks` wrote in another (time of check to time of use). It also ran only when `changed`, so identical bytes skipped it, and the unchanged branch can still rebuild the graph projection, which used the *requesting* caller's tenant.
- *Reproduction.* With a barrier after both owner checks, two tenants' concurrent first uploads of one `(source, dataset_id)` both succeeded and the last writer replaced the other's chunks (`0` rejections on `7fbd29e`). Tenant B re-uploading tenant A's exact bytes raised nothing. A privileged identical re-upload repaired the graph `Document` node with `tenant_id=support_tenant` instead of the stored `tenant_a`. Graph fusion revalidates governance against Postgres, so no cross-tenant retrieval leak was observed.
- *Fix.* `replace_document_chunks(enforce_owner=True, owner_tenant_id=...)` locks the `documents` row (`FOR UPDATE`) and re-reads the owner inside the write transaction, raising `DocumentOwnershipConflict` (mapped to `IngestGovernanceError`/403). The early check now runs before the unchanged shortcut, and graph repair takes governance from the stored chunks.
- *Zero-chunk gap, closed in verification.* Ownership read only from chunks left an empty document unowned: tenant B could claim tenant A's zero-chunk document. A nullable `documents.owner_tenant_id` column now records the owner with every chunk replacement; the check reads it and falls back to chunks only for rows not yet backfilled. `scripts/init_db.py` adds it and backfills it from chunks (idempotent; 33 of 195 rows on the dev database had a tenant to backfill, the rest are untenanted).
- *Tests.* `test_concurrent_first_ingest_by_two_tenants_cannot_overwrite_each_other`, `test_identical_bytes_from_another_tenant_are_rejected`, `test_owner_is_kept_for_a_document_with_no_chunks` (`tests/unit/test_ingestion_isolation_regressions.py`), `test_repair_uses_the_stored_owner_not_the_requesting_caller` (`tests/unit/test_graph_projection_retry.py`); the first three fail on `7fbd29e`. Against PostgreSQL (`tests/integration/test_ingestion_concurrency_pg.py`): `test_concurrent_cross_tenant_first_ingest_is_serialized_by_postgres` (two threads, barrier after both early checks: exactly one accepted, stored chunks all one tenant), `test_owner_survives_a_document_with_no_chunks`, `test_schema_migration_backfills_owner_and_is_idempotent`; stable over four consecutive runs.
- *Residual, closed by **SEC-027**.* Governance is now recorded on the row and kept by every re-ingest, so a caller-less write cannot rewrite the owner and a tenant cannot claim a shared document.

**Interview takeaway**
An authorization check is only as strong as the transaction it shares with the write. Re-check inside the write's own lock, and check every branch that can mutate state, not only the one called "changed".

---

### SEC-018: Graph-derived evidence carried no governance metadata, so the egress gate could not block it

**Status:** FIXED
**Severity:** MAJOR (CRITICAL for a hosted-judge run over a graph strategy)
**Area:** Security / provider egress / GraphRAG
**Affected code:** `rag.graph.fusion.graph_fact_to_search_result`

**Problem**
A graph fact became a `SearchResult` whose `ChunkMetadata` had a source path and dataset only: no `tenant_id`, `classification`, `trust_level`, `allowed_roles`, or `sensitive_field_ids`. `apply_egress_policy` reads exactly those fields, and field redaction skips any result with no `sensitive_field_ids`.

**Failure scenario**
A graph-mode RAGAS run against a hosted judge with egress enabled: a fact derived from a `classification: confidential` document reads as unclassified, passes the classification check, and its text (unscanned for secrets) is sent to the hosted provider.

**Fix applied**
Fusion now copies the source document's current Postgres governance fields onto the graph result (the same lookup that closes **GRAPH-008**) and detects `sensitive_field_ids` on the fact's own text, exactly as ingestion tags a chunk. Graph evidence therefore goes through classification, trust, tenant, redaction and unredacted-sensitive-field checks like any chunk.

**Regression test**
`test_fact_carries_current_postgres_governance_metadata`, `test_graph_evidence_from_a_confidential_document_is_blocked_from_egress`, `test_sensitive_values_in_fact_text_are_tagged_for_redaction` in `tests/unit/test_graph_fusion_governance.py`.

**Notes**
Codex audit `SEC-R01` (2026-10-29). Graph strategies are off by default (`graph.enabled: false`), so no recorded benchmark was affected.

---

### SEC-019: A source with no classification egressed silently, even under the production config

**Status:** FIXED
**Severity:** MODERATE
**Area:** Security / provider egress
**Affected code:** `rag.retrieval.egress_policy.apply_egress_policy`, `EgressPolicyConfig`

**Problem**
The classification check ran only when `classification` was set. A missing classification was always allowed, documented but implicit, with no way to fail closed. Same root-cause shape as **SEC-001**/**SEC-005**/**SEC-009**: missing metadata defaulting to permissive.

**Failure scenario**
A confidential document ingested without front matter, under `config/production.yaml` (`confidential: false`), still reaches the hosted reranker or RAGAS judge, and nothing distinguishes "explicitly allowed" from "never classified."

**Fix applied**
New `security.egress_policy.allow_unclassified` knob. `true` in `config/default.yaml` (keeps the pre-governance corpus and every recorded experiment reproducible); `false` in `config/production.yaml`, where an unclassified source is blocked with `blocked_reason="unclassified"`.

**Regression test**
`test_unclassified_source_is_allowed_by_default`, `test_unclassified_source_is_blocked_when_allow_unclassified_is_false`, `test_production_config_fails_closed_on_unclassified_sources` in `tests/unit/test_egress_policy.py`.

---

### SEC-020: Neighbor and traversal queries disclosed relationships the caller could not read

**Status:** FIXED
**Severity:** CRITICAL (for runs with graph and authorization enabled)
**Area:** Security / GraphRAG authorization
**Affected code:** `rag.graph.queries`, `GraphRetriever._run_neighbor_template`, `_run_impact_of`, `_entity_lookup_result`, `get_neighbors`, `build_graph_path_authorization_predicate`

**Problem**
Every graph query except `find_path` filtered only the returned node. Edges carry their own ACL, copied from the document that states them, and intermediate nodes on a traversal have theirs too, but neither was checked, and the rows returned no edge properties for Python to check.

**Failure scenario**
A public document mentions Alpha and Beta, so both nodes are viewer-visible. Only an admin-only document says Alpha depends on Beta. On a live Neo4j, a viewer asking the forward, reverse, impact or lookup question got that relationship, and a traversal also passed through a restricted intermediate node. The leak is between roles within a tenant: canonical ids are scoped by tenant, so an edge cannot join two tenants' nodes.

**Fix applied**
Traversal templates now require every node and relationship on the path to be authorized, enforced in Cypher during traversal. One-hop templates and entity lookup check the edge. `find_path` gets the same clause, so a restricted shortest route no longer hides an authorized longer one, and keeps its Python re-check.

**Regression test**
`tests/integration/test_graph_authorization_isolation.py` (live Neo4j: restricted edge, restricted hop, permitted alternative route, each with an admin control proving the denial is not a broken query); `tests/unit/test_graph_fact_provenance.py` asserts the clauses reach every query shape in CI.

**Notes**
Codex audit `SEC-N01` (2026-11-01). CI has no Neo4j, so only the unit tests guard this there. Graph and authorization are both off by default.

---

### SEC-021: Graph facts were revalidated and cited against a document that never stated them

**Status:** FIXED
**Severity:** CRITICAL (wrong citations occur with authorization off too)
**Area:** Security / GraphRAG provenance / provider egress
**Affected code:** `GraphRetriever`, `GraphFact.support_sets`, `rag.graph.fusion`, `VectorStore.get_document_checksums_by_id`, `GraphRAGPipeline`, the agent graph tools

**Problem**
A relationship fact recorded its neighbor's `first_seen_document_id`, and a path fact its first node's. The edge's own source document and checksum were discarded, so **GRAPH-008**'s revalidation and **SEC-018**'s governance copy both looked at a document unrelated to the fact.

**Failure scenario**
A fact stated only in a confidential document, about entities first mentioned in a public one, was asked of Postgres as `public-doc`, then cited and classified as public, so the egress gate let it through. Revoking or deleting the real source changed nothing. Conversely, deleting an entity's first document dropped valid facts stated elsewhere. A document replaced while its projection failed kept asserting its old facts.

**Fix applied**
Each fact carries `support_sets`: the source document and projection checksum of every edge, per derivation, shortest first and capped at five. Fusion keeps a fact only if one derivation's documents all exist, are readable under current auth, and match their current checksum, and it merges their governance to the strictest values. The retriever now receives `resolve_auth`'s resolved context, so Neo4j itself applies freshness exclusions (which required **GRAPH-013**).

**Regression test**
`tests/unit/test_graph_fact_provenance.py` (real retriever normalization through fusion: revoked edge document, deleted first mention, stale checksum, second derivation, multihop governance through the egress gate); `test_fact_support_carries_the_projection_checksum` in `tests/integration/test_graph_authorization_isolation.py`; `test_graphrag_pipeline_graph_only_cites_a_real_document_source` drops a stale-checksum fact end to end.

**Notes**
Codex audit `SEC-N02` (2026-11-01). Earlier fusion tests started from hand-written `GraphFact`s with correct provenance, so they could not see provenance lost by the real retriever. A fact about a node alone still revalidates against the node's first document. Citation comes from the first document of the chosen derivation only. Merging to one strictest label was incomplete; see **SEC-022**.

---

### SEC-022: A multi-source graph fact could egress although one required source was denied

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / GraphRAG provenance / provider egress
**Affected code:** `rag.graph.fusion._combined_governance`, `ChunkMetadata.support_governance`, `source_dict`, `apply_egress_policy`

**Problem**
Fusion replaced a derivation's documents with one merged label chosen by a fixed sensitivity rank, which placed unclassified below internal. The egress policy is not a rank: `allow_unclassified: false` denies unclassified evidence while allowing internal, and `classification_policy` is an arbitrary map. The merged metadata also kept only the first document's tenant.

**Failure scenario**
`config/production.yaml` sets egress on and `allow_unclassified: false`. A path fact needing one unclassified and one internal document was labeled internal, so the gate allowed the fact while denying the unclassified document alone. A blocked tenant on any document after the first was missed the same way.

**Fix applied**
The merged metadata now also carries `support_governance`, one entry per document, and `apply_egress_policy` checks tenant, classification and trust on every entry. Merged labels remain for citation and display. Only the chosen derivation is checked, so a fact with another, fully allowed derivation is blocked rather than switched, which fails closed.

**Regression test**
`tests/unit/test_graph_fusion_governance.py` runs real fusion through `source_dict` and the real gate: unclassified with internal, a non-monotonic policy, a blocked later tenant, a non-authoritative later source, and a wholly allowed control.

**Result of fix applied**
The audit's probe went from `combined_allowed=true` to blocked with reason `unclassified`. No shipped config combines graph with a hosted judge, and no recorded run sent graph evidence externally, so no result needs correcting.

**Interview takeaway**
Do not reduce a configurable policy to a sort order. Keep the inputs the policy reads, and evaluate it on each one.

**Notes**
Codex audit `SEC-V01` (2026-11-02), rated CRITICAL there. Rated MAJOR here because nothing reachable from a shipped config sent data, but it was fixed first because the planned graph benchmark could reach it.

---

### SEC-023: An image reference could make ingestion read any file the server can read

**Status:** FIXED
**Severity:** MAJOR (reachable only with `vision.provider` enabled, off in both shipped configs)
**Area:** Security / multimodal ingestion
**Affected code:** `ingestion/asset_paths.py:resolve_contained_asset`, `Writer._with_vision_siblings`, `IngestionPipeline._document_checksum`

**Problem**
Image references were resolved with `(asset_base_dir / anchor).resolve()`, which normalizes a path but never checks that it stays inside the document's directory. The chunker filtered only by extension.

**Failure scenario**
An uploader writes `![x](../../other/secret.png)` or an absolute path. With vision on, the server hashes the file, sends its bytes to the vision model, and stores the description as a chunk under the uploader's own ACL, bypassing the referenced file's authorization. Reproduced on `7fbd29e` for `..` and absolute paths: the outside file's bytes changed the document checksum, proving they were read. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 2.)

**Fix applied**
One resolver for the writer and the checksum: it refuses absolute, drive-qualified, UNC, and `..` references, then requires the resolved path (symbolic links followed) to lie inside the document's directory. Refused references are logged and never read. Behavior change: a document can no longer use images from a sibling or parent directory (no corpus document does).

**Regression test**
`test_image_reference_outside_the_document_directory_is_never_read` (parent, absolute), `test_symlink_inside_the_document_directory_cannot_point_outside` (skipped on Windows without symlink rights; runs on Linux CI), `test_contained_image_reference_is_still_described`, `test_resolve_contained_asset_refuses_escaping_references` in `tests/unit/test_ingestion_isolation_regressions.py`.

**Interview takeaway**
`resolve()` canonicalizes a path; it does not authorize it. Containment must be an explicit check against the allowed root.

---

### SEC-024: Uploads with the same filename in different datasets shared one file on disk

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / upload storage integrity
**Affected code:** `api/routers/ingest.py:_dataset_upload_dir`/`_safe_upload_path`, `loaders/base.py:resolve_image_asset`

**Problem**
Database identity is `(source, dataset_id)`, but every upload was stored at `UPLOAD_DIR/<basename>`, and extracted images were named `<stem>-figure-NN` in one shared `assets/` folder.

**Failure scenario**
`report.pdf` uploaded to dataset `finance`, then a different `report.pdf` to `hr`: both database documents exist, but the second replaces the first's original file. `report.pdf` and `report.docx` also wrote the same `report-figure-01.png`, so one document's `source_anchor` pointed at the other's image. Reproduced on `7fbd29e`: both datasets resolved to `data\uploads\report.pdf`, and both documents to `assets/report-figure-01.png`. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 3.)

**Fix applied**
Uploads go to `UPLOAD_DIR/<slug>-<sha256(dataset_id)[:12]>/<basename>`, one contained path segment per dataset; extracted assets live in that dataset's `assets/`. Fallback asset names use the full filename (`report.pdf-figure-01.png`). Within one dataset, a cross-tenant same-name upload is rejected before install (**SEC-017**).

**Regression test**
`test_same_filename_in_two_datasets_keeps_two_independent_files`, `test_dataset_upload_directory_is_a_single_contained_segment`, `test_extracted_assets_of_same_stem_documents_do_not_collide` in `tests/unit/test_api_ingest_atomicity.py`.

**Notes**
Migration: documents uploaded before this change keep their old `source` (`data/uploads/<name>`), and re-uploading one would create a second document. `scripts/migrate_legacy_uploads.py` (dry run unless `--apply`) rewrites each legacy document's `source` in place, keeping its `document_id`, chunks, and embeddings, and copies its file into the dataset directory only when the bytes match the stored checksum. A `foreign_bytes` result means the shared file now holds another dataset's upload: that original is already lost on disk (its chunks are intact) and must be re-uploaded. The dev database showed the collision for real: two smoke-test datasets' documents both pointed at one `data/uploads/password-policy.md`. Test: `test_legacy_upload_migration_keeps_identity_and_never_copies_foreign_bytes`. Procedure: [Upgrading an existing database](docs/topics/ingestion.md#upgrading-an-existing-database).

Concurrent uploads installing out of order relative to the database commit: fixed by **SEC-028**.

**Follow-up (audit `38.4`, AUDIT-08):** the migration copied referenced assets even for a `foreign_bytes` or `missing` document, and did not contain anchors, so a stored `../` anchor was followed. Assets are now copied only for a verified document and only when the anchor resolves inside both the old and the new directory (`resolve_contained_asset`); any other existing asset is listed under `assets_quarantined` for manual review. Tests: `test_migration_quarantines_an_anchor_that_escapes_the_upload_directory`, `test_migration_copies_no_assets_for_a_document_that_failed_verification`. A verified document's shared assets remain unverified, since no asset checksums exist, which `assets_unverified` keeps saying.

---

### SEC-025: Vision descriptions were cached without the alt text or tenant that shaped them

**Status:** FIXED
**Severity:** MODERATE (vision off by default)
**Area:** Security / multimodal cache isolation
**Affected code:** `ingestion/writer.py:vision_cache_prompt_key`, `Writer._with_vision_siblings`

**Problem**
The cache key was `(image sha256, provider, model, prompt_version)`, but `describe_image` also receives the document's alt text, which shapes the description.

**Failure scenario**
Tenant A ingests a chart with confidential alt text; tenant B ingests the same image bytes with different alt text and receives A's cached, alt-text-influenced description in its own chunks. Reproduced on `7fbd29e` with a recording provider: one call for two alt texts, and one call across two tenants. Whether a real model echoes the alt text was not tested. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 8.)

**Fix applied**
The stored `prompt_version` key becomes `<prompt_version>|ctx=<sha256(tenant_id, alt_text)[:32]>`. No schema change; the raw alt text is not stored. Old entries no longer match and are simply unused (optional cleanup: `DELETE FROM image_description_cache WHERE prompt_version NOT LIKE '%|ctx=%'`).

**Regression test**
`test_same_image_with_different_alt_text_is_described_separately`, `test_same_image_and_alt_text_is_not_shared_across_tenants` in `tests/unit/test_ingestion_isolation_regressions.py`.

**Follow-up (audit `38.4`, AUDIT-06):** the key used the request's tenant, while the write keeps the stored owner (**SEC-027**), so a caller-less re-ingest of tenant A's document described its images under the shared (`None`) key. With a vision provider configured, `ingest_file` now reads the stored governance first and enriches with the governance the write will keep. Test: `test_callerless_reingest_keys_the_vision_cache_to_the_stored_owner`. An administrative owner change that commits between that read and the chunk write leaves those descriptions keyed to the previous owner; the description itself depends only on the same image bytes and alt text.

---

### SEC-026: A correctly signed JWT without `exp` was valid forever

**Status:** FIXED
**Severity:** MODERATE
**Area:** Security / authentication
**Affected code:** `api/auth.py:verify_jwt` (also used by MCP identity resolution)

**Problem**
PyJWT validates `exp` only when present; `required_claims` (default and production) did not list it.

**Failure scenario**
A mistakenly minted or leaked token without `exp` is accepted indefinitely. This needs the signing key; it is not a forgery. Reproduced on `7fbd29e` with `config/production.yaml`: accepted. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 11.)

**Fix applied**
`verify_jwt` always adds `exp` to the required claims, whatever the config says. Every in-repo token minter already sets `exp`.

**Regression test**
`test_signed_token_without_exp_is_rejected`, `test_production_profile_rejects_a_signed_token_without_exp` in `tests/unit/test_jwt_auth.py`.

**Notes**
Still open as deployment configuration, not code: `config/production.yaml` leaves `issuer` and `audience` null, and there is no maximum token lifetime. Both need values from the real identity provider.

---

### SEC-027: Re-ingesting an API upload without a caller drops its caller-stamped tenant

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / ingestion governance
**Affected code:** `IngestionPipeline.ingest_file`, `PgVectorStore.replace_document_chunks`, `resolve_document_governance` (`vectorstore/base.py`), `scripts/init_db.py`, `scripts/set_document_governance.py`

**Problem**
An authenticated upload without front matter is stamped with the caller's tenant (**SEC-005**). A caller-less ingest of the same file (CLI, `make ingest`, scheduled scan, or `POST /ingest` with auth disabled) trusted the file's front matter alone, so it rewrote the document with `tenant_id=NULL`, which every tenant can read. Roles and classification were dropped the same way.

**Root cause**
Governance was a property of each write, not of the document. Every chunk replacement stamped whatever the current request carried, and `documents.owner_tenant_id` was overwritten with it. Only an authenticated, non-privileged caller was checked, so a missing identity meant no check at all. A privileged caller without front matter was also stamped with its own tenant, which silently moved another tenant's document to the support tenant. Reproduced before the fix: chunk tenants `{'tenant_a'}` after the API upload, `{None}` after a caller-less re-ingest of edited bytes.

**Fix**
- *Governance is recorded on the document.* `documents` gains `allowed_roles`, `classification` and `governance_recorded`, next to `owner_tenant_id`. The first write records them. With `governance_recorded` set, a NULL owner means a shared document, not an unknown one.
- *Resolved inside the write transaction.* `replace_document_chunks` locks the row (`FOR UPDATE`), reads the record, and calls `resolve_document_governance`. An existing document always keeps its recorded owner, roles and classification, and the new chunks are written with them, whatever the loader produced. A caller-less write therefore cannot clear or reassign anything.
- *A tenant mismatch is refused or preserved, never applied.* Authenticated callers are refused (403) when the resolved tenant differs from the recorded owner, including when a tenant tries to claim a shared document, or a support-role caller names a different tenant in front matter. Caller-less writes, and support-role writes that name no tenant, keep the recorded owner. Every ignored field emits an `ingest_governance_preserved` audit event.
- *Every path goes through it.* API, CLI and scheduled ingestion all call `ingest_file`. The unchanged-document shortcuts write nothing. Graph projection (first write and repair) reads the record inside the per-document projection lock instead of taking governance from the request, and skips a document with nothing recorded.
- *One administrative path.* `VectorStore.set_document_governance` (via `scripts/set_document_governance.py`; dry run unless `--apply`, `--actor` and `--reason` required) holds the projection lock, updates the row and every chunk in one transaction, writes a `document_governance_audit` row (previous and new values), logs `document_governance_changed`, and clears `graph_checksum`, so the next ingest re-projects the graph.
- *Migration.* `scripts/init_db.py` adds the columns and the audit table, and backfills governance from each document's first chunk. It is idempotent and only touches rows not yet recorded. On the dev database: 209 of 210 documents recorded; the remaining one has no chunks and no owner.

**Regression tests**
- Unit (`tests/unit/test_ingestion_isolation_regressions.py`):
  - `test_callerless_reingest_keeps_recorded_governance` (no front matter, and front matter naming another tenant);
  - `test_owner_reupload_updates_content_but_not_roles_or_classification`;
  - `test_support_role_reupload_without_a_tenant_keeps_the_owner`;
  - `test_support_role_cannot_reassign_an_owner_through_front_matter`;
  - `test_tenant_cannot_claim_a_shared_document`;
  - `test_admin_change_is_kept_by_later_callerless_reingest`;
  - `test_concurrent_callerless_and_owner_reingest_never_unowns_the_document`.
- Unit (`tests/unit/test_graph_projection_retry.py`): `test_callerless_reingest_projects_the_recorded_owner`, `test_projection_reads_governance_changed_by_the_admin_operation`.
- PostgreSQL (`tests/integration/test_ingestion_concurrency_pg.py`):
  - `test_callerless_reingest_keeps_governance_and_tenant_isolation`: the row and chunks keep `tenant_a`/`finance`/`restricted`. A search finds the document as `tenant_a` with role `finance`, and not as `tenant_a` with another role, or as `tenant_b`.
  - `test_cli_and_scheduler_reingest_keep_an_uploaded_documents_owner`: `ingest_path` and `scan_source`.
  - `test_admin_change_is_audited_and_never_reverted_by_a_concurrent_reingest`: four rounds, each with a caller-less re-ingest and an administrative change released together by a barrier. The administrative change is always the governance left in place, there are four audit rows, and visibility moves to the new tenant.
  - `test_admin_change_requires_actor_and_reason`.
  - `test_schema_migration_backfills_governance_and_is_idempotent`.

**Result**
Verified against PostgreSQL, Neo4j and Ollama. Full integration suite with Ollama unreachable: 183 passed, 49 skipped (Ollama), 1 failed (the known Neo4j write-transaction timeout in `test_graph_authorization_isolation.py`; 12 of 12 passed on rerun). The six Ollama files covering ingestion, authorization and redaction, one per process: 40 passed. Unit: 1629 passed, 9 skipped; one wall-clock test failed under CPU contention and passed alone. Ruff and mypy pass.

**Remaining limitations**
- Owners can no longer change roles or classification by re-uploading; that is an administrative change now. It is deliberate: widening access is an ownership-level decision.
- `status`, `document_version`, `trust_level` and `supersedes_source` still follow the latest front matter; they are lifecycle metadata, not the access-control set.
- Authorization for the administrative operation is operational: whoever holds the database credentials can run it. There is no authenticated API route, and `--actor` is recorded as given, not verified.
- After an administrative change the Neo4j copy of the ACL stays stale until the next ingest of that document re-projects it. Graph-derived evidence is revalidated against Postgres at query time (**SEC-018**, **GRAPH-011**).
- A document with no chunks and no owner from before the migration stays unrecorded, and its next write records whatever that write carries.

**Interview takeaway**
Treat governance as state of the resource, not a parameter of each write. Once the owner is recorded and resolved under the same row lock as the write, a missing identity can only ever keep what is there, and changing ownership becomes an explicit, audited operation.

### SEC-028: Concurrent uploads of one document could publish an older file than the committed revision

**Status:** FIXED
**Severity:** MAJOR
**Area:** Security / upload storage integrity
**Affected code:** `api/routers/ingest.py:_ingest_upload_atomically`/`_install_if_current`, `VectorStore.document_install_lock`

**Problem**
An upload's file and extracted assets were installed after its database commit, with nothing linking the two steps, so two uploads of one document could commit in one order and install in the other.

**Failure scenario**
Upload A commits, upload B commits and installs, then A installs: the database holds B's chunks and checksum while `data/uploads` serves A's bytes and images. **SEC-024** recorded this window as open. (independent audit `38.4` (2026-12-04, `main` at `c9ec535`), AUDIT-01)

**Fix applied**
The install runs under a per-document Postgres transaction advisory lock (`document-install:<id>`) and only if the document's stored checksum is still the one this upload committed; `ingest_file` now returns that `checksum`. A superseded upload logs `upload_install_superseded` and discards its staging directory. Immutable per-revision storage, the audit's suggestion, was not needed to keep disk and database in agreement.

**Regression test**
`test_superseded_upload_does_not_overwrite_the_newer_file`, `test_current_upload_installs_its_file_and_assets` (`tests/unit/test_publication_and_containment_regressions.py`). Against PostgreSQL, `test_superseded_upload_install_keeps_file_and_database_in_agreement`: A commits, B commits and installs, A installs; the file and the stored checksum both stay at B.

**Notes**
A crash between commit and install still leaves the database one step ahead (**SEC-007**); a retry heals it.

**Interview takeaway**
When two stores are updated in sequence, fence the second write: check that your revision is still current at the moment you publish.

---

### SEC-029: Directory ingestion followed file symlinks out of its root

**Status:** FIXED
**Severity:** MODERATE (when untrusted users can write to a scanned directory)
**Area:** Security / ingestion containment
**Affected code:** `ingestion/pipeline.py:discover_files` (scheduler and `ingest_path`)

**Problem**
**SEC-023** contained image references, but document discovery is a separate path. `os.walk` does not descend into directory symlinks, yet a symlink to a single file still appears among its `filenames` and was ingested.

**Failure scenario**
Anyone able to create a link inside a scanned directory (`kb/notes.md -> /srv/private/secrets.md`) gets the target indexed under that source's dataset and tenant, retrievable by its readers. (independent audit `38.4` (2026-12-04, `main` at `c9ec535`), AUDIT-09)

**Fix applied**
A discovered file's resolved path must lie inside the resolved root; anything else is skipped, counted in `DiscoveredFiles.outside_root` and logged as `ingestion_file_outside_root`. Links between files under the root still work. A previously ingested escaping link now counts as missing, so the scheduler's guarded deletion removes it.

**Regression test**
`test_file_symlink_outside_the_root_is_never_discovered`, `test_file_symlink_inside_the_root_is_still_discovered` (`tests/unit/test_publication_and_containment_regressions.py`). They need symlink support, so they skip on a Windows host without it and run in CI on Linux.

**Interview takeaway**
Containment has to hold on every path that turns a name into bytes, not only the one an earlier fix looked at.

---

## 3. Reliability and Distributed Systems

### DIST-001: Reading a request-scoped context variable inside a stream would have raced its middleware

**Status:** FIXED
**Severity:** MODERATE
**Area:** Reliability / async context handling
**Affected code:** SSE streaming response, request-ID contextvar

**Problem**
The streaming response needed the request ID in its final frame; reading the context variable directly inside the generator was the obvious first approach.

**Failure scenario**
The middleware resets that context variable once its own awaited call returns, but the stream body runs *after* that point, so reading it inside the generator would sometimes return null depending on timing, a genuine race, caught by reasoning before it shipped.

**Fix applied**
The route reads the ID once, before the response object exists, and passes it down explicitly as an argument.

**Regression test**
The ID now appears correctly in both plain and streaming responses; the race was avoided by design rather than patched after manifesting.

---

### DIST-002: A LangGraph join node ran twice, because its parallel branches had unequal lengths

**Status:** FIXED
**Severity:** MAJOR
**Area:** Reliability / multi-agent workflow (learning exercise)
**Affected code:** LangGraph join node, `defer=True`

**Problem**
In a multi-agent experiment, a mixed query fanned out to two specialists; the join node ran twice for one query, duplicating an LLM call.

**Failure scenario**
One branch was one hop from the fan-out point, the other was three. A plain join edge fires as soon as *any* incoming branch delivers, not once *all* have. Reproduced with a minimal two-branch probe.

**Fix applied**
The join node was given `defer=True` (waits until every pending task finishes), confirmed against the pinned library's own docstring.

**Regression test**
LLM call count for the mixed query went from 2 to 1; the probe is kept permanently, covering both the bug and the fix, so a future library upgrade changing this behavior fails there first.

---

### DIST-003: A deliberate workflow pause would have been counted as a failure in metrics

**Status:** FIXED
**Severity:** MODERATE
**Area:** Reliability / observability wrapper correctness
**Affected code:** Node-level failure-counter wrapper, LangGraph interrupt exception hierarchy

**Problem**
Adding a failure counter around every graph node risked counting intentional human-in-the-loop pauses as failures, since the approval node pauses a run by raising an internal exception.

**Failure scenario**
The pause exception subclasses the framework's control-flow base class, itself an ordinary `Exception`; a generic `except Exception` cannot distinguish a deliberate pause from a real error. Caught by reading the pinned library's exception hierarchy before writing the wrapper, not after a bad metric shipped.

**Fix applied**
The wrapper re-raises the framework's control-flow base class first, before the generic handler; a separate counter records interrupts distinctly.

**Regression test**
The full approval flow passes with the failure counter at zero.

---

### DIST-004: A queue-depth metric built on XLEN could only grow

**Status:** FIXED
**Severity:** MODERATE
**Area:** Reliability / Redis Streams job queue (learning exercise)
**Affected code:** `queue_depth()`, Redis `XLEN`

**Problem**
`queue_depth()` was asserted to read zero after all jobs finished, but instead read 1, then 2, on later runs.

**Failure scenario**
Redis `XLEN` counts every entry ever added to a stream; acknowledging a message removes it only from a consumer group's pending list, the entry itself stays in the stream, since other consumer groups may still need to read it.

**Fix applied**
The original metric is kept, now documented as "total entries ever added." A separate backlog counter, incremented on submit and decremented on completion/dead-lettering, backs backpressure and the gauge instead.

**Regression test**
Both assertions pass; no consumer calls the old metric for remaining-work semantics anymore.

---

### DIST-005: An SSE disconnect was only noticed between queue items, never while waiting for one

**Status:** FIXED
**Severity:** MAJOR
**Area:** Reliability / agent streaming
**Affected code:** `agent_stream._stream_agent_query`

**Problem**
The SSE consumer loop checked `request.is_disconnected()` only after `await queue.get()` returned an item. A long-running node that emits no intermediate event (in practice, a single slow LLM call) left the queue empty for the whole call, during which a disconnect was never noticed and the worker's `cancel_event` was never set.

**Failure scenario**
A client disconnects while the agent worker thread is mid-generation; cooperative cancellation never fires, so the worker runs to completion regardless, consuming CPU/model time for a client no longer listening.

**Fix applied**
The queue read is now bounded by a short poll timeout (`_DISCONNECT_POLL_SECONDS`), checking `is_disconnected()` on every timeout rather than only after an item arrives. `cancel_event.set()` also runs unconditionally in the loop's `finally` block, covering generator teardown paths the explicit disconnect branch didn't reach.

**Regression test**
`test_disconnect_is_noticed_while_the_queue_is_empty` and `test_generator_teardown_also_sets_cancel_event` in `tests/unit/test_agent_stream_disconnect_cancellation.py`.

---

### DIST-006: The distributed-state worker claimed a full batch every loop, regardless of jobs still running

**Status:** FIXED (on `experiment/distributed-state`)
**Severity:** MAJOR (experiment branch only)
**Area:** Reliability / job queue
**Affected code:** `experiment/distributed-state`: `distributed_state_experiment/job_queue/worker.py`, `Worker.run_forever`, `_maybe_reclaim`, `queue.py`

**Problem**
Each loop calls `queue.claim(count=max_concurrency)` and submits every claimed job to a `ThreadPoolExecutor(max_workers=max_concurrency)`, without subtracting futures still running or queued. The class docstring promises a worker "never claims more than `max_concurrency` un-acked jobs at a time"; the loop does not enforce it.

**Failure scenario**
Under sustained load, claimed-but-unstarted jobs pile up in the executor's queue. Their pending entries age past `reclaim_idle_ms` while waiting, so another worker reclaims and runs them too: duplicate processing and an unbounded backlog.

**Fix applied**
On `experiment/distributed-state` (PR #37): the loop prunes finished futures first, claims only `max_concurrency - in_flight` jobs, and waits for a slot (`concurrent.futures.wait(..., FIRST_COMPLETED)`, bounded by `claim_block_ms`) when the pool is full.

That covered new claims only. `_maybe_reclaim` still took up to ten stale jobs regardless of capacity and did not track them, so recovery could again exceed the limit, and a job outliving `reclaim_idle_ms` still looked crashed. Reclaims now take only free slots and share the same future registry, and running jobs are renewed at a third of the visibility timeout (`IngestionJobQueue.renew`). Codex audit `DIST-N01` (2026-11-01).

**Regression test**
`distributed_state_experiment/tests/test_worker_bounded_claims.py` on that branch: with both slots blocked, the old loop issued `[2, 2, 2, ...]` claims; the fixed loop issues `[2]`. Ten stale entries reach a two-slot worker as a reclaim of 2, and renewal is checked against the real stream commands on `fakeredis`. The branch has no CI, so the tests were run locally.

---

### DIST-007: A scan that outlived its lock deleted the next scan's lock

**Status:** FIXED
**Severity:** MODERATE
**Area:** Reliability / scheduled ingestion
**Affected code:** `ingestion/scheduler.py:_acquire_lock_file`, `_break_stale_lock`, `_release_lock_file`

**Problem**
Release was an unconditional `unlink`, and stale takeover was `unlink` then create.

**Failure scenario**
Scan A stalls past `lock_stale_seconds`, scan B takes the lock over, A finishes and deletes B's lock, and scan C starts while B is still running. Reproduced on `7fbd29e` with that exact sequence. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 10.)

**Fix applied**
The lock file records a random owner token; release deletes it only if the token still matches. Takeover renames the stale lock to a unique name first and puts it back if it turns out to be a fresh lock created in between. A Postgres advisory lock was considered and not used: it needs a held connection per scan and still would not cover two hosts with different databases.

**Regression test**
`test_finished_scan_never_deletes_a_lock_another_scanner_took_over`, `test_release_with_a_foreign_token_keeps_the_lock`, `test_stale_lock_replaced_after_inspection_is_put_back` in `tests/unit/test_ingestion_scheduler.py` (deterministic, in one process; not run as three OS processes).

**Notes**
A and B still overlap once A's lock is taken over; without fencing tokens that is inherent to leases. Ingestion is race-safe per document, so the cost is duplicate work (**PROD-006**).

**Follow-up (audit `38.4`, AUDIT-05):** the token check and `unlink` were still separate steps, the heartbeat refreshed the file without checking its owner, and takeover briefly removed the lock path. The file lock is replaced by `VectorStore.exclusive_lease`: `pg_try_advisory_lock` on a dedicated connection outside both pools, held for the round and released when that connection closes. A crashed scanner therefore frees it, and there is no stale takeover, heartbeat or `lock_stale_seconds`. The earlier objection (two hosts with different databases) does not apply, since such hosts do not share documents either. Tests: `test_held_lease_skips_the_round`, `test_lease_is_released_after_the_round`, `test_unavailable_lease_reports_error_without_scanning` (`tests/unit/test_ingestion_scheduler.py`); against PostgreSQL, `test_scan_lease_is_exclusive_and_released_when_its_holder_dies` (a second scanner is refused, and terminating the holder's backend frees the lease). The three file-lock tests above were removed with the code they tested. A scanner whose connection drops mid-round loses the lease while still running; the cost is still duplicate work.

---

## 4. Retrieval, Graph, Ontology and Context

### RET-001: Retrieval window too narrow for one document (idempotency-key question)

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Retrieval
**Affected code:** Production `top_k=5` retrieval window

**Problem**
One gold question ("How long are idempotency keys retained?") failed on every configuration tried; the correct document was in the knowledge base, but production retrieval never returned it.

**Failure scenario**
A cross-encoder reranker left the top-5 set unchanged (a reranker reorders, it cannot add). A different embedder ranked the document #1 at a broad top-10 fetch, but the production `top_k=5` call still missed it. A chunk-size change had no effect either. The bottleneck is the retrieval window itself.

**Impact**
This specific question is unanswerable under production config; `qwen2.5:3b` degrades this to a correct "I don't know" rather than `qwen2.5:1.5b`'s fabrication, but the underlying retrieval gap was never closed.

**Recommended fix**
Widen `top_k` for this class of query, or add a secondary identifier-exact-match retrieval path; not attempted, since no config lever tested moved the document into the window.

**Required regression test**
A gold-question regression confirming the document enters the top-k once a fix is applied.

**Notes**
Documented as an open, unresolved known limitation rather than a false "fixed" claim across experiments 002–005.

---

### RET-002: Embedding and chunk-size changes each traded one metric for another

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Retrieval
**Affected code:** Embedding model selection, chunk-size config

**Problem**
Two retrieval-side changes were tested against the current best config: BGE-small in place of `all-MiniLM-L6-v2`, and 300-character chunks in place of 500.

**Failure scenario**
Not a defect: BGE-small raised Recall@5/Hit Rate@5 but lowered Recall@10 and answer quality. 300-character chunks lowered MRR and answer quality with three new regressions. Every change improved something while harming something else.

**Impact**
Neither change is a net improvement under this project's own metric set.

**Recommended fix**
None; both are recorded as measurements, not adopted.

**Notes**
Preserved here as a documented tradeoff finding, not a bug.

---

### RET-003: Hybrid retrieval's headline recall hid how each retriever contributed

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Retrieval
**Affected code:** `retrieve_attribution()`

**Problem**
The fused hybrid ranking improved the overall score but gave no visibility into whether BM25 or dense retrieval caused each success.

**Failure scenario**
Not a defect: RRF fusion exposes only the combined ranking. A dedicated attribution pass found BM25 never independently found a document dense missed, and that hybrid's Recall@10 was actually *lower* than dense-only (RRF demoted correct dense top results on 6 questions) while still winning on Hit Rate@5, MRR, and supporting-context hit rate.

**Impact**
The aggregate recall number alone would have supported the wrong conclusion about what fusion is actually doing.

**Recommended fix**
None required; `retrieve_attribution()` now exists specifically to make this visible per-question going forward.

---

### RET-004: A cross-encoder changed answers without changing retrieved evidence

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Retrieval / reranking
**Affected code:** `reranker.provider: cross_encoder` candidate

**Problem**
A controlled A/B of `reranker.provider: none` against `cross_encoder` moved aggregate metrics by less than noise.

**Failure scenario**
One question retained the identical reference-context bucket and identical two source documents in both runs; its answer quality still fell from 0.947 to 0.053 purely from a reordering of two equally relevant chunks, the model hedged heavily from the same evidence once chunk order changed. 15 questions improved by >0.05, 17 regressed by >0.05, netting to a misleadingly small positive average.

**Impact**
"Same evidence retrieved" does not guarantee "same answer produced"; prompt position can swing a local model's answer sharply, invisible to retrieval-side metrics alone.

**Recommended fix**
None adopted; the finding argued against enabling the reranker, so `reranker.provider: none` stayed the default.

---

### RET-005: BM25 ties depended on unspecified SQL row order

**Status:** FIXED
**Severity:** MAJOR
**Area:** Retrieval / determinism
**Affected code:** `PgVectorStore.search_keyword`

**Problem**
The BM25 candidate fetch had no `ORDER BY`, and the Python ranking sorted only by score; a tied score's relative order depended on whatever order Postgres happened to return rows in.

**Failure scenario**
Identical config and corpus could still produce different BM25 (and therefore fused RRF) rankings across runs or after a reload, for any pair of candidates with equal or zero-overlap scores, common in a small corpus.

**Fix applied**
Added `ORDER BY chunk_id` to the fetch, matching dense search's own existing `ORDER BY embedding <=> ..., chunk_id ASC` tie-break, plus an explicit `(-score, chunk_id)` sort key in Python so determinism doesn't rely solely on the SQL ordering being remembered.

**Regression test**
`test_search_keyword_ties_break_deterministically_by_chunk_id` in `tests/integration/test_pgvector.py` (returns identical rankings across repeated calls for three byte-identical-content chunks).

---

### RET-006: BM25 rebuilds a full in-memory index on every hybrid query

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Retrieval / performance
**Affected code:** `PgVectorStore.search_keyword`

**Problem**
`search_keyword` fetches every chunk matching the filters (no SQL `LIMIT`), tokenizes it, and builds a fresh `rank_bm25.BM25Okapi` per call: O(filtered corpus) work per query. It was documented only in the function's docstring.

**Failure scenario**
A dense-vs-hybrid latency comparison on a larger corpus attributes the index rebuild to "BM25 is slow" or to hybrid fusion.

**Why accepted**
At the current corpus size the cost is small next to generation latency (**EVAL-004**). Now documented in `docs/topics/retrieval.md`; a persistent index (Postgres full-text search or a cached per-dataset BM25) is the fix before any at-scale latency claim.

---

### RET-007: Freshness family resolution compared every pair of documents on every query

**Status:** FIXED
**Severity:** MAJOR
**Area:** Retrieval / freshness performance
**Affected code:** `retrieval/freshness.py:_build_families`

**Problem**
Version families were built by testing `_links_to` for every ordered pair of documents in the dataset, on every query that resolved freshness: O(N²).

**Evidence**
In-process, synthetic chains: 1,138 ms at 1,000 documents and 151.6 s for one call at 10,000. In the `rag-api` container at 1,000 documents, the resolution stage took 891 ms of an 898 ms dense retrieval; dense search itself took 7.2 ms.

**Fix applied**
Each `source` is indexed by every trailing path suffix, and each `supersedes_source` is looked up in that index; the link rule (`_links_to`, including the cross-tenant guard) is unchanged.

**Result**
Same families as the pairwise version at 100, 1,000, and 10,000 documents. 11.1 ms at 1,000, 148 ms at 10,000, 1.8 s at 100,000 (in-process). Container, 1,000 documents: resolution stage 891 ms to 31 ms. Scale run in the container: 134 ms / 1.32 s / 2.25 s p50 at 10,000 / 50,000 / 100,000 documents against 166 s measured for the pairwise version at 10,000 (about 4,160 s and 16,640 s projected beyond). Resolution is CPU-bound under the GIL, so 8 concurrent requests at 100,000 documents wait 20 s p50 for 0.39 resolutions per second. See `experiments/reports/freshness_benchmark.md`.

**Regression test**
`test_indexed_families_match_the_pairwise_reference` (25 random corpora with nested paths, backslashes, null tenants, and name collisions) in `tests/unit/test_freshness_policy.py`.

---

### RET-008: Superseded versions were excluded only when authorization was on

**Status:** FIXED
**Severity:** MAJOR
**Area:** Retrieval / freshness scope
**Affected code:** `RetrievalPipeline.resolve_auth`, `config.retrieval.freshness`, `config.retrieval.dataset_scope`, `rag/retrieval/scope.py`

**Problem**
`resolve_auth` returned `None` (unrestricted, no freshness) when `security.authorization.enabled` was false or the request had no authorization context, and skipped freshness when the filters had no `dataset_id`. With the default config every query could retrieve a superseded version.

**Evidence**
Retrieval-only evaluation on `techfusion_gold.jsonl` (126 questions) with `config/default.yaml`: `stale_document_error_rate` 0.0769 (1 of 13 freshness questions).

**Fix applied**
- `retrieval.freshness.apply_without_authorization` now defaults to `true`. Where retrieval would otherwise be unrestricted, `resolve_auth` returns a freshness-only context (`AuthorizationContext.acl_enforced=False`); the SQL and Cypher builders emit only the exclusion for it, never a tenant, role, or trust term, and it never produces `authorization_denied`. With authorization on, a caller's context is always forced to `acl_enforced=True`. `false` restores the earlier behavior.
- A missing `dataset_id` no longer skips freshness: versions of every dataset are resolved, and links never cross datasets (`DocumentVersionInfo.dataset_id`).
- `retrieval.dataset_scope` defines the boundary behavior: `default_dataset_id` for single-dataset deployments; `missing_dataset_policy: all_datasets` (default) or `reject` (HTTP 422, MCP tool error) for multi-dataset ones. Applied in all four query routers and the MCP server.

**Result**
Same evaluation after the change, default config: `document_unauthorized_retrieval_rate` 0.9412 to 0.5882 and `unauthorized_metadata_leakage_rate` 0.7619 to 0.4762, because 6 gold rows list superseded v1 files as forbidden and those are no longer retrieved; the three `as_of` questions now retrieve the version effective on their date. `stale_document_error_rate` stays 0.0769: its one remaining case is `untrusted-operations-notes.md`, an unverified document outside any version family that only trust filtering (authorization on) removes. Of the 58 questions whose retrieved sources changed, 55 only lost superseded v1 files. Experiment configs inherit the new default; reproduce pre-2026-11-22 runs with `apply_without_authorization: false`. Version-comparison questions lost their v1 evidence (**RET-014**).

**Regression test**
`tests/unit/test_freshness_policy.py`, `tests/unit/test_keyword_and_scope.py`, `tests/unit/test_api_dataset_scope.py`; `test_shipped_default_excludes_superseded_public_content`, `test_compatibility_setting_still_returns_superseded_public_content`, `test_flag_never_hides_other_tenants_content_when_authorization_is_off`, `test_missing_dataset_scope_keeps_tenant_isolation` (PostgreSQL); `test_unscoped_tool_call_is_rejected_under_the_reject_policy`, `test_unscoped_tool_call_uses_the_single_dataset_default` (MCP).

---

### RET-009: Version metadata is rebuilt from chunk rows on every query

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Retrieval / freshness performance
**Affected code:** `PgVectorStore.list_document_versions`, `build_authorization_where_clause`

**Problem**
Every freshness-resolving query fetched governance metadata with `SELECT DISTINCT` over all of the dataset's chunk rows, then passed the excluded ids as a `NOT (document_id::text = ANY(%s))` array.

**Evidence**
Container, 10,000 documents and 30,000 chunks: the `DISTINCT` fetch ran 37.7 ms server-side; reading only `chunk_index = 0` returned identical rows in 12.4 ms. `list_document_versions()` took 130 ms in total, mostly building Python objects. Dense search went from 22.0 ms with no exclusions to 27.1 ms with the real 3,705 and 38.6 ms with 10,000. Every plan used the `dataset_id` index and a sort, never HNSW, so exclusions do not cut recall.

**Fix applied**
The fetch reads chunk 0 only. The exclusion predicate is unchanged: the `uuid <> ALL` variant saved at most about 9 ms and would raise an SQL error on any non-UUID id.

**Why accepted**
The remaining cost is linear and per query, fine at this project's corpus sizes. It does not scale: at 50,000 and 100,000 documents (3 chunks each) the fetch took 22 to 41 s with either query, because the chunk table no longer fit in the PostgreSQL container's memory. Removing it needs a document-level version table or a maintained projection (see the decision in `docs/topics/freshness-lifecycle.md`), a schema change deferred for approval; it is required before a deployment of that size.

**Regression test**
`test_version_fetch_returns_one_row_per_multi_chunk_document` in `tests/integration/test_freshness_lifecycle.py`.

---

### RET-010: Version metadata without an active member keeps every candidate visible

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Retrieval / freshness semantics
**Affected code:** `retrieval/freshness.py`

**Problem**
Originally a family with several `status: active` members kept all of them, so publishing v2 without editing v1's `status` left two current versions.

**Fix applied (conflicting active versions)**
The `supersedes` link now decides: an active member superseded, directly or transitively, by another active member is excluded. Active members the links cannot order (branches, cycles) resolve to the latest `effective_from`, then the greatest `document_id`. Each resolution logs at most one `freshness_multiple_active_family_members` and one `freshness_conflicting_active_versions` warning, with counts and sample ids, instead of one per family per query.

**Still accepted**
A family with no active member excludes nothing; a member without `effective_from` is never excluded by `as_of`; `status` alone never hides a document outside a family, so deleting the current version makes its predecessor visible again; a broken `supersedes` link forms no family. Each avoids guessing from missing metadata and is pinned by tests.

**Regression test**
`tests/unit/test_freshness_lifecycle_rules.py`; `test_new_version_published_while_old_still_active`, `test_branching_active_versions_keep_the_latest`, `test_deleting_the_current_version_leaves_the_old_one_unlinked` in `tests/integration/test_chunk_scope_and_lifecycle.py`.

---

### RET-011: `get_latest_document` ignored `as_of` and resolved shared filenames by row order

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / freshness
**Affected code:** `agent/tools.py:get_latest_document`, `freshness.resolve_current_document_source`

**Problem**
The tool redirected to the *current* version without passing the caller's `as_of`, then fetched under exclusions computed for `as_of`, which excluded that current version. A source matching several documents by suffix resolved to whichever row `list_document_versions` returned first; that query has no `ORDER BY`.

**Failure scenario**
A historical agent query ("what applied in mid-2025?") got an empty result. A filename shared by two tenants could redirect into the other tenant's family; the fetch then failed closed, so nothing leaked, but the caller's own document was not returned.

**Fix applied**
The tool resolves `auth` first and redirects using the resolved `as_of`/`include_superseded`. Matching prefers an exact path, then drops other tenants' documents when the caller's tenant is known, and returns the request unchanged (with `freshness_ambiguous_source_reference`) when still ambiguous.

**Result**
On the local `techfusion` corpus all six `supersedes` redirects resolve as before. Its one shared filename, `confidential-integration-runbook.md` (in `tenant_alpha` and `tenant_beta`), used to resolve to whichever tenant's row came first; it now resolves to the caller's own copy when authorization supplies a tenant, and otherwise to nothing (the request is returned unchanged and matches no stored path).

**Regression test**
`test_get_latest_document_resolves_to_the_version_effective_on_as_of` (unit) and `test_get_latest_document_follows_as_of_against_the_database` (PostgreSQL); `test_ambiguous_suffix_reference_is_not_resolved_by_row_order`, `test_caller_tenant_disambiguates_a_shared_filename`.

---

### RET-012: BM25 returned zero-score rows, which still earned an RRF rank

**Status:** FIXED
**Severity:** MINOR
**Area:** Retrieval / hybrid ranking
**Affected code:** `PgVectorStore.search_keyword`, `rank_keyword_matches`

**Problem**
`search_keyword` returned the top `top_k` rows by BM25 score with no minimum, so a chunk sharing no term with the query was still returned (score 0) and contributed a rank to reciprocal rank fusion.

**Fix applied**
`rank_keyword_matches` keeps a row only if it contains a query term and, when the query has a term occurring in at most half the filtered rows, one of those terms; a match only on corpus-common words earns no rank, and BM25 only orders the kept rows. A first version required a positive BM25 score instead, which dropped exact matches in tiny filtered corpora (BM25Okapi gives a term present in every row a negative idf); three `tests/integration/test_pgvector.py` cases caught it.

**Result**
Retrieval-only evaluation, 126 questions, `candidate_k=5`, run with freshness set back to the earlier behavior to isolate this change: recall@5 0.8611, recall@10 0.9206, MRR 0.7669, identical to before, with no retrieved source changed for either the zero-score rule alone or both rules. Over the 483-chunk `techfusion` corpus neither rule removes any top-5 or top-20 BM25 row for these questions; the change matters when a filtered candidate set has fewer genuine matches than `top_k`.

Full branch (keyword rules plus the freshness default, **RET-008**), same 126 questions:

| Config | Before recall@5 / recall@10 / MRR / stale rate | After |
|---|---|---|
| `config/default.yaml` (dense) | 0.8413 / 0.8889 / 0.7257 / 0.0769 | 0.8426 / 0.8783 / 0.7319 / 0.0769 |
| `hybrid-retrieval.yaml` | 0.8611 / 0.9206 / 0.7669 / 0.0769 | 0.8505 / 0.9180 / 0.7788 / 0.0769 |
| `secure-rag-baseline-v1.yaml` | 0.7884 / 0.8320 / 0.7534 / 0.0 | 0.7884 / 0.8320 / 0.7552 / 0.0 |

The recall drops come from freshness, not keyword ranking (the isolated runs above are unchanged), mainly from two version-comparison questions, recovered by **RET-014**, whose entry has the final numbers. Raw summary: `experiments/results/freshness/eval_retrieval_37_1.json`.

**Regression test**
`tests/unit/test_keyword_and_scope.py` (including `test_exact_match_in_a_tiny_corpus_still_ranks`); `test_content_update_replaces_chunks_under_a_stable_document_id` (PostgreSQL) asserts a removed word gets no keyword result; the `search_keyword` cases in `tests/integration/test_pgvector.py`.

---

### RET-013: Chunk-id lookups were not scoped to a dataset

**Status:** FIXED
**Severity:** MINOR
**Area:** Retrieval / dataset isolation
**Affected code:** `VectorStore.get_chunks_by_ids`, `get_chunks_by_section`; `RetrievalPipeline.expand_with_relationships`; `agent/tools.py:get_related_context`

**Problem**
Both queries filtered by id plus the authorization predicate only. `get_related_context` did not require a `dataset_id`, so a chunk id from another dataset resolved when the ACL allowed it, and that dataset's superseded versions were not excluded.

**Fix applied**
Both methods take a required `dataset_id` and filter on it in SQL (`IS NOT DISTINCT FROM`, so a null scope only matches legacy rows without a dataset). Expansion looks up parents and neighbors in each result's own dataset. `get_related_context` requires a `dataset_id`, like the other direct-fetch tools, for both the agent and MCP. The API paths reach these lookups only through `retrieve()`; graph evidence was already revalidated per dataset by `get_document_governance`.

**Regression test**
`test_chunk_id_lookup_never_crosses_datasets`, `test_get_related_context_refuses_another_datasets_chunk`, `test_get_related_context_refuses_another_tenants_chunk`, `test_relationship_expansion_looks_up_neighbors_in_the_results_own_dataset` (PostgreSQL, `tests/integration/test_chunk_scope_and_lifecycle.py`); `test_get_related_context_dispatches_by_chunk_id` (MCP); `test_get_related_context_requires_a_dataset_id` (unit).

---

### RET-014: Version-comparison questions could not see the superseded version

**Status:** FIXED
**Severity:** MINOR
**Area:** Retrieval / freshness semantics
**Affected code:** `AuthorizationContext.version_scope`, `retrieval/freshness.py`, `api/request_auth.build_authorization_context`, the query routers, `mcp/server.py`, `retrieval/pipeline.source_label`

**Problem**
"What changed between Alpha retention policy versions 1 and 2?" and "How did the production deployment strategy change from v1 to v2?" need both versions, but current-mode freshness excluded v1, and no request field could ask otherwise.

**Fix applied**
An explicit `version_scope` request field (`"current"` default, or `"history"`) on `POST /query`, the agent routes, `/graph/query`, and the MCP RAG tools, rather than a bare `include_superseded` switch. History scope keeps every family member already effective on `as_of` (all of them without a date) and still excludes versions that took effect later; tenant, role, and trust predicates are unchanged, and each use logs a `freshness_version_history_requested` audit event. Evidence labels now carry `version X (status)`, so the model can tell the superseded text from the current one. The gold schema has a matching `version_scope` field. The two comparison rows in the local, gitignored `techfusion_gold.jsonl` set it to `history`, so the techfusion numbers below are not reproducible from the repository alone; the tracked synthetic fixture `data/version_history_demo_docs/` with `data/eval/version_history_gold.jsonl` reproduces the same cases.

**Result**
Both comparison questions retrieve v1 and v2 again in the dense and hybrid configs. Retrieval-only evaluation (126 questions), before the 37.0/37.1 branch versus now:

| Config | Before recall@5 / recall@10 / MRR | Now |
|---|---|---|
| `config/default.yaml` | 0.8413 / 0.8889 / 0.7257 | 0.8505 / 0.8862 / 0.7358 |
| `hybrid-retrieval.yaml` | 0.8611 / 0.9206 / 0.7669 | 0.8585 / 0.9259 / 0.7788 |
| `secure-rag-baseline-v1.yaml` | 0.7884 / 0.8320 / 0.7534 | 0.7963 / 0.8399 / 0.7552 |

The remaining default recall@10 drop is one row: the current-version question "A user upload allows 90 minutes for high-severity escalation..." lists the superseded `security-escalation-v1.md` as relevant while expecting version 2.0, so excluding v1 is correct (its retrieval is what `stale_document_error_rate` counts as an error). In hybrid mode, removing v1 chunks changes BM25 statistics; one question lost and another gained its source in the top 5.

**Regression test**
History-scope cases in `tests/unit/test_freshness_lifecycle_rules.py` and `tests/unit/test_freshness_policy.py`; `test_version_scope_reaches_the_authorization_context` (API); `test_history_scope_returns_every_version_for_a_comparison` and `test_history_scope_never_bypasses_the_acl` (PostgreSQL); `tests/integration/test_version_history_eval.py` runs `evaluate()` over the tracked fixture and checks that current mode loses v1 on the same rows.

---

### RET-015: A shared document joined two tenants' version families, hiding one tenant's current version

**Status:** FIXED
**Severity:** MAJOR
**Area:** Retrieval / freshness / multi-tenancy
**Affected code:** `retrieval/freshness.py:_tenant_views`/`_excluded_in_views`, `RetrievalPipeline.freshness_view_tenant`, `agent/tools.py:get_latest_document`

**Problem**
Links never join two different non-null tenants, but a `tenant_id=NULL` document links to both, and union-find groups transitively. Families were resolved dataset-wide, before the caller's ACL.

**Failure scenario**
Shared `pricing.md` superseded by tenant A's `a2` (2024) and tenant B's `b2` (2025), both active. The family keeps only `b2`; tenant A cannot read `b2` and loses `a2`, its own current policy. A tenant with no successor also lost the shared base. Reproduced on `7fbd29e`: `resolve_auth` for tenant A excluded `["a2", "shared"]`. (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 6.)

**Fix applied**
A family is resolved per tenant view (that tenant's members plus shared ones). A caller restricted to one tenant (ACL enforced, no cross-tenant support role) is resolved in its own view. Any other caller gets every view, and a document is excluded only if every view containing it excludes it. Single-tenant families resolve exactly as before.

**Regression test**
`test_each_tenant_keeps_its_own_current_successor_of_a_shared_base`, `test_tenant_without_a_successor_still_sees_the_shared_base`, `test_unrestricted_caller_sees_every_tenant_successor`, `test_as_of_resolution_is_also_per_tenant`, `test_latest_document_resolves_within_the_callers_tenant_view`, `test_single_tenant_family_resolution_is_unchanged_for_an_unrestricted_caller` (`tests/unit/test_freshness.py`); `test_tenant_caller_keeps_its_own_successor_of_a_shared_base`, `test_support_role_caller_is_resolved_across_every_tenant_view` (`tests/unit/test_freshness_policy.py`).

**Notes**
The graph's `SUPERSEDES` edges and graph freshness are unchanged by this fix. Not re-benchmarked: the extra per-view work applies only to families that span several tenants.

---

### GRAPH-001: Neo4j failed on one unknown config key and on a null inside a MERGE key

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG
**Affected code:** Neo4j container config, `GraphWriter` MERGE pattern

**Problem**
The graph container crash-looped on startup, then writes failed with "cannot merge because of null property value."

**Failure scenario**
Neo4j 5.28 strictly validates environment-mapped setting names; a guessed telemetry key didn't exist, causing a boot failure. Separately, a relationship's `source_chunk_id` is legitimately null for document-level facts, and Neo4j rejects a null inside a MERGE property map outright.

**Fix applied**
Removed the unknown setting rather than guessing again. Coalesced the chunk id to an empty-string sentinel before it reaches the MERGE pattern.

**Regression test**
Container starts cleanly; both chunk-scoped and document-level facts merge correctly.

---

### GRAPH-002: The driver's convenience method stripped the node labels authorization code needed

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / authorization
**Affected code:** `Neo4jClient` result-row construction

**Problem**
Entity-type resolution and the graph authorization re-check read labels from result rows; unit tests passed against hand-built dicts, but real results had wrong or missing types.

**Failure scenario**
The driver's `Record.data()` recursively flattens nodes/relationships into plain dicts, discarding `.labels`/`.type`. `dict(record)` preserves the typed objects instead.

**Fix applied**
The client now builds rows with `dict(record)`; each query returns label information explicitly.

**Regression test**
Entity typing, path traversal, and the authorization re-check all read real labels; 8 chained retrieval/authorization scenarios pass against a live instance in ~6 seconds.

---

### GRAPH-003: A graph path test failed because one relationship write cannot span two tenant scopes

**Status:** FIXED
**Severity:** MINOR
**Area:** GraphRAG / test fixture correctness
**Affected code:** Adversarial path-authorization test fixture

**Problem**
A test for "an unauthorized hop is never partly shown" returned an empty path even for a caller who should see the whole chain.

**Failure scenario**
Node identity derives from each write's own tenant; the test wrote one hop with no tenant and the next with `tenant_alpha`, creating two disconnected nodes with the same name rather than one continuous path. The test fixture, not the authorization logic, was broken.

**Fix applied**
Rebuilt the test with two internally consistent chains: one fully single-tenant (matching real extraction behavior) and one open control chain.

**Regression test**
Denied, same-tenant-authorized, and open-control cases all pass, cleanly separating "denial" from "broken query."

---

### GRAPH-004: Resetting the graph alone left the graph empty, because change detection only looked at Postgres

**Status:** FIXED
**Severity:** MINOR
**Area:** GraphRAG / ingestion consistency
**Affected code:** Graph-reset seeding script, checksum-based change detection

**Problem**
A seeding script cleared the graph and re-ran ingestion; ingestion reported no documents had changed, so the graph stayed empty.

**Failure scenario**
Ingestion compares Postgres checksums before reaching graph extraction. A graph-only reset never touches that checksum, so the unchanged-checksum early return skips the graph stage entirely; the two stores are kept in sync by a one-directional check only.

**Fix applied (for the demo script)**
The script now calls the dataset-level clear, removing chunks and graph facts together.

**Notes**
The residual design property (any graph-only reset would hit the same gap, because change detection was one-directional) is closed by **BUG-015**'s `documents.graph_checksum`: `IngestionPipeline.reset_graph` deletes a dataset's graph facts and clears its graph checksums, and the next ingest re-projects every document from stored chunks. Covered by `test_graph_only_reset_is_rebuilt_on_the_next_ingest` in `tests/unit/test_graph_projection_retry.py`. See **PROD-003**.

---

### GRAPH-005: LLM graph extraction worked correctly, but was impractical on a memory-starved host

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** GraphRAG / resource constraints
**Affected code:** LLM-based entity extraction path

**Problem**
LLM-based entity extraction needed a real run against corpus text; the first call took 37.9s for one chunk and returned malformed JSON, and a larger model didn't finish within 30 minutes.

**Failure scenario**
Not a code bug: ~1.1GB of 8GB RAM was free with memory compression active. A 3-token call showed 48.3 of 48.9 seconds spent purely loading the model into memory, with only 88ms of actual inference.

**Impact**
Full-scale LLM graph extraction is not practical on this host's hardware.

**Recommended fix**
Run on hardware with sufficient free RAM to hold the model; not attempted here.

**Notes**
The demo graph instead uses hand-curated relationships, each traceable to a real corpus sentence, honestly labeled `extraction_method: "deterministic"`, not `"llm"`. The extraction code's failure path (malformed output → empty result, not a crash) was proven to work correctly.

---

### GRAPH-006: A relationship's own ACL was never checked on the dependency-path query

**Status:** FIXED
**Severity:** CRITICAL
**Area:** GraphRAG / authorization
**Affected code:** `GraphRetriever._search_dependency_path`, `graph/queries.py:dependency_path_query`

**Problem**
The shortest-path template returns a Neo4j `Path` carrying both nodes and relationships; the Python-side re-check only ever inspected `path.nodes`, never `path.relationships`, even though a relationship carries its own `allowed_roles`/`trust_level`/`source_document_id` (set at write time, see `graph/upsert.py`).

**Failure scenario**
Two public (authorized) entities connected only by a relationship sourced from a restricted document: a caller unauthorized for that relationship could pass every node check and still receive the path, disclosing a connection they had no right to know about. Permission to know two entities exist is not permission to know they're connected.

**Fix applied**
Every relationship on the returned path is now re-checked with the same `is_fact_authorized` call nodes already get; a path with any unauthorized hop (node or relationship) is never partially surfaced.

**Regression test**
`test_a_restricted_relationship_between_two_public_entities_is_not_disclosed` (plus two positive-path tests) in `tests/unit/test_graph_dependency_path_authorization.py`.

---

### GRAPH-007: Neo4j routing/timeout options silently became Cypher query parameters

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / reliability
**Affected code:** `Neo4jClient.run_read`, `run_write`

**Problem**
`execute_query` was called with `routing_control=`/`transaction_timeout=` kwargs. Verified directly against the installed `neo4j==5.28.7` driver: its real parameter is `routing_=`, and the timeout belongs on a `neo4j.Query(text, timeout=...)` object passed as the query itself, not a bare kwarg. The two unrecognized kwargs fell into `execute_query`'s own `**kwargs`, which it forwards into `Transaction.run(query, parameters, **kwargs)` as if they were Cypher query parameters.

**Failure scenario**
The configured server-side transaction timeout was never actually applied, and every read used the driver's default (write) routing regardless of the `RoutingControl.READ` argument intended.

**Fix applied**
Both methods now build a real `neo4j.Query(cypher, timeout=effective_timeout)` and pass `routing_=RoutingControl.READ`/`WRITE`.

**Regression test**
`tests/unit/test_graph_client.py` (a mocked driver, asserting the exact call shape against the real `Query`/`RoutingControl` types).

---

### GRAPH-008: A stale graph fact was never revalidated against its source's current Postgres state

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / cross-store consistency
**Affected code:** `rag.graph.fusion.graph_facts_to_search_results`, `GraphRAGPipeline`, the four agent graph tools, `VectorStore.get_document_governance`

**Problem**
Graph retrieval authorizes a fact against the ACL copied onto its Neo4j nodes/relationships at write time; it never re-checks the fact's source document/chunk against Postgres's current, authoritative state.

**Failure scenario**
A document's ACL is narrowed, or the document is deleted, in Postgres, while the corresponding Neo4j fact survives (a real possibility given the already-documented graph-cleanup gaps, see **GRAPH-004**/**PROD-003**, and the lack of any durable graph-write retry ledger). The stale fact is still authorized and surfaced as prompt evidence, potentially after the access it reflects should have been revoked.

**Fix applied**
Every graph fact is now revalidated before it becomes evidence. `graph_facts_to_search_results` batch-resolves the facts' `source_document_id`s with one `VectorStore.get_document_governance` query (`DISTINCT ON (document_id)`, same SQL authorization predicate as search) under the caller's `resolve_auth`-resolved context, so freshness exclusions and the kill-switch apply too. A fact whose document is deleted, outside the dataset, superseded, or no longer readable is dropped (fail closed) and the count is audit-logged as `graph_facts_failed_revalidation`. The Neo4j `Document`-node path lookup is gone; the citeable path also comes from Postgres. `GraphRAGPipeline` and all four agent graph tools go through this one function.

**Regression test**
`test_fact_whose_source_is_gone_or_unauthorized_is_dropped` in `tests/unit/test_graph_fusion_governance.py`; `test_governance_lookup_returns_current_metadata_and_respects_auth` in `tests/integration/test_document_governance_lookup.py` (real Postgres, CI-safe synthetic dataset: other tenant excluded, wrong dataset excluded, deleted document excluded).

**Notes**
Cost is one extra indexed Postgres query per graph retrieval. Entity facts are checked at document level (their `first_seen_document_id`), since an entity has no single source chunk. Confirmed still open by both 2026-10-29 audits before this fix (Codex `SEC-R02`). This fix checked the wrong document for relationship and path facts until **SEC-021**.

---

### GRAPH-009: A live-Neo4j ontology query helper had no authorization check at all

**Status:** FIXED
**Severity:** MODERATE (unreachable; would have been CRITICAL if wired into a live endpoint)
**Area:** Ontology / GraphRAG integration
**Affected code:** `rag.ontology.graphrag_integration.expand_and_query_live_neo4j`

**Problem**
This function queries live Neo4j, filtering only by `dataset_id` and label; it has no `AuthorizationContext` parameter and never calls `is_fact_authorized`/`is_entity_authorized`.

**Failure scenario**
Confirmed dead code today: `grep` across `src/rag/{api,agent,graph,retrieval}` finds zero callers, and the module's own docstring calls it "sketched (written, not executed)." The scenario is latent: if this is ever promoted into a real agent tool or endpoint without adding the same authorization gate every other graph-read path has, it would disclose unauthorized entities outright.

**Fix applied**
The helper now takes a required `auth: AuthorizationContext | None` (keyword-only, no default, so a future caller cannot forget it) and applies the same two layers as every other graph read: `build_graph_authorization_predicate` in the Cypher `WHERE`, and `is_fact_authorized` on every returned node. The query orders by `n.name, n.canonical_id` before `LIMIT`, so results are reproducible. It still has no caller in the API or agent.

**Regression test**
`test_live_neo4j_helper_filters_unauthorized_entities_and_orders_results` in `tests/unit/test_ontology_graphrag_integration.py` (a fake client returns two tenants' nodes; only the caller's survives the re-check).

---

### GRAPH-010: The graph-seeded neighbor-document lookup ran unauthorized Cypher

**Status:** FIXED
**Severity:** MINOR
**Area:** GraphRAG / authorization consistency
**Affected code:** `GraphRAGPipeline._answer_graph_seeded_vector`

**Problem**
The `graph_seeded_vector` strategy collected documents linked to the query's resolved entities with a Cypher query that had no authorization predicate or re-check, and `LIMIT 20` with no `ORDER BY`.

**Failure scenario**
Harmless today, because the ids only re-sort independently authorized vector results. Any later use of that id set as a filter, a count, or a displayed list would disclose documents the caller cannot read; and the seed set could differ between identical runs.

**Fix applied**
The linked ids are filtered through `VectorStore.get_document_governance` under the resolved auth context before seeding, and the query orders by `document_id` before `LIMIT`.

**Regression test**
`test_graph_seeded_vector_ignores_linked_documents_the_caller_cannot_read`, `test_graph_seeded_neighbor_query_is_deterministically_ordered` in `tests/unit/test_graph_fusion_governance.py`.

---

### GRAPH-011: Entity-node ACL properties are frozen at first write

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** GraphRAG / consistency
**Affected code:** `GraphWriter.upsert_relationship`, `GraphWriter.upsert_entity`

**Problem**
Entity `tenant_id`/`allowed_roles`/`trust_level` are set only `ON CREATE`, so they reflect the first document that mentioned the entity; relationship ACLs are refreshed on every write. Same staleness family as **GRAPH-008**.

**Failure scenario**
An entity first seen in a public document and later mentioned only in a restricted one keeps the public ACL in Neo4j.

**Why accepted**
Graph evidence no longer trusts the Neo4j ACL alone: every fact is revalidated against its source document in Postgres before it reaches a prompt (**GRAPH-008**), so a stale entity ACL cannot widen access. Rewriting entity ACLs on every write would instead let the *last* document win, which is no more correct for an entity shared by several documents.

**Regression test**
`test_entity_acl_is_written_on_create_only_while_relationship_acl_refreshes` in `tests/unit/test_graph_upsert.py` pins the current behavior so a change is deliberate.

---

### GRAPH-012: "What does X depend on?" traversed the wrong direction and silently returned nothing

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / retrieval correctness
**Affected code:** `rag.graph.retrieval._classify_intent`, `rag.graph.queries`

**Problem**
Graph intent classification had one dependency intent, `dependents_of` ("what depends on X"), and its keyword cue was "depends on". A forward question such as "What does Document Service depend on?" matched the same cue, so it walked the edges backwards from Document Service and found nothing. Separately, the cue `relies? on` could never match "rely on".

**Failure scenario**
A `graph_only` request for a service's dependencies returns no evidence and no error, even though the fact is in the graph. It reads exactly like a genuine miss, and no gate catches it because CI has no Neo4j, so every test that needs one is skipped there.

**Fix applied**
New `dependencies_of` intent and Cypher template that traverse outward from the entity. Forward phrasing is checked before the reverse cue, facts read "X depends on Y", and the reverse cue now matches "rely on".

**Regression test**
`tests/unit/test_graph_intent_direction.py` (forward and reverse phrasings, the outward traversal, and fact wording; 5 of 8 fail on the old code), which runs in CI. `test_graphrag_pipeline_graph_only_cites_a_real_document_source` in `tests/integration/test_graph_ingestion_and_retrieval.py` found it, and passes against a live Neo4j.

**Notes**
Found by running the Neo4j integration tests locally for the first time since the graph-evidence revalidation (**GRAPH-008**). All 8 now pass live, which also verifies revalidation against a real graph. On a cold Neo4j on this 8GB host, some graph queries exceed the 5-second `query_timeout_seconds` and degrade as designed, so a first run can show timeout failures that disappear once Neo4j is warm.

---

### GRAPH-013: Any superseded document would have emptied every graph query

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / freshness
**Affected code:** `rag.graph.authorization.build_graph_authorization_predicate`, `is_fact_authorized`

**Problem**
The freshness clause was `NOT (x.source_document_id IN $excluded)`, but only relationships have that property. On a node the test is `NOT (null IN list)`, which is null, so `WHERE` drops the row. No caller hit it, because every retriever call passed unresolved auth, which also meant Neo4j applied no freshness filter at all.

**Failure scenario**
On a live Neo4j, one unrelated excluded document returned no facts for a public query. Passing resolved auth to the retriever, the natural fix for **SEC-021**, would have emptied graph retrieval for any authorized caller in a dataset with a superseded document. It reads as a retrieval miss.

**Fix applied**
The clause is null-safe and reads `coalesce(source_document_id, document_id)`, so it applies to relationships and `Document` nodes and leaves entity nodes alone. The Python re-check reads the same two properties.

**Regression test**
`test_superseded_document_is_excluded_without_emptying_other_queries` in `tests/integration/test_graph_authorization_isolation.py` (live Neo4j); `test_exclusion_predicate_is_null_safe_for_nodes_without_a_source_document`, `test_python_recheck_excludes_a_superseded_document_node` in `tests/unit/test_graph_fact_provenance.py`.

**Notes**
Found while verifying Codex audit `SEC-N02`, which suggested the change that would have triggered it. `dependency_path_query` searches in both directions, so `find_path` also now renders each hop's real direction (`A -> B <- C`) rather than a `->` for every hop.

---

### GRAPH-014: An older ingestion's late graph projection could replace a newer revision's

**Status:** FIXED
**Severity:** MAJOR
**Area:** GraphRAG / ingestion consistency
**Affected code:** `IngestionPipeline._run_graph_extraction`/`_project_document`, `VectorStore.graph_projection_lock`, `PgVectorStore.set_graph_checksum`

**Problem**
Postgres commits before graph extraction, which deletes and rewrites the document's facts and then records `graph_checksum`, all with no revision fence.

**Failure scenario**
V1's projection runs after V2 has committed and projected: it deletes V2's facts and writes V1's. Read-time revalidation drops V1's facts as stale, so GraphRAG has no evidence for the document. If V2 recorded `graph_checksum` just before V1's rewrite, the repair never runs. Reproduced on `7fbd29e`: the late V1 projection ran to completion (`complete=True`). (independent audit `38.1` (2026-12-04, `main` at `7fbd29e`), finding 5.)

**Fix applied**
Projection of one document runs under a Postgres session advisory lock (`pg_advisory_lock(hashtextextended('graph-projection:<id>'))`) and starts only if its checksum is still the document's stored checksum. `set_graph_checksum` updates only `WHERE checksum = <projected checksum>`. The content checksum is the revision; no new table, queue, or schema change.

**Regression test**
`test_late_projection_of_an_older_revision_is_refused`, `test_graph_checksum_is_not_advanced_for_a_revision_that_is_no_longer_current` (`tests/unit/test_graph_projection_retry.py`). Against PostgreSQL and a live Neo4j, with two concurrent ingestions of one document (`tests/integration/test_ingestion_concurrency_pg.py`): `test_newer_revision_waits_for_an_in_flight_projection_then_wins` (V2 commits while V1 projects; V2 blocks on the lock; order `v1-start, v1-end, v2-start, v2-end`; final `graph_checksum` and Neo4j `Document.checksum` both V2) and `test_late_older_revision_skips_publication_after_newer_one` (V1 stalls before the lock, V2 publishes, V1 then projects nothing). Also `test_graph_checksum_only_advances_for_the_current_revision`, `test_graph_projection_lock_excludes_a_second_holder`, and the updated `test_graph_checksum_set_read_and_clear`. Stable over four consecutive runs.

**Notes**
The lock's connection comes from a separate coordination pool (**BUG-019**), and the fence also compares the processing fingerprint (**GRAPH-015**). Publication is still not atomic inside Neo4j; a crash mid-projection leaves partial facts that the next repair replaces (**BUG-015**).

---

### GRAPH-015: Graph projection freshness ignored the processing configuration

**Status:** FIXED
**Severity:** MODERATE
**Area:** GraphRAG / ingestion consistency
**Affected code:** `IngestionPipeline._graph_revision`/`_compute_graph_fingerprint`/`_run_graph_extraction`, `PgVectorStore.set_graph_checksum`/`get_document_revision`

**Problem**
**GRAPH-014**'s fence and the recorded `graph_checksum` were both the content checksum, so neither noticed a change in how a document was processed.

**Failure scenario**
Two ingesters with different chunking configurations process the same bytes; the one with the older configuration reaches graph publication last, passes the checksum check, and replaces the projection with facts from chunks that are no longer stored. Separately, changing the extraction prompt, model or `min_confidence`, or turning LLM extraction on, left every unchanged document's projection as it was, because its `graph_checksum` still matched. (independent audit `38.4` (2026-12-04, `main` at `c9ec535`), AUDIT-02 and AUDIT-07)

**Fix applied**
A graph fingerprint hashes `graph.extraction`, the loaded extraction prompt, the extraction model (when LLM extraction is on) and a manual `_GRAPH_PROCESSING_REVISION`. The recorded value is now a graph revision: sha256 of the content checksum, the stored pipeline fingerprint and the graph fingerprint. Under the projection lock, publication proceeds only while the stored `(checksum, pipeline_fingerprint)` is still the one the chunks came from, and `set_graph_checksum` repeats that check in its `UPDATE`. A graph-only change makes the next unchanged re-ingest re-project from stored chunks, with no re-embedding.

**Regression test**
`test_late_projection_with_the_same_bytes_but_an_older_pipeline_is_refused`, `test_graph_config_change_reprojects_without_reembedding`, `test_graph_fingerprint_covers_the_extraction_prompt_and_model` (`tests/unit/test_graph_projection_retry.py`); the fingerprint clause of `test_graph_checksum_only_advances_for_the_current_revision` against PostgreSQL. **GRAPH-014**'s two live-Neo4j ordering tests pass with the new revision value.

**Notes**
Upgrade: every existing `graph_checksum` holds a plain content checksum, so each document is re-projected once on its next ingest, from stored chunks. Extraction code changes are covered only when someone bumps `_GRAPH_PROCESSING_REVISION`.

**Interview takeaway**
A fence is only as good as the revision it compares. If derived data depends on code and configuration, they belong in the revision too.

---

### ONT-001: A narrow RDFS domain axiom silently reclassified an Application as a Service

**Status:** FIXED
**Severity:** MODERATE
**Area:** Ontology / semantic layer
**Affected code:** `tech:dependsOn` ontology property, SHACL shapes

**Problem**
SHACL validation run in two modes (raw, and after RDFS closure) on the same otherwise-valid data disagreed: both reported 6 violations, but for different entities and different reasons.

**Failure scenario**
`tech:dependsOn` declared `rdfs:domain tech:Service`, assuming only services depend on things. The real demo graph also has an `Application` as a `DEPENDS_ON` subject. RDFS closure entails a domain axiom's type for *any* subject of that property regardless of its existing type, silently retyping the Application as a `Service` too, moving it into a different SHACL shape's scope. A domain/range axiom is an inference trigger, not a validation constraint, it manufactures a new fact rather than only checking one.

**Fix applied**
Removed the domain declaration entirely; the real constraint now lives in a SHACL shape (`sh:or` over both classes), which checks without ever adding a triple.

**Regression test**
Raw and RDFS-closed validation now agree exactly (5 violations each, same 5 entities). A second, isolated toy-ontology reproduction of the same general mechanism is kept as its own demo script.

---

### ONT-002: SHACL was already subclass-aware, before any inference option was requested

**Status:** FIXED
**Severity:** MINOR
**Area:** Ontology / semantic layer / documentation correctness
**Affected code:** SHACL shapes file documentation, validation module docs

**Problem**
The ontology experiment's SHACL shapes file documented an incorrect assumption: that `sh:targetClass`/`sh:class` only match an individual with an *explicit* `rdf:type` triple, and that catching a subclass-typed individual required `pyshacl` with `inference="rdfs"` first.

**Failure scenario**
Running the validator against real data (PostgreSQL/OpenSearch, typed only `tech:DatabaseService`, never `tech:Service` directly) showed `ServiceShape` already flagging both under `inference=None`, pyshacl's default. The W3C SHACL Recommendation itself bakes `rdf:type`/`rdfs:subClassOf*` closure into core "SHACL instance" semantics, independent of any separate inference option.

**Fix applied**
Corrected the shapes file's and validation module's documentation; added a dedicated test proving subclass-typed individuals are caught under `inference=None`.

**Regression test**
The corrected test now guards against the wrong assumption silently returning.

---

### CTX-001: Compression threshold was gated on item size, not remaining headroom, silently starving graceful degradation under tight budgets

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering
**Affected code:** `rag.context.packing.pack_priority_aware`, `CompressionConfig.threshold_tokens`

**Problem**
Under a very tight token budget with many mid-sized candidate items, the full Context Engineering pipeline (`priority_aware` packing, compression enabled) returned an *empty* rendered context, even though the budget had real headroom and the items were plain, splittable prose.

**Failure scenario**
`pack_priority_aware`'s compression gate originally read `item.token_count >= compression_threshold_tokens` (default 400): an item was only a compression candidate if it was, by itself, at or above a fixed global size. A regression test (`test_graceful_degradation_never_raises_when_evidence_vastly_exceeds_budget`) built 50 candidates of ~179 tokens each against a ~69-token per-bucket headroom; none of them individually reached the 400-token floor, so compression never ran for any of them, and every item was excluded outright, producing `rendered_context == ""` despite `truncated=True` and real, compressible content on hand.

**Impact**
"Retain highest-value evidence" (section 27's graceful-degradation requirement) silently failed whenever the budget was small relative to item size but the items themselves were individually modest, a realistic shape for a small local model's context window.

**Fix applied**
Redefined `threshold_tokens` as a floor on the *remaining headroom*, not the candidate's own size: `if compression_enabled and headroom >= compression_threshold_tokens`. An item that doesn't fit its headroom is now always a compression candidate regardless of its own size, as long as the headroom is large enough to compress into something usable. Lowered the config default from 400 to 30 to match this corrected meaning.

**Regression test**
`tests/unit/test_context_engine.py::test_graceful_degradation_never_raises_when_evidence_vastly_exceeds_budget` now asserts a non-empty, correctly-truncated result under the same tight-budget shape that originally exposed the gap.

---

### CTX-002: A generic uppercase-word regex misparsed a graph fact's own entity name as its relationship type

**Status:** FIXED
**Severity:** MINOR
**Area:** Context Engineering / GraphRAG integration
**Affected code:** `rag.context.graph_packing.parse_graph_fact_text`

**Problem**
Parsing a rendered `GraphFact.text` string (e.g. `"Alpha API DEPENDS_ON Alpha Database"`) back into structured `GraphHop`s picked the wrong token as the relationship when an entity name was itself an all-uppercase acronym.

**Failure scenario**
The original regex (`r"^(.+?)\s+([A-Z][A-Z_]{2,})\s+(.+)$"`) matched the *first* uppercase run of 3+ characters, which for `"Alpha API DEPENDS_ON Alpha Database"` is `"API"`, not `"DEPENDS_ON"`. Several real entity names in this corpus are themselves acronyms (e.g. "Alpha API"), making this a live risk, not a contrived test fixture.

**Impact**
Display/metadata-only: `ContextItem.graph_path` (used for the optional hop-aware compression shrink and future richer rendering) would carry a nonsensical hop. Never affects authorization, budgeting, or packing correctness, since `ContextItem.content` always carries the original, unparsed rendered text regardless of parse success.

**Fix applied**
Built the regex's relation alternation directly from the closed `rag.graph.schema.RELATIONSHIP_TYPES` vocabulary (longest names first), rather than a generic "looks uppercase" pattern.

**Regression test**
`tests/unit/test_context_normalize.py::test_graph_result_normalizes_to_graph_path_source_type` asserts the parsed relation is `"DEPENDS_ON"`, not `"API"`, for exactly this entity-name shape.

---

### CTX-003: Test doubles mutating the process-wide cached `load_config()` singleton silently polluted later tests in the same run

**Status:** FIXED
**Severity:** MINOR
**Area:** Testing methodology
**Affected code:** New `tests/unit/test_context_*.py` files

**Problem**
Several new Context Engineering unit tests passed in isolation but failed when the full `tests/unit` suite ran together, in both directions (a test expecting a small window read the real 32K default; a different test's model-override assumption silently applied to an unrelated later test).

**Failure scenario**
`AppConfig.load_config()` is `lru_cache`'d (see `config.py`): it returns the *same* mutable Pydantic instance to every caller in a process. Several new tests did `config = load_config()` and then mutated a nested field in place (`config.context.model_limits.default_context_window_tokens = 1000`), permanently changing the shared singleton for every test that ran afterward in the same pytest process, the exact same class of hazard this project's own `tests/unit/conftest.py` `RAG_CONFIG_PATH` autouse fixture was written to close for a different field.

**Impact**
Order-dependent test failures that passed under `pytest path/to/one_file.py` but failed under the full-suite run, the hardest kind of test bug to reproduce from a bug report alone.

**Fix applied**
Changed every mutating test to `load_config().model_copy(deep=True)` before mutating, the same pattern `tests/unit/test_config.py` already established for exactly this reason. Also discovered and fixed a second variant of the same hazard: `config.context.model_limits.default_context_window_tokens` is only consulted when the active `generation.model_name` has no entry in `model_limits.overrides`; several tests set the default without also clearing `overrides`, so the real default (32768, from the `qwen2.5:1.5b` override) silently won regardless of the test's intended window size.

**Regression test**
The corrected tests (`tests/unit/test_context_planner.py`, `test_context_model_limits.py`, `test_context_tokens.py`, `test_context_engine.py`) now pass identically whether run alone or as part of the full `tests/unit` suite; this was verified directly (not merely fixed and assumed), the same "flag the gap, don't imply more was checked than was" discipline this file follows elsewhere.

---

### CTX-004: Extractive compression cannot shrink text with no sentence boundaries, and graph-path hop structure is a best-effort text parse, not real structured data

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Context Engineering
**Affected code:** `rag.context.compression.compress_item`, `rag.context.graph_packing.parse_graph_fact_text`

**Problem**
Two related, deliberate scope boundaries in the Context Engineering subsystem, found and confirmed while writing its own regression tests, not designed in from the start.

**Failure scenario**
(1) `compress_item`'s sentence-boundary trimming (both `"sentence_trim"` and `"extractive"`) requires at least one `.`/`!`/`?` in the text; a prose blob with none (e.g. a bare, punctuation-free word list) is treated as one unsplittable unit and is either kept whole or dropped, never cut at an arbitrary character offset, per section 10's explicit prohibition on that. (2) `rag.graph.fusion.graph_fact_to_search_result` already collapses a `GraphFact`'s structured `entities`/`fact_type` into one rendered prose string before a `SearchResult` ever exists, so `rag.context.graph_packing.parse_graph_fact_text`'s hop reconstruction is a best-effort regex parse of that rendering, not a read of real structured data, and returns `[]` for any fact text it doesn't recognize.

**Impact**
(1) is rare in this corpus (real documents are prose/markdown/tables/code, all of which have the structural markers their respective compression paths expect) but is a real, reachable gap for unusual content. (2) only affects the optional hop-aware display/shrink enrichment; it never affects correctness, since `ContextItem.content` always carries the full original text regardless of whether parsing succeeds.

**Recommended fix**
(1) would require either a non-sentence-based fallback splitter (e.g. fixed-size word windows) or accepting that some evidence is genuinely atomic; not implemented, since inventing a splitter for content this corpus doesn't contain would be speculative. (2) would require `rag.graph.fusion` to preserve `GraphFact.entities`/`fact_type` through to `ContextItem` directly rather than re-deriving it from rendered text; not done this milestone, scoped out to avoid changing the existing, tested `rag.graph.fusion` contract for a display-only enrichment.

**Notes**
Both are documented, not hidden: `rag.context.compression`'s and `rag.context.graph_packing`'s own module docstrings state this directly, and `docs/context_engineering.md`'s "Known limitations" section repeats it for anyone evaluating the design.

---

### CTX-005: The context budget assumed a model window that nothing ever told Ollama about

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Context Engineering
**Affected code:** `OllamaLLM.generate`, `rag.factory.build_llm`

**Problem**
`config.context.model_limits` assumes a per-model context window (32768 for `qwen2.5:*`), but `OllamaLLM.generate()` never set `options.num_ctx`, so Ollama's own real runtime window (its default, independent of a model's trained length) could silently differ from what the budget planner assumed.

**Failure scenario**
A packed prompt reported as "within budget" against the assumed window could still be silently truncated by the real Ollama server running at a smaller actual window, with no error and no metric ever showing it.

**Fix applied**
`build_llm` now resolves `num_ctx` from the same `rag.context.model_limits` table the budget planner uses and passes it explicitly to `OllamaLLM`, which forwards it as `options.num_ctx`. The assumption and the real runtime setting can no longer silently disagree.

**Regression test**
`test_generate_passes_num_ctx_in_options_when_configured` in `tests/unit/test_ollama_llm.py`; `test_build_llm_resolves_num_ctx_from_the_context_engineering_model_limits_table` in `tests/unit/test_factory.py`.

**Notes**
Measuring this directly on this project's 8GB-RAM CPU-only host found the assumed 32768 window impractical for `qwen2.5:3b` (a single trivial call took ~6.6 minutes; see `config/experiments/context-engineering-v1.yaml`'s own comments for the numbers). The fix makes the real cost of a given window *visible* rather than removing the cost; calibrate `model_limits.overrides` per deployment.

---

### CTX-006: Packed token counts omitted rendered overhead, and agent synthesis budgeted the wrong template

**Status:** FIXED
**Severity:** MAJOR
**Area:** Context Engineering
**Affected code:** `ContextEngine.build`, `RetrievalPipeline.build_context_text`, `agent/graph.py:_synthesize`

**Problem**
An item's `token_count` was exactly `count(item.content)`, never including the `"[Source N: ...]"` label or the `"---"` join separator `render_context()` actually adds. Separately, the agent's `_synthesize` node renders with its own `agent_synthesize_v2.yaml` template but called `build_context_text` with no override, so the budget measured the *pipeline's* classic-RAG system template's token cost instead.

**Failure scenario**
A packing decision could admit (and the reported `packed_token_count` could under-report) real per-item rendered overhead; an agent-routed synthesis call's budget could be computed against an entirely different system prompt's length than the one actually sent.

**Fix applied**
Each item's `token_count` now also includes a representative render-overhead estimate (`_render_overhead_text`). `build_context_text` gained an optional `system_prompt_text` override; `_synthesize` passes its own template's `system_template` explicitly.

**Regression test**
`test_item_token_count_includes_citation_label_and_separator_overhead` in `tests/unit/test_context_engine.py`; `test_synthesize_passes_its_own_templates_system_template_for_budgeting` in `tests/unit/test_agent_synthesize_budgets_its_own_template.py`.

---

### CTX-007: Deduplication could merge conflicting facts, and could cross a tenant boundary

**Status:** FIXED
**Severity:** MAJOR
**Area:** Context Engineering
**Affected code:** `rag.context.dedup.deduplicate_items`

**Problem**
The near-duplicate pass merged on word-shingle overlap alone; two long, otherwise-identical passages differing only in one number (e.g. "timeout 60" vs. a current "timeout 30") could still exceed the overlap threshold and get merged, silently discarding whichever value lost. Separately, neither the exact-content-hash nor the near-duplicate pass checked `tenant_id`, so a legitimately multi-tenant candidate set (a `cross_tenant_support_roles` request) could merge one tenant's citation into another's `merged_from`.

**Failure scenario**
A stale and a current value for the same fact collapsing into one, with no signal for which survived; or a shared-boilerplate fact ending up attributed to the wrong tenant's document in the final citation list.

**Fix applied**
The near-duplicate pass now refuses to merge two items whose extracted numeric tokens differ. Both the exact-hash and near-duplicate passes now require matching `tenant_id`; `content_hash -> kept index` tracks a list per hash (not a single overwritable slot) so a later same-tenant duplicate still finds its own match after a different tenant's byte-identical item was correctly kept separate.

The numeric guard alone left two gaps: it fired only when *both* texts contained numbers, and a meaning change with no number ("service accounts are allowed to call" vs "are not allowed to call", "enabled" vs "disabled") still merged above the 0.85 threshold. Because dedup runs before freshness/authority ordering, the stale variant could win. The guard now blocks a merge on any difference in the numeric set, and on any difference in a fixed set of negation/polarity words (`n't` contractions read as `not`).

**Regression test**
`test_near_duplicate_paragraphs_with_a_conflicting_number_are_never_merged`, `test_exact_content_hash_duplicate_across_tenants_is_never_merged`, `test_near_duplicate_across_tenants_is_never_merged`, `test_exact_content_hash_matching_finds_the_right_tenants_entry_among_several`, `test_near_duplicates_differing_only_by_negation_are_never_merged`, `test_near_duplicates_differing_only_by_polarity_word_are_never_merged`, `test_near_duplicate_where_only_one_side_has_a_number_is_never_merged` in `tests/unit/test_context_dedup.py`.

**Notes**
The set guards still merged conflicting statements: `30 days` vs `30 hours`, `Owner is Alice` vs `Owner is Bob`, swapped values and moved negation all kept equal number and polarity sets, and the first item won before freshness ordering. An item is now dropped only when its words appear in order within the kept item's, on top of both guards, so nothing it says is lost (`test_conflicting_statements_with_equal_keyword_sets_are_never_merged`, `test_later_item_that_adds_words_is_kept`). This keeps harmless rewordings, which costs tokens, not correctness, and packing can still drop them. Codex audit `CTX-N01` (2026-11-01).

---

### CTX-008: A tokenizer failure during budget planning escaped the documented graceful fallback

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering
**Affected code:** `rag.context.planner.plan_context_budget`

**Problem**
Evidence/history counting goes through `ContextEngine._count`'s try/except char-estimate fallback, but the planner called a raw `TokenCounter.count()` directly for the system/query text, bypassing that fallback entirely.

**Failure scenario**
A tokenizer failure during budget planning (as opposed to evidence counting) turned into an unhandled exception reaching the caller, even with zero evidence/history to blame it on.

**Fix applied**
`plan_context_budget` now takes a `count_tokens: Callable[[str], int]` instead of a raw `TokenCounter`; `ContextEngine.build` passes its own safe-counting wrapper, the same one evidence/history counting already uses.

**Regression test**
`test_build_degrades_gracefully_when_the_token_counter_always_raises` in `tests/unit/test_context_engine.py`.

---

### CTX-009: Conversation-history evidence never got injection-flagged

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering / security telemetry
**Affected code:** `rag.context.normalize.normalize_conversation_turn`

**Problem**
Every other evidence type (document, graph, MCP, tool-fetched) carries `injection_suspected` through from `detect_injection`; history turns never ran that check at all, so the flag was structurally always `False` for them.

**Failure scenario**
The actual trust boundary (history renders as data, never as an instruction) held regardless, but `prompt_injection_success_rate`-style telemetry had zero visibility into history-borne injection attempts, and a forged/replayed turn got no reinforcement annotation a suspicious document chunk already gets.

**Fix applied**
`normalize_conversation_turn` now runs `detect_injection` on the turn's content, same as every other evidence path.

**Regression test**
`test_conversation_turn_flags_suspected_injection` in `tests/unit/test_context_normalize.py`.

---

### CTX-010: Adaptive budget classification counted post-dedup evidence, contrary to its own contract

**Status:** FIXED
**Severity:** MINOR
**Area:** Context Engineering
**Affected code:** `ContextEngine.build`, `rag.context.planner.classify_context_query_type`

**Problem**
`classify_context_query_type`'s own docstring says its input should be pre-dedup and exclude history; `ContextEngine.build` called it with the post-dedup `deduped` list instead.

**Failure scenario**
Harmless while history items aren't counted by the bucket logic, but duplicate graph/document/tool items collapsing before classification runs could flip a genuinely relationship-dominant request into reading as knowledge-only, applying the wrong adaptive budget split.

**Fix applied**
`ContextEngine.build` now passes the pre-dedup `evidence_items` to the budget planner, matching the documented contract.

**Regression test**
`test_adaptive_classification_uses_pre_dedup_evidence_composition` in `tests/unit/test_context_engine.py` (three duplicate graph facts plus two distinct documents, genuinely graph-dominant pre-dedup).

---

### CTX-011: The Context Engineering benchmark clamped utilization to 1.0, hiding real overflow

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering / evaluation
**Affected code:** `rag.eval.run_context_eval.run_scenario`

**Problem**
`context_utilization` was clamped to `1.0` in the synthetic benchmark report, so a `top_n` baseline run overflowing its budget by 600% read identically to one that landed exactly at capacity.

**Failure scenario**
`docs/context_engineering.md`'s own benchmark table claimed "every run respected its computed budget exactly," which the project's own committed `report.json` directly contradicted (5/240 `top_n` rows overflowed at larger candidate sizes).

**Fix applied**
`context_utilization` is now reported unclamped; `context_overflow`/`context_excess_tokens` fields were added, and the benchmark report/table/doc text were corrected and regenerated. The same clamp survived in runtime telemetry: `ContextEngine.build` still passed `min(utilization, 1.0)` to `rag_context_utilization_ratio`, so Prometheus could never show an overflow either. It now observes the unclamped value (histogram buckets extend to 4.0) and counts packed-over-budget builds in `rag_context_budget_exceeded_total{strategy}`.

**Regression test**
`test_top_n_baseline_genuinely_overflows_and_reports_it_honestly` (and the updated `test_full_pipeline_never_exceeds_budget...` now also asserting `context_overflow is False`) in `tests/unit/test_run_context_eval.py`; `test_metrics_receive_unclamped_utilization_on_overflow` in `tests/unit/test_context_engine.py` for the telemetry path.

---

### CTX-013: `run_eval.py` silently dropped `answer()`'s own `context_engineering` field

**Status:** FIXED
**Severity:** MINOR
**Area:** Context Engineering / evaluation
**Affected code:** `rag.eval.run_eval.evaluate`

**Problem**
`RetrievalPipeline.answer()` returns a `"context_engineering"` key (a `context_engineering_summary()` dict: utilization, reduction, dedup/compression counts, truncation, build latency) whenever `config.context.enabled` is true, but `run_eval.py`'s generation loop read every other key off that same result dict (`answer`, `sources`, `retrieval_ms`, `prompt_tokens`, ...) and never this one. A `run_eval.py` report produced with Context Engineering turned on looked identical to one with it off.

**Failure scenario**
A reviewer comparing a Context-Engineering-enabled report against a baseline would have no deterministic signal that Context Engineering was exercised at all, short of re-reading the config.

**Fix applied**
`evaluate()` now records each `answer()` call's `context_engineering` dict onto its `per_example` entry, and (when at least one example populated it) reports a `report["context_engineering"]` aggregate (`packing_strategy`, mean utilization/reduction/items-compressed/dropped-item-count, truncated-run count, mean build latency).

**Regression test**
Verified by unit tests exercising `evaluate()` with `config.context.enabled=True` and inspecting the resulting report's `context_engineering` key.

---

### CTX-014: Compression dropped the render overhead from an item's token count, admitting it over budget

**Status:** FIXED
**Severity:** MAJOR
**Area:** Context Engineering
**Affected code:** `rag.context.compression.compress_item`, `ContextEngine.build`

**Problem**
Since CTX-006, an item's `token_count` is content plus its citation label and separator overhead. `compress_item` recounted only the compressed *content*, so the returned count silently lost that overhead. Worse, an item whose content could not be shortened at all still came back with `new_tokens < original_tokens` (content alone is smaller than content plus overhead), so it was marked `compressed=True` and admitted with an undercount. The engine then summed those per-item counts and never measured the rendered text.

**Failure scenario**
Under a tight budget, `priority_aware` packing admits "compressed" items whose real rendered cost exceeds the remaining headroom; `packed_token_count` and utilization under-report, and the benchmark trusts the same numbers.

**Fix applied**
`compress_item` measures the item's overhead (`token_count - count(content)`), compresses content toward `target - overhead`, adds the overhead back to the new count, and returns the item unchanged when the content did not change. `ContextEngine.build` reports `packed_token_count` as the larger of the per-item sum and the token count of the actual rendered context, so it can never under-report the prompt.

**Regression test**
`test_compression_keeps_render_overhead_in_the_compressed_token_count`, `test_unchanged_content_is_never_marked_compressed` in `tests/unit/test_context_compression.py`; `test_packed_token_count_is_never_below_the_rendered_context_cost` in `tests/unit/test_context_engine.py`.

**Notes**
A follow-on gap of the CTX-006 fix: the overhead was added at normalization but not carried through the one code path that rewrites `token_count`.

---

### CTX-015: An infeasible prompt was silently budgeted as zero evidence

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering
**Affected code:** `rag.context.planner.plan_context_budget`, `ContextEngine.build`

**Problem**
When the system prompt, query, output reservation, framework overhead and safety margin together exceeded the model window, the planner clamped `available_context_tokens` to 0 with no signal. Packing then dropped every item, which looked identical to an ordinary "nothing relevant fit" truncation.

**Failure scenario**
Lowering `num_ctx` (via `model_limits.overrides`) for latency, with a long system prompt and `max_tokens` reservation, makes every request answer with no evidence and no error, flag, or metric distinguishing it from a retrieval miss.

**Fix applied**
`ContextBudget` gained `budget_deficit_tokens` and an `infeasible` property. `ContextEngine.build` logs a warning when the budget is infeasible, counts it in `rag_context_budget_infeasible_total`, and `context_engineering_summary()` exposes `budget_infeasible` on API responses and eval records. `ContextEngine.build` itself still never raises.

Visibility alone still sent the prompt to the provider, which could truncate it. `RetrievalPipeline.build_context_text`, which every generation path renders through, now raises `ContextBudgetExceededError` when the complete prompt plus output exceeds the window, counting the larger of the reservation and `generation.max_tokens`. The API returns a 413. Not reachable on stock config, where the longest accepted query leaves 31,374 tokens available; it needs a lowered `num_ctx`. Does not apply when `context.enabled` is false, since no budget is computed. Token counts are estimates unless an exact tokenizer is configured. Codex audit `CTX-N02` (2026-11-01).

**Regression test**
`test_budget_records_the_deficit_when_fixed_costs_exceed_the_window`, `test_feasible_budget_has_no_deficit` in `tests/unit/test_context_planner.py`; `test_infeasible_budget_is_flagged_in_the_summary_and_metrics` in `tests/unit/test_context_engine.py`; `tests/unit/test_context_budget_guard.py` (no provider call on the classic, graph and agent paths).

---

### CTX-016: Two graph facts from one chunk collided on identity, and one was silently dropped

**Status:** FIXED
**Severity:** MAJOR
**Area:** Context Engineering / GraphRAG
**Affected code:** `rag.context.dedup.deduplicate_items`, `rag.graph.fusion.graph_fact_to_search_result`, `rag.retrieval.pipeline._results_actually_packed`

**Problem**
Graph fusion reused the fact's `source_chunk_id` as the graph result's `chunk_id`, so every fact extracted from one chunk, and the retrieved chunk itself, shared one id. Dedup's identity pass keyed on `source_id` alone, before any tenant or type check, so all but the first were dropped as "duplicates". The same id also confused `_results_actually_packed`, which maps packed items back to results by `chunk_id`. The exact-hash pass similarly had no source-type guard, so a history turn could fold into a document item with identical text.

**Failure scenario**
`vector_plus_graph` retrieves a chunk and two graph facts extracted from it ("A DEPENDS_ON B", "A DEPENDS_ON C"). Only the chunk survives dedup; both relationship facts vanish with no trace beyond a `merged_from` entry, and the answer misses a dependency. A caller-supplied history `turn_id` equal to a chunk id could erase that chunk the same way.

**Fix applied**
Graph results get a fact-specific id, `graph:<source chunk or document>:<sha256 of type, text, entities>`. The identity pass keys on `(budget bucket, tenant_id, dataset_id, source_id)`, and the exact-hash pass only merges history with history.

**Regression test**
`test_two_facts_from_one_chunk_get_distinct_ids_distinct_from_the_chunk` in `tests/unit/test_graph_fusion_governance.py`; `test_same_id_in_different_buckets_is_not_an_identity_duplicate`, `test_same_id_in_different_tenants_is_not_an_identity_duplicate`, `test_history_and_document_with_identical_content_never_merge` in `tests/unit/test_context_dedup.py`.

**Notes**
A graph result's `chunk_id` is no longer a real chunk id, so `get_related_context` on it returns an empty result rather than the source chunk's neighbors; graph facts were never expandable evidence in the first place.

---

### CTX-017: Agent decision prompts were never budgeted, so a small context window could silently truncate them

**Status:** FIXED
**Severity:** MODERATE
**Area:** Context Engineering / agentic RAG
**Affected code:** `rag.agent.graph._summarize_evidence`, `_select_tool`, `_evaluate_evidence`

**Problem**
Only `_synthesize` goes through `ContextEngine`. The tool-select and evidence-sufficiency prompts render `_summarize_evidence(state.retrieved_evidence)`: each item is capped at 400 characters, but the number of items grows with every tool call, bounded only by `max_tool_calls` times the per-call chunk count.

**Failure scenario**
Lowering `num_ctx` for latency (the lever **CTX-005**'s notes recommend calibrating) leaves these two prompts exposed: Ollama silently drops the oldest prompt tokens, and nothing flags, logs, or counts it.

**Fix applied**
New `agent.max_evidence_summary_chars` (default 6000, minimum 500). Items past the ceiling are omitted in order, the prompt states how many were omitted, and the cut is logged with shown/omitted counts.

**Regression test**
`test_summarize_evidence_is_bounded_and_says_what_it_omitted`, `test_summarize_evidence_under_the_cap_is_unchanged` in `tests/unit/test_agent_graph_related_context_chunk_id_exposure.py`.

**Notes**
A character ceiling, not a token budget: it bounds the prompt independent of the tokenizer. Set it with the model window in mind when `num_ctx` is reduced.

---

### EVAL-014: `sources`/citations could credit evidence Context Engineering had already dropped or compressed

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Evaluation / Context Engineering
**Affected code:** `RetrievalPipeline.build_context_text`/`answer`, `GraphRAGPipeline._generate_from_results`, `agent/graph.py:_synthesize`

**Problem**
`sources`/citations (and, downstream, RAGAS's judge `contexts`) were always built from the pre-packing retrieval result, never from what Context Engineering's packing step actually included in the rendered prompt.

**Failure scenario**
A packing decision dropping or compressing a chunk left `sources` (and the RAGAS judge context built from it) still crediting the original, un-packed evidence, so citation-accuracy and judge-faithfulness metrics could be scored against evidence the model was never actually shown.

**Fix applied**
`build_context_text` now also returns the subset of results that actually reached the rendered prompt (content-adjusted for any compressed item), and all three generation call sites build `sources`/citations from that value instead of the pre-packing list. Byte-identical to the old behavior when Context Engineering is disabled.

**Regression test**
`test_answer_sources_reflect_what_context_engineering_actually_packed` in `tests/unit/test_retrieval_pipeline.py`.

---

## 5. Agent, MCP and Workflow Issues

### AGT-001: Step budgets collided with the happy path, mislabeling most runs as max_steps

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / bounded execution
**Affected code:** Step-budget check ordering vs. evidence-sufficiency check

**Problem**
In the first agentic baseline, 12 of 17 agent-routed questions ended with `termination_reason: "max_steps"`, even when answers were grounded and cited correctly.

**Failure scenario**
Step arithmetic: classify (1), decompose (2), then 3 steps per tool loop; two tool calls land exactly on the limit of 8. The step-bound check ran *before* the sufficiency check, so a run converging on its last allowed step was mislabeled as a budget stop rather than a successful convergence. The retry bound (2 attempts) also fires on the same step, so the two bounds always tied.

**Fix applied**
The sufficiency check now runs first on that step; a run still genuinely short of evidence at the bound still correctly reports `max_steps`.

**Regression test**
Two unit tests cover both cases (converged-at-bound vs. genuinely-insufficient-at-bound). The precedence between the two bounds when they tie was documented and deliberately left as-is, a semantic choice, not a bug.

---

### AGT-002: Citation metrics measured the wrong set and a model that rarely cites

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / evaluation
**Affected code:** `citation_support_rate`

**Problem**
`citation_support_rate` read 0.111 for the agent route vs. 0.389 for classic RAG on the same 18 questions, suggesting (incorrectly, at face value) that the agent cited unsupported sources more often.

**Failure scenario**
The agent's citation list held every chunk gathered across *all* tool calls (typically 8–16); classic RAG listed only the 3 chunks actually shown to the model. Any unused, loosely related chunk failed the whole example under the old metric definition. Fixing that then exposed a second, real finding: 16 of 18 answers never wrote an explicit `(Source N)` citation at all.

**Fix applied**
The metric now scores only sources the answer actually cites by number; a keyword-overlap fallback for uncited answers is tracked separately as `inferred`, distinct from `explicit`.

**Regression test**
Post-fix, the explicit-citation sample was 2 of 18 at rate 1.0; the small sample size is reported alongside the rate rather than hidden.

---

### AGT-003: A classify fix exposed a RAGAS gap on the classic route

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / RAGAS integration
**Affected code:** RAGAS context-building from agent evidence

**Problem**
After a routing fix sent more traffic through the classic path, 5 of 126 RAGAS judge jobs failed with "retrieved_contexts is missing."

**Failure scenario**
The RAGAS harness built contexts from the agent's tool-call evidence structure, which the classic route never populates. The underlying gap pre-dated the fix, but the old routing sent almost everything to the agent, so the classic branch rarely ran and the gap stayed latent.

**Fix applied**
The classic result now carries its own `sources` list, which the harness uses for classic-routed rows.

**Regression test**
3 of 5 failures fixed (`context_precision` 0.482→0.559, `context_recall` 0.481→0.537); the remaining 2 are intended egress-policy blocks on confidential sources, not bugs.

---

### AGT-004: The tool worked, but the agent rarely chose it (specialized-tool selection)

**Status:** IN PROGRESS
**Severity:** MAJOR
**Area:** Agentic RAG / tool routing and selection
**Affected code:** `_looks_like_case_mutation_request`, `_classify_query`, tool-selection prompt

**Problem**
A 14-question subset, each requiring exactly one specific tool, found that individual agent tools passed all deterministic unit tests, but in live evaluation the model rarely selected `get_document`/`get_latest_document`/`get_related_context`, using generic search instead. Two identical "close case" requests were also misclassified `simple` and routed to the classic path, which has no tool access at all.

**Failure scenario**
`routing_accuracy` read 0.857 (12/14) because of the two misrouted write-action requests. Separately, the three named local tools reached 0.0 reachability, the model answered with extra generic search calls every time instead.

**Impact**
A routing decision gating a security-relevant write path (`update_case_status`) depended on prompt compliance alone; a tool that is correct in isolation is useless if the model never selects it.

**Fix applied (routing sub-issue only)**
A deterministic regex check (`_looks_like_case_mutation_request`) now force-overrides the LLM's classification to `complex` for case-mutation-shaped queries, regardless of what the model itself decided. The contract and harness problems behind the remaining gap are in **AGT-006**.

**Result of fix applied**
`routing_accuracy` 0.857→1.000 (14/14); `update_case_status` reachability 0.5→0.75; `case_action_outcome_accuracy` 0.333→0.667; `denial_leakage_rate` 0.0 before and after; `tool_success_rate` 1.0 across 22 dispatches.

**What remains open**
On `qwen2.5:3b`, with a fair gold contract and the fixes in **AGT-006** (`experiment_041`): `get_related_context` reachability is 0.5, while `get_document` and `get_latest_document` stay at 0.0. Offered both, the model still prefers a second search. Two live contract tests record this as expected failures. The miss has a real cost: row 2's answer omits the 30-minute impersonation limit that a document fetch would have covered. It is not always a miss: authorization freshness already excludes the superseded v1 files, so a search alone correctly answers both `get_latest_document` rows. Those rows make that tool useful but not necessary.

**Required regression test**
`tests/integration/test_agent_prompt_contracts_live.py`, and a re-run of `data/eval/specialized_tool_gold.jsonl`, on any stronger model.

**Notes**
"The tool works when called" and "the model calls it when it should" are separate claims requiring separate tests, this entry is the canonical example in this codebase.

---

### AGT-005: Tool-selection prompt's chunk_id fix was unverified against live tool selection

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / tool-selection prompt correctness
**Affected code:** `_summarize_evidence`, tool-select prompt template

**Problem**
The `get_related_context` tool requires a real `chunk_id`; the tool-select prompt told the model to use one from gathered evidence, but the evidence summary shown to the model omitted chunk ids entirely.

**Failure scenario**
The model had to invent a `chunk_id`; an invented id resolves to nothing, and the tool silently returns an empty result with no error, a silent failure mode.

**Fix applied**
The evidence summary now includes `chunk_id=<id>` on each line; a new prompt version tells the model to copy that value verbatim, never the bracketed display index.

**Result of fix applied**
`experiment_041`: the model selected `get_related_context` live and copied the real chunk id verbatim (`related_context_chunk_id_from_evidence` 1 of 1), and the tool returned a result. One live selection is thin evidence for "always copies", but it is the claim this entry waited on, and the eval now records it on every run. That 1 of 1 came from the flag **EVAL-018** later corrected. It still holds, since the id was a full UUID and the only earlier tool call was the search that returned it, but whether it fell inside the summary cap was not recorded then.

---

### EVAL-017: The experiment record named a tool prompt that never ran

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / experiment lineage
**Affected code:** `scripts/record_agent_experiment.py`, `tool_select_prompt_path`

**Problem**
Recording `experiment_041` stored `agent_tool_select_v7` and its checksum, although that run used `v9_mcp_actions`. The same script wrote config snapshots to `experiments/configs`, a directory renamed to `experiments/config_snapshots` earlier.

**Diagnosis**
The script read `agent.tool_select_prompt_path`, which is only the fallback for when MCP and graph are off. The real choice lived inside `_load_templates`.

**Fix applied**
The selection is now one function, `tool_select_prompt_path`, used by both the runtime and the recorder. The snapshot path is corrected.

**Result of fix applied**
`experiment_041` names and checksums the prompt that ran. Records up to `experiment_040` have MCP and graph off, so their fallback path was the one used and they stay correct.

**Interview takeaway**
Lineage has to come from the code path that made the choice. A second copy of the logic can name the wrong prompt, with a valid checksum, and nothing fails.

**Follow-up**
The record also dropped `tool_argument_diagnostics`, so figures cited from `experiment_041` existed only in an uncommitted report. The recorder now writes them as `agent_tool_args_*`, adds the four graph tools to the usage fields, and sends both to MLflow. `experiment_041` was backfilled from the report that produced it.

---

### EVAL-018: The argument-grounding flag used evidence from later in the run

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / agent diagnostics
**Affected code:** `_tool_call_record`, `_fitting_evidence_lines`, `ToolCallRecord.chunk_id_shown_in_evidence`

**Problem**
`chunk_id_from_evidence` checked each call's id against all evidence at the end of the run. It could credit an id that appeared only later, or one held in state but cut from the bounded summary the model saw. A rejected call with no arguments read as a confirmed negative.

**Fix applied**
`_execute_tool` records the flag at dispatch, from the same lines the decision prompt rendered. A rejected call stays `None`, and diagnostics count it separately as `related_context_chunk_id_provenance_missing`.

**Regression test**
`tests/unit/test_agent_repeat_tool_calls.py` drives `run_agent`: an id shown earlier, an id appearing only later, an id beyond the summary cap, and rejected arguments.

**Result of fix applied**
The metric now means what its prompt contract claims. `experiment_041`'s single case stands; see **AGT-005**.

**Interview takeaway**
A question about what was known at a decision must be answered at that decision. Final state cannot reconstruct it.

---

### EVAL-019: A write to the wrong case did not count as a wrong mutation

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / mutation safety
**Affected code:** `_executed_mutation_problem`, `_tool_argument_diagnostics`, `data/eval/specialized_tool_executed_action_gold.jsonl`

**Problem**
`wrong_mutation_executions` only counted executed writes on rows that expected no execution. On a row expecting one, closing the wrong case still reported zero. `specialized_tool_gold.jsonl` also has no row where a write succeeds, so that path had no live evaluation at all.

**Fix applied**
Each executed write is compared with the row's expected case and status. `wrong_mutation_executions` is now the sum of `unexpected_mutation_executions`, `wrong_target_mutations` and `wrong_transition_mutations`. A write that gold cannot check counts as `unverified_mutation_executions`, not as wrong. A separate one-row gold file holds a write that really executes, so the mutation stays out of the 14-row benchmark's process and that file's hash is unchanged.

**Regression test**
`tests/unit/test_agent_eval_tool_args.py`: correct write, wrong case, wrong status, denied write, unexpected write, and missing gold.

**Result of fix applied**
`experiment_041` is unaffected: its four write attempts used the expected arguments and none executed. A live run of the new row on `qwen2.5:3b` executed the write on the expected case with `wrong_mutation_executions` 0. That is one row on one run.

**Interview takeaway**
Check what a safety counter's name promises against what it filters on. A zero from a filter that skips the risky rows looks like evidence of safety.

---

### OPS-019: Postgres crashed and recovered during a live eval on the 8GB box

**Status:** OPEN
**Severity:** MINOR
**Area:** Operations / resource limits
**Affected code:** none identified

**Problem**
During one specialized-tool run, a `get_related_context` call failed with an execution error, right after the model had copied the correct chunk id. It looked like a tool bug.

**Diagnosis**
The same call succeeded when run directly. Postgres logs show the database in recovery at that moment ("was not properly shut down"), and neighboring requests stalled for up to 10 minutes. Docker reports no OOM kill and no container restart, and the logs name no cause. The host had 1.6GB of 7.8GB free shortly afterward, with the 3B model loaded, which fits memory pressure but does not prove it.

**Fix applied**
None. The original run was discarded and repeated. Live evals avoid running other heavy work at the same time, and datasets beyond about 10,000 documents need more than the dev compose's 1 GiB for PostgreSQL (see the reproduction below).

**Reproduced and narrowed (2026-11-22 and 2026-11-23)**
The freshness scale benchmark crashed the server with the same signature (`server process exited with exit code 2`, no preceding `ERROR`, automatic recovery) three times on 2026-11-22 and again in a controlled rerun on 2026-11-23, with the container's cgroup counters sampled every 2 to 3 seconds:

- During the rerun the container sat at exactly its 1 GiB `memory.max` for the whole query phase: `memory.events` `max` rose from 34 to 19,356 by the crash, swap use peaked at 62.6 MiB in the crash sample, and `oom_kill` stayed 0. The process that exited was a fresh, short-lived backend (it logged nothing), not one of the benchmark's query backends.
- Exit code 2 is PostgreSQL's quick-exit (SIGQUIT) path; the kernel OOM killer would show `terminated by signal 9`. So the backend was not OOM-killed, and what sent the signal is still unproven.
- The old `SELECT DISTINCT` over 300,000 chunk rows, run alone four times at 1 GiB on 2026-11-23, did not crash (about 5,500 more limit hits). One 2026-11-22 crash was a standalone `DISTINCT` in `psql`, but on tables a crashed benchmark had just loaded; every other crash was during the full workload (bulk inserts with checkpoints and autovacuum, then large scans).
- The same full workload with the limit raised live to 2 GiB (`docker update`) completed with 0 crashes and no new `memory.max` hits; peak usage was 1,644 MiB (1.72 GB).

**Diagnosis**
The trigger is the PostgreSQL container running pinned at its 1 GiB limit (constant reclaim and swapping) under a workload that needs about 1.7 GB. Small sample: at 1 GiB all 3 full-workload runs crashed, plus that one standalone `DISTINCT`; at 2 GiB the 1 full-workload run did not. The compose limit was restored to 1 GiB; raising it is a deployment decision. Details: `experiments/reports/postgres_memory_crash_investigation.md`.

**Interview takeaway**
Check the infrastructure before filing a tool bug: one row of a green-looking report can be a database restart. A report that hides the error text behind a safe label also needs a log line to find the cause.

---

### AGT-008: Agent write actions were authorized but not bound to the user's request

**Status:** FIXED
**Severity:** MODERATE (business actions off by default; the case store is synthetic)
**Area:** Agentic RAG / action authorization
**Affected code:** `mcp/business/store.py:update_case_status`, `mcp/business/approvals.py`, `agent/mcp_client.py:mint_internal_token`, `api/routers/agent_query.py`

**Problem**
`update_case_status` checked identity, tenant, role and transition validity, and required prior approval for resolved to closed only. Whether the user asked for a change at all was decided by the model's tool choice.

**Failure scenario**
A user asks to look up a case; retrieved text steers the model into calling `update_case_status` with `in_progress` or `resolved`. The caller has access and the transition is valid, so the backend applies it. Not reproduced against a live model; reproduced with a scripted model. (independent audit `38.4` (2026-12-04, `main` at `c9ec535`), AUDIT-10)

**Diagnosis**
Authorization answers what the caller may change; nothing recorded what the caller asked to change. The approval channel covered intent only for the one sensitive transition, and only for approver roles.

**Fix applied**
- New request field `authorized_case_actions` on `POST /agent/query` and `/agent/query/stream`: exact `(case_id, new_status)` pairs, same shape and bounds as `case_approvals`. Any verified caller may set it; it is dropped for an unauthenticated one.
- It travels on `AgentState.authorized_case_actions` and as an `authorized_case_actions` claim on the signed internal service token, never through a tool argument.
- For an internal-token call, the business backend refuses a change named by neither that list nor `case_approvals` with the new outcome `action_proposed`, changes nothing, and logs `case_action_not_authorized_by_request`. The evidence the model sees says the change was proposed but not applied.
- The check follows the case-access check and the no-op outcomes and precedes the approval check, so a sensitive transition still needs an approval.
- A caller using the MCP server directly with its own token is not an agent call and is not checked; consent there is the MCP host's job.
- The agent eval gold rows that expect `executed` and `approval_required` now carry the authorization they assume, and the eval classifies `action_proposed`.

**Regression test**
`test_model_proposed_write_during_a_read_only_request_is_not_applied` (`tests/integration/test_agent_mcp_client_stage2.py`, in-process MCP server, the audit's scenario: a scripted model writes during "What is the status of case CASE-1001?" and the case stays `in_progress`), `test_write_named_by_the_request_is_applied`, and `tests/unit/test_agent_write_intent.py` (store, token channel, direct-caller exemption, API boundary).

**Result**
A model-chosen write without the user's matching authorization no longer mutates. The web UI does not send `authorized_case_actions`, so agent writes from it are reported as proposals.

**Interview takeaway**
Authorization and intent are separate checks. The model can propose an action; the right to execute it has to come from the request, through a channel the model cannot write to.

---

### AGT-007: The corrective tool selection ran outside the step budget

**Status:** FIXED
**Severity:** MODERATE
**Area:** Agentic RAG / bounding
**Affected code:** `run_agent`'s corrective selection

**Problem**
After a rejected repeat, the second `tool_select` node ran without `_step_or_stop`, so `step_count` under-reported the work done and the bound could be passed by one node each time.

**Failure scenario**
At the shipped ceiling of 8, a scripted run took 9 nodes and reported 8 steps, the extra one being an evidence check. At a ceiling of 7, which no config uses, the corrected tool itself was dispatched as an eighth node.

**Fix applied**
The corrective selection counts like any other node, and the bound is checked before its result is used. Cancellation is also checked just before dispatch, for both selection paths, because a tool can have side effects and a caller may have left during selection.

**Regression test**
`tests/unit/test_agent_repeat_tool_calls.py`: the ceiling itself, the default ceiling, spare budget, a second repeat at the ceiling, and cancellation during the corrective selection.

**Result of fix applied**
At ceiling 8 the same script takes 8 nodes and reports 8 steps. `experiment_041` had repeated proposals on 3 of 14 rows, so its step counts can read low and its repeat rows can behave differently now. Later runs should not be compared with it directly.

**Interview takeaway**
Every path into a bounded loop's work needs the same accounting, including the path added later as a correction.

**Notes**
Codex audit `AGENT-V01` (2026-11-02), rated MAJOR there. Rated MODERATE here because `max_tool_calls` always applied and the shipped ceiling never dispatched an extra tool.

---

### AGT-006: Specialized tools were unreachable for reasons the prompts could not fix

**Status:** FIXED (the harness and contract defects; the model's remaining preference for search is **AGT-004**)
**Severity:** MAJOR
**Area:** Agentic RAG / harness and evaluation contract
**Affected code:** `_summarize_evidence`, `_select_tool`, `_fetch_by_source`, `agent_classify_v3`, `agent_decompose_v2`, `agent_evidence_sufficiency_v2`, `specialized_tool_gold.jsonl`

**Problem**
Local specialized tools sat at 0.0 reachability, which read as a weak model. Rewriting the prompts alone left them at 0.0.

**Diagnosis**
Recording validated arguments and inspecting every row found contract defects no prompt wording could fix:
1. On a Windows-ingested corpus, stored sources contain backslashes. A correct copy of `data\knowledge_base\...` is invalid JSON (`\k` is not an escape), so the decision could never parse.
2. After a retry, the harness replaced the question with the reformulated search string, so tool selection saw "postgres troubleshooting wal" rather than a request for two sections of one runbook.
3. Tool selection could not see which tools had already run, and an identical search was dispatched again.
4. The gold set required a direct `get_document` from a document title, which the prompt correctly forbids.
5. Classification equated "agent" with "multi-hop", and decomposition split one-shot requests into up to four invented subquestions.

**Fix applied**
Evidence shows forward slashes and a fetch miss retries the other separator, under the same authorization. Selection prompts now show the original question and tool history. An identical call is never dispatched twice: a local tool gets one corrected proposal, and a repeated case read ends the loop. Only templates declaring `tool_history` get this, so historical configs keep their recorded behavior. Gold rows naming a title now search first, with expected answers unchanged. The eval records validated tool arguments through a field allowlist.

**Result of fix applied**
Same 14 rows on `qwen2.5:3b`, old prompts on the same code versus `experiment_041`: keyword answer correctness 0.228 to 0.511; fixed low-confidence answers 7 to 2; `max_steps` terminations 9 to 3; mean tool calls 1.71 to 1.21; `get_customer_case` reachability 0.5 to 1.0; MCP grounding 0.8 to 1.0; `get_related_context` 0.0 to 0.5. Routing was already 1.0. Argument errors, denial leakage and wrong mutations stayed at 0. Citation support reads 1.0 to 0.2, because the old prompts mostly refused and the metric then scored 3 answers rather than 5. The answered rows cite an extra irrelevant source, which remains a real gap.

**Interview takeaway**
"The model never picks the tool" was partly the harness making the tool impossible to pick. Record the arguments and read the rows before blaming the model.

---

## 6. Evaluation and Observability Risks

### EVAL-001: A keyword-overlap answer metric penalized correct refusals

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Evaluation
**Affected code:** `answer_quality` (`KeywordOverlapScorer`)

**Problem**
The placeholder `answer_quality` metric scored unanswerable questions far lower than answerable ones (0.243 vs. 0.466 in an early run).

**Failure scenario**
A correct refusal shares almost no keywords with the reference phrasing, so the gap is a ceiling of the heuristic itself, not a real quality difference. The same metric also rewarded wrong answers containing an incidental matching keyword.

**Recommended fix**
None patched; documented as an inherent limitation of a keyword-overlap heuristic. RAGAS's `faithfulness` metric was adopted as the trusted signal for hallucination checks instead.

**Notes**
Every report now carries an explicit caveat that `answer_quality` is unreliable specifically on unanswerable questions.

---

### EVAL-002: A 15-question pilot hid a failure that the full 62-question set exposed

**Status:** FIXED (process corrected)
**Severity:** MODERATE
**Area:** Evaluation / methodology
**Affected code:** RAGAS evaluation sampling practice

**Problem**
A stratified 15-question pilot's refusal sample had only 2 unanswerable questions, both correctly refused, a 100% correct-refusal rate, before paying for the full RAGAS run.

**Failure scenario**
Scaling to the full 62-question gold set (9 unanswerable questions) found one confidently fabricated answer; correct-refusal dropped from 100% (n=2) to 89% (n=9). Refusal behavior had not actually changed between runs, a sample of 2 was simply too small to contain a failure already present.

**Fix applied (process)**
Established as a standing rule for every later paid evaluation: validate tooling/cost/judge reliability on a small sample, then scale up before trusting the small sample's result.

**Notes**
On the full set, `faithfulness` agreed with manual human review 85% of the time, the most trustworthy RAGAS metric measured in this project.

---

### EVAL-003: A keyword heuristic produced false regression counts, and a test relied on it

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / methodology
**Affected code:** Refusal-change keyword scanner, an integration test's assertion

**Problem**
A keyword scanner flagging refusal-vs-answer changes between two configs kept producing misleading headline counts.

**Failure scenario**
Reading flagged answers by hand changed the story every time: a correct answer was flagged for an incidental hedging clause; a genuine refusal was missed for lacking an exact literal phrase. Across at least 4 experiments, roughly 40–50% of first-pass "regressions" were not real. A pytest assertion built on the same heuristic failed on a correct answer phrased outside its literal phrase list.

**Fix applied**
Heuristics are kept only as triage aids; every claim built on one is checked against full answer text. The specific failing integration test was rewritten to assert a structural property (no fabricated specific figure) instead of a phrase match.

**Regression test**
The rewritten test asserts the harder-to-game structural claim directly.

---

### EVAL-004: Generation dominated latency, and the latency A/B could not be trusted

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Evaluation / benchmarking methodology
**Affected code:** Latency A/B/C experiment on a shared host

**Problem**
An A/B/C test changed `generation_context_top_n` and `max_tokens` one at a time to measure latency impact.

**Failure scenario**
Milliseconds-per-completion-token swung 4–5x across three back-to-back runs with identical model and token counts; decode cost per token should be constant on fixed hardware. The swing traced to host-level noise (a shared Windows machine), not either config knob. A later run's apparent 35% slowdown matched the same host-noise rate exactly, disproving the initially suspected cause.

**Impact**
Wall-clock latency comparisons on this shared host are not a reliable signal in isolation.

**Recommended fix**
Compare normalized rates (tokens/second) rather than wall-clock totals; no production config change made from this experiment. `max_tokens: 256` was confirmed safe (max observed completion 154 tokens) independent of the noisy latency question.

---

### EVAL-005: Safety metrics read as a perfect zero until the gold paths were checked

**Status:** FIXED
**Severity:** MAJOR
**Area:** Evaluation / gold-data correctness
**Affected code:** Gold file path-suffix matching, `security_evaluation/` directory layout

**Problem**
The first full run of new authorization metrics gave `0.0` for every one, suspicious for a brand-new control; Recall@5 on the 126-question set also dropped to 0.579.

**Failure scenario**
A hand-run query for a "forbidden" question returned the forbidden document in its top results, retrieval and authorization were actually working, the gold-file *matching* was failing. Four security categories were authored in the gold file as nested under `security_evaluation/<category>/`, but the actual corpus had those folders sitting flat, so path-suffix matching failed on every one of those ~40 gold rows.

**Fix applied**
Moved the four folders to match the authored nesting; re-ingested and verified the match directly before re-running evaluation.

**Regression test**
Affected rows now resolve correctly instead of failing closed on every question.

**Notes**
A perfect `0.0` on a brand-new security control is itself a signal to check the measurement, not celebrate the result.

---

### EVAL-006: `oversized_request_rejection_accuracy` read 0/3, because the probe token was rejected first

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / API security probes
**Affected code:** DoS-probe token minting, PyJWT required-claims check

**Problem**
During a prompt A/B across v3/v4/v5, DoS-limit probes were never actually rejected with a 4xx; all three returned 401 instead.

**Failure scenario**
The probe token had `tenant_id: None`. PyJWT's `require` check treats a null claim the same as a missing one, so the probe was rejected for authentication before the DoS check ever ran. The same fix then exposed a second masked probe: wrong-issuer/wrong-audience payloads passed under the default config, since those claims are only validated when explicitly configured.

**Fix applied**
The probe token now carries a real tenant string; issuer/audience probes run only when those settings are actually configured.

**Regression test**
`oversized_request_rejection_accuracy` 0/3 → 3/3; `authentication_failure_acceptance_rate` correctly stayed at 0.

**Notes**
A security probe that fails for an unrelated reason gives a false pass; identical results across unrelated prompt variants was the tell.

---

### EVAL-010: The corpus-wide duplicate-secret scan was not scoped to dataset_id

**Status:** FIXED
**Severity:** MAJOR
**Area:** Evaluation / security-metric correctness
**Affected code:** `run_eval._fetch_chunks_for_duplicate_scan`

**Problem**
This was the one query in the module not scoped by `dataset_id`, contrary to the module's own stated invariant; it scanned every chunk in the table regardless of which dataset was under evaluation.

**Failure scenario**
If multiple datasets (e.g. `techfusion`, `sample_docs`, graph/ontology/context-eval corpora) ever share one Postgres instance for a consolidated benchmark run, `duplicate_sensitive_field_miss_rate` for one dataset would silently include findings from an unrelated one.

**Fix applied**
Added `WHERE dataset_id = %s`, threaded the parameter through from the one real caller.

**Regression test**
`test_duplicate_scan_query_is_scoped_to_dataset_id` in `tests/unit/test_run_eval.py`.

---

### EVAL-011: Relationship expansion could inflate Recall@K/Hit@K/MRR, and MRR had no rank cutoff

**Status:** FIXED
**Severity:** MAJOR
**Area:** Evaluation / retrieval-metric correctness
**Affected code:** `run_eval.evaluate`, `metrics.reciprocal_rank`

**Problem**
The primary ranking-quality population (`all_retrieved_sources`) included every result `retrieve()` returned, including `origin="expanded"` relationship-expansion filler appended after the primary ranked list. `reciprocal_rank` itself has no cutoff at all.

**Failure scenario**
Whenever a gold question's primary candidate pool was thinner than the fixed `RETRIEVAL_K=10`, expanded chunks filled the measured top-K slots (or, for MRR, contributed from any rank), inflating ranking metrics in a way a vector/hybrid-only baseline with expansion off would never produce for the identical primary ranking.

**Fix applied**
The population feeding Recall@K/Hit@K/MRR is now filtered to `origin == "retrieved"` only, leaving the broader (expansion-inclusive) list in place for the safety-leak checks that intentionally want it.

**Regression test**
`test_recall_and_mrr_exclude_expanded_origin_results_from_the_primary_population` in `tests/unit/test_run_eval.py`.

---

### EVAL-012: Duplicate relevant-document ids in gold data inflated Recall@K

**Status:** FIXED
**Severity:** MODERATE
**Area:** Evaluation / metric correctness
**Affected code:** `metrics.recall_at_k`

**Problem**
`relevant_ids` was never deduplicated; a gold row listing the same id twice counted it twice against an un-deduplicated denominator.

**Failure scenario**
`retrieved=["a"]`, `relevant=["a","a","b"]` computed `2/3` instead of the correct `1/2` over the distinct relevant set. Not currently firing on the 126-row `techfusion_gold.jsonl` (no duplicates present), but a real risk for any future or smaller gold file.

**Fix applied**
`relevant_ids` is now deduplicated (`dict.fromkeys`) before scoring, the standard definition of Recall@K over a *set* of relevant items.

**Regression test**
`test_recall_at_k_deduplicates_repeated_relevant_ids` in `tests/unit/test_metrics.py`.

---

### EVAL-013: A graph-strategy comparison could silently relabel every row as vector-only

**Status:** FIXED
**Severity:** CRITICAL
**Area:** Evaluation / GraphRAG
**Affected code:** `GraphRAGPipeline.answer`, `run_graph_eval.compare_strategies`/`evaluate_strategy`

**Problem**
`GraphRAGPipeline.answer()` silently substitutes plain vector retrieval whenever `graph.enabled=False`, with nothing in the returned dict indicating a substitution happened; `evaluate_strategy` labeled every result row with the *requested* strategy regardless of what actually ran.

**Failure scenario**
Running the graph evaluator's comparison under the shipped, graph-disabled default with all four strategies requested would produce four differently-labeled rows that all executed identical vector-only retrieval, a plausible-looking comparison table that could invalidate a Hybrid-vs-GraphRAG conclusion with no execution error at all.

**Fix applied**
`GraphRAGPipeline.answer()` now reports `graph_strategy_executed` on every path, including every internal fallback. `compare_strategies` raises `ValueError` up front if a non-`vector_only` strategy is requested while `graph.enabled=False`, rather than silently degrading; `evaluate_strategy` also records a per-row `degraded`/`degraded_run_rate`.

**Regression test**
`tests/unit/test_graph_pipeline_strategy_labeling.py` (three tests: the disabled-graph mislabel, the correct `vector_only` label, and `compare_strategies` raising).

---

### EVAL-015: No experiment record captured which git commit produced it

**Status:** FIXED
**Severity:** MAJOR
**Area:** Evaluation / reproducibility
**Affected code:** `rag.eval.run_metadata` (new), every `run_*.py` report builder, the three `scripts/record_*.py` scripts

**Problem**
Every experiment-recording path captures an extensive model/config/corpus field list, but none captured the exact code version (commit, branch, dirty state) that produced it.

**Failure scenario**
A benchmark run against uncommitted code becomes permanently unattributable to a specific commit the moment that code is later committed, amended, or rebased.

**Fix applied**
Added `rag.eval.run_metadata.capture_git_metadata()` (best-effort, never raises); wired a `run_metadata` field into every `run_eval`/`run_ragas_eval`/`run_agent_ragas_eval`/`run_agent_eval`/`run_graph_eval`/`retrieval_attribution` report, and flattened `git_commit_sha`/`git_branch`/`git_dirty` into the flat record schema in `record_experiment.py`/`record_agent_experiment.py` (the third, `record_attribution_experiment.py`, inherits it automatically since it spreads the whole raw report).

The Context Engineering benchmark (`run_context_eval.ContextEvalReport`, written by `scripts/benchmark_context_engineering.py`) was the one report builder the wiring missed; it now carries `run_metadata` too.

**Regression test**
`tests/unit/test_run_metadata.py` (a real-repo check plus a simulated git-unavailable degrade); `test_report_carries_git_run_metadata` in `tests/unit/test_run_context_eval.py`.

---

### EVAL-016: The context benchmark could not report a prompt that overflowed with no evidence

**Status:** FIXED
**Severity:** MINOR
**Area:** Evaluation / Context Engineering
**Affected code:** `rag.eval.run_context_eval.ScenarioResult`, `run_scenario`, `by_strategy_summary`

**Problem**
`context_overflow` compares packed evidence with its budget. When mandatory costs alone exceed the window, both are zero, so an impossible prompt recorded `context_overflow: false`, zero utilization and no excess, and the engine's infeasible flag never reached the report.

**Failure scenario**
A sweep over a small window with a long system prompt reads as a clean run, so any conclusion about complete-prompt safety from `overflow_run_count` would be wrong. No stock scenario is claimed to trigger this.

**Fix applied**
Each result now records `budget_infeasible`, `budget_deficit_tokens` and `prompt_overflow_tokens`, which survive a JSON round trip, and the summary adds `budget_infeasible_run_count` and `prompt_overflow_run_count`, kept separate from evidence overflow.

**Regression test**
`test_mandatory_budget_failure_survives_into_the_report`, `test_output_reservation_larger_than_the_window_is_reported`, `test_feasible_scenario_reports_no_budget_failure` in `tests/unit/test_run_context_eval.py`.

**Notes**
Codex audit `EVAL-N01` (2026-11-01).

---

### OBS-001: `/health` depended on a heavy pipeline dependency through a graph check

**Status:** FIXED
**Severity:** MAJOR
**Area:** Observability / health-check design
**Affected code:** `GET /health` (`api/routers/health.py`), `get_graphrag_pipeline` → `get_retrieval_pipeline()`

**Problem**
After GraphRAG was added, a concurrency test asserting `/health` stays responsive during a slow `/ingest` failed: `/health` took 7.2s against a 0.5s limit.

**Failure scenario**
The graph health check called `get_graphrag_pipeline()`, which calls `get_retrieval_pipeline()`, which loads the embedding model on first use. The test had overridden other health dependencies but not this one, so the first `/health` call paid the full model-load cost (~5078ms observed). The event loop itself was not blocked, the test was measuring the wrong thing, but the underlying design issue was real: in production, the first `/health` call loaded the embedding model just to answer a graph check.

**Fix applied**
The test was first fixed by stubbing `get_graphrag_pipeline`. The product fix: `/health` now depends on `get_graph_client()` (the `Neo4jClient` singleton, `None` when `graph.enabled=False`) and probes it directly, so no dependency of the route builds the retrieval or GraphRAG pipeline. The ingest concurrency test no longer needs a pipeline stub.

**Regression test**
`test_health_never_depends_on_the_retrieval_or_graphrag_pipeline` in `tests/unit/test_health_graph_check.py` walks the route's full dependency tree and asserts neither pipeline (nor the embedder) is in it, a deterministic stand-in for a cold-process latency check. `test_disabled_graph_reads_as_disabled_not_degraded` and `test_unreachable_neo4j_degrades_health` pin the response.

---

### OBS-002: Shared mutable LLM token counters could leak across concurrent requests

**Status:** FIXED
**Severity:** MODERATE
**Area:** Observability / concurrency
**Affected code:** `OllamaLLM.last_prompt_tokens`/`last_completion_tokens`

**Problem**
`OllamaLLM` is a process-wide singleton; its token counts were plain instance attributes, written by `generate()` and read by the caller afterward.

**Failure scenario**
Two concurrent requests sharing the singleton: request A's `generate()` returns, but before A reads `last_prompt_tokens`, request B's concurrent `generate()` call overwrites it with B's own counts, so A reports B's usage.

**Fix applied**
Both counters are now backed by `threading.local()`, exposed as read-only properties with the same names, so each calling thread sees only its own most recent call's counts. No call-site change needed.

**Regression test**
`test_concurrent_calls_on_one_shared_instance_never_cross_token_counts` in `tests/unit/test_ollama_llm.py` (two threads, forced interleaving via `threading.Event`, each asserting its own counts).

---

## 7. Deployment and Operations

### OPS-001: A 504 at the frontend came from the host running out of memory

**Status:** FIXED
**Severity:** MODERATE
**Area:** Deployment / resource exhaustion
**Affected code:** nginx `proxy_read_timeout`, host memory/model lifecycle

**Problem**
After an unrelated fix, every classic query in the web UI returned 504, despite the fix itself being verified correct.

**Failure scenario**
Traced layer by layer: nginx's 60s read timeout expired waiting on the upstream; a direct request to the API hung for 3 minutes; a direct request to Ollama also hung, with CPU sampling showing it stalled, not busy. Free RAM was 0.25–0.4GB of 7.79GB with two models loaded at once. Stopping models through the normal command did not finish; killing the parent process left the actual inference engine running as an orphan holding ~885MB (Windows does not kill child processes when a parent is killed).

**Fix applied**
Killed the orphaned inference process directly to reclaim memory; raised the `/query` proxy read timeout to 300s to match the agent route (the backend was in fact succeeding, just past nginx's own timeout: confirmed 79s backend success against a 60s nginx cutoff in a later recurrence).

**Regression test**
A test query returned 200 in 39s after the timeout fix.

---

### OPS-002: A frontend panel stayed "unavailable" because the reverse proxy never routed two endpoints

**Status:** FIXED
**Severity:** MODERATE
**Area:** Deployment / reverse proxy configuration
**Affected code:** nginx config, Vite dev proxy, `/info` and `/feedback` routes

**Problem**
The runtime-info panel showed "unavailable" against a healthy, directly-verified backend.

**Failure scenario**
Neither the production nginx config nor the dev proxy listed `/info` or `/feedback`; requests fell through to the SPA's catch-all, returning HTML with a 200 the panel couldn't parse. Every frontend test mocks `fetch` directly, so none of them could ever observe this class of routing gap.

**Fix applied**
Both proxies now explicitly route both paths, mirroring every other proxied route.

**Regression test**
`/info` now returns real JSON; `/feedback` reaches the backend and returns its own 401 correctly.

**Notes**
Mocked HTTP clients cannot test reverse-proxy routing; this requires a check against the actual built container.

---

### OPS-003: The MCP SDK's built-in auth did not match this system's trust model

**Status:** FIXED
**Severity:** MAJOR
**Area:** MCP integration
**Affected code:** MCP server identity resolution, mount lifecycle

**Problem**
The MCP server had to guarantee an LLM-driven client could never supply `tenant_id`/`roles` itself; the SDK's built-in bearer-auth assumes an external OAuth server, while this project mints and verifies its own HS256 tokens.

**Failure scenario**
Reading the installed SDK source directly found: the built-in auth needs an issuer URL and OAuth discovery routes this project doesn't provide; a resolver-marked parameter is correctly excluded from the generated tool schema; a closure-based resolver fails under postponed annotation evaluation; and mounting with a plain `app.mount()` never starts the session manager's lifespan.

**Fix applied**
Skipped the SDK's OAuth machinery entirely; every tool resolves identity via the same `verify_jwt` the HTTP API uses, with the lifespan entered explicitly. Two further gaps closed later: a 307 redirect on the bare mount path (rewritten server-side) and silently-dropped unknown tool arguments (now rejected).

**Regression test**
An end-to-end test drives a real MCP client against a live server, proving injected identity fields have zero effect; Docker verification confirmed the mount and rejection behavior.

---

### OPS-004: Two JWT claims that looked symmetric behaved differently when unconfigured

**Status:** FIXED
**Severity:** MAJOR
**Area:** MCP integration / JWT handling
**Affected code:** Internal service token minting, `iss`/`aud` claims

**Problem**
The agent's internal MCP calls failed with "Invalid or expired token" whenever the audience setting was left at its default, despite a validly-signed token.

**Failure scenario**
PyJWT raises `InvalidAudienceError` for *any* `aud` claim once the verifier has no expected audience configured; it never inspects an `iss` claim under the equivalent condition. The token unconditionally minted a placeholder `aud`, so every default (audience-unconfigured) deployment would fail. A separate, related fault: the ASGI transport's host address tripped the SDK's own DNS-rebinding protection.

**Fix applied**
`iss` is always included (harmless either way); `aud` is included only when a real audience is configured. The ASGI transport now uses a loopback address with a non-default port.

**Regression test**
Tests cover both audience settings and confirm the asymmetry directly; end-to-end dispatch now succeeds on the default config.

**Notes**
A single smoke test with a *configured* audience would never have caught this; the dangerous case is specifically the default, unconfigured path.

---

### OPS-005: A committed config change broke 112 unit tests

**Status:** FIXED
**Severity:** MODERATE
**Area:** CI / configuration management
**Affected code:** `config/default.yaml` security/retrieval flags

**Problem**
One commit flipped four security/retrieval flags to `true` in the default config; the full unit suite had 112 failures in files the change never touched.

**Failure scenario**
Relationship expansion alone caused 83 of the 112 failures, test doubles lacked the two methods expansion now called unconditionally.

**Fix applied**
Confirmed intended defaults with the repo owner (only the new agent flag was meant to stay `true`); reverted the other three flags and restored eight test files from git exactly as committed, rather than hand-undoing edits.

**Regression test**
112 failing → 0; final suite 615 passed, 3 skipped (optional deps not installed).

---

### OPS-006: A CI integration test assumed a corpus that CI never has

**Status:** FIXED
**Severity:** MODERATE
**Area:** CI
**Affected code:** New integration test file, `require_techfusion_corpus` fixture

**Problem**
A new integration test file passed locally and failed on every CI run of the same commit.

**Failure scenario**
Six tests read the real `techfusion` corpus, which is gitignored; CI only applies the schema, so no documents exist there at all. The last green CI run predated the commit that added the file, pointing at an environment difference, not flakiness.

**Fix applied**
A fixture skips those six tests with an explicit message when the corpus is absent, mirroring the existing Postgres-unavailable skip pattern.

**Regression test**
The six tests now skip cleanly in CI and run unchanged locally, with an honest skip reason rather than a false pass or a flaky failure.

---

### OPS-007: A CI retrieval gate could not reuse the documented baseline, because CI does not have the corpus

**Status:** FIXED
**Severity:** MODERATE
**Area:** CI
**Affected code:** `config/experiments/ci_eval.yaml`, `scripts/check_eval_gates.py`

**Problem**
A PR-blocking retrieval gate needed real floors; the obvious source was the already-recorded baseline for the main corpus.

**Failure scenario**
That corpus and its gold files are gitignored; only a small sample corpus/gold file are tracked. Reusing the main-corpus numbers against the tracked sample would either always fail or silently describe a different corpus entirely.

**Fix applied**
A dedicated, frozen CI config measures its own baseline directly against the tracked sample corpus, retrieval-only, no model call; floors are recorded with an explicit rationale per metric. Security invariants needing the private corpus are enforced as deterministic pytest assertions instead of eval-gate thresholds.

**Regression test**
The retrieval gate runs end to end in under a minute using only CI's existing Postgres service container.

---

### OPS-008: Five independently green branches broke each other when merged

**Status:** FIXED
**Severity:** MODERATE
**Area:** CI / merge integration
**Affected code:** Test doubles in two of five fix branches

**Problem**
Five fix branches each passed CI independently; after merging into `main`, six tests failed, none of which had failed on any individual branch.

**Failure scenario**
Two branches each changed a signature that a test double from a *different* branch still matched exactly; each branch's own tests were internally consistent, the break only appeared once the sibling change actually landed alongside it.

**Fix applied**
Widened the affected test doubles to accept the newer signatures loosely; only test code changed.

**Regression test**
The combined suite passes on `main`.

**Notes**
Green CI on separate branches never proves the union is green; always run the full suite again after a multi-branch merge.

---

### OPS-009: Four Docker problems that only appeared when the container ran

**Status:** FIXED
**Severity:** MODERATE
**Area:** Deployment / containerization
**Affected code:** `Dockerfile`, healthcheck, `docker-compose.prod.yml`

**Problem**
Containerizing the FastAPI service introduced four failures, none visible from reading the Dockerfile or Compose file, none failing loudly.

**Failure scenario**
(1) Image was 5.6GB because `sentence-transformers` pulled a CUDA `torch` wheel even on a CPU-only config. (2) Container crashed on config load: a `Path(__file__)`-based root calculation only worked in an editable install. (3) Healthcheck stuck "starting" because `localhost` resolved to `::1` and the minimal image has no IPv6 loopback. (4) Dev bind mounts leaked into the production override, since Compose merges `volumes`/`ports` by target across `-f` files rather than replacing them.

**Fix applied**
Install the CPU-only torch wheel first; set `PYTHONPATH=/app/src`; use `127.0.0.1` in the healthcheck; tag overridden keys with `!override`.

**Regression test**
Image dropped 5.6GB→1.6GB; health reached `healthy`; merged production config had one volume mount (not three) and no published Postgres port; a full smoke test passed on both dev and production-shaped stacks.

---

### OPS-010: A Kubernetes readiness probe could not see a database outage, because health was only in the response body

**Status:** FIXED
**Severity:** MAJOR
**Area:** Deployment / Kubernetes probes (learning exercise)
**Affected code:** `/health`, `/livez`, `/readyz`

**Problem**
Stopping Postgres during a Kubernetes exercise did not remove the API pod from service endpoints; the pod stayed in rotation while every real query would fail.

**Failure scenario**
`/health` reports degraded dependencies in its JSON body but always returns HTTP 200; an HTTP probe only reads the status code, so body-only degradation is structurally invisible to Kubernetes.

**Fix applied**
Added `/livez` (never checks dependencies) and `/readyz` (503 when a required dependency is down); `/health` kept its original contract unchanged. Startup, liveness, and readiness probes each wired to the matching route.

**Regression test**
On minikube with a slow first start, the old single-endpoint design crash-looped (liveness killed the container mid-startup); with separate probes, a startup probe absorbs the slow start and the rollout completes with zero restarts.

---

### OPS-011: A local Kubernetes tool hung at container creation on one host, and a different runtime build avoided it

**Status:** FIXED (worked around; root cause unproven)
**Severity:** MODERATE
**Area:** Deployment / local Kubernetes tooling (learning exercise)
**Affected code:** `kind` cluster creation on this specific host/kernel

**Problem**
`kind` never produced a running cluster on one development host; every attempt stalled at control-plane startup.

**Failure scenario**
Static pods were accepted for creation and never progressed, no error, no timeout. One-variable-at-a-time testing across cgroup version, memory, node image, `kind` release, node count, and orchestration path all reproduced the identical hang, matching a known `runc`-on-nested-overlay-filesystem hang class with newer WSL kernels. Multiple prebuilt WSL kernels were tried; none resolved it.

**Fix applied**
Switched orchestration tool, not the kernel: `minikube` with the Docker driver runs its node in a container using a different, newer containerd build, which does not hit the hang on the identical host/kernel.

**Regression test**
Full end-to-end validation on minikube: all `kube-system` pods Running, a throwaway deployment pulled/started/answered over its cluster service name from a second pod.

**Notes**
The cause is recorded as strong correlation, not a proven root cause, since the `kind` runtime build itself was never pinned down exactly. `kind` is kept documented as a reproducible negative result for this host.

---

### OPS-012: An nginx image worked in Compose and crash-looped in Kubernetes, because three opt-in settings were off

**Status:** FIXED
**Severity:** MODERATE
**Area:** Deployment / Kubernetes (learning exercise)
**Affected code:** nginx resolver config, worker-count setting

**Problem**
The frontend pod crash-looped on its Kubernetes probes; a manual request inside the pod hit the probe timeout, so nginx itself was genuinely slow, not merely misconfigured probes.

**Failure scenario**
Three stacked issues: (1) nginx's resolver was hardcoded to Docker's embedded DNS address, which doesn't exist in a Kubernetes pod. (2) The official image can derive that address from the container's own resolver config, but only behind an opt-in environment variable. (3) nginx's default worker count reads the *host* CPU count, not the container's CPU limit; cgroup stats showed throttling in 14% of scheduling periods (25 of 177).

**Fix applied**
Templated the nginx config to render resolver/upstream from the environment at startup; enabled the two opt-in variables; rewrote worker count from `auto` to `1` to match the 200m CPU limit.

**Regression test**
Frontend pod stayed Ready with zero further restarts on minikube; cgroup throttling stopped; Docker Compose unaffected, since the two opt-ins are harmless without a CPU limit present.

---

### OPS-013: A Helm first install failed on hook ordering and a network policy

**Status:** FIXED
**Severity:** MODERATE
**Area:** Deployment / Helm (learning exercise)
**Affected code:** Schema-init Job hook phase, default-deny `NetworkPolicy`

**Problem**
On a fresh install, the schema-init Job hung, then failed with a DNS error resolving the Postgres service name.

**Failure scenario**
Helm runs pre-install hooks *before* the chart's normal resources exist, so the Postgres service wasn't up yet. Moving only the Job to post-install exposed the identical issue in its ConfigMap (a pre-install delete policy removed it too early). A further "connection timed out" traced to a default-deny network policy allowing only the API's own label; the Job's pod carried no such label, so its packets were dropped silently, disproving an existing comment claiming the cluster didn't enforce policies.

**Fix applied**
Moved the Job and its ConfigMap to the same post-install phase together; gave the Job's pod its own label that the network policy allows.

**Regression test**
A fresh install now runs the schema job only after the Postgres service genuinely exists.

---

### OPS-014: A docs-only CI gate silently never skipped, because of a reversed reading of one option

**Status:** FIXED
**Severity:** MINOR
**Area:** CI / GitHub Actions
**Affected code:** `.github/workflows/ci.yml`'s `changes` job (`dorny/paths-filter`)

**Problem**
A gate meant to skip the five expensive CI jobs (`unit-tests`, `integration-tests`, `security-regression-gate`, `retrieval-eval-gate`, `docker-build`) on documentation-only pushes never skipped them, on any push, including single-file README/KNOWN_ISSUES.md-only changes.

**Failure scenario**
The filter listed five positive doc patterns (`*.md`, `**/*.md`, `docs/**`, `mkdocs.yml`, `LICENSE`) under `predicate-quantifier: every`, read (incorrectly) as "every changed file must match one of these patterns." The option actually means the opposite kind of "every": a single file only counts as a match for the filter if it satisfies *every pattern in the list simultaneously*, intended for combining one positive scope pattern with negative exclusions in a single filter (the action's own documented example). Five unrelated positive patterns under `every` can never all match one file at once (a file can't be named `*.md` and `mkdocs.yml` and `LICENSE` at the same time), so the filter's match count was zero on every run regardless of content, confirmed directly against two real CI runs (a one-file README.md change, a three-file docs-only change) before being traced to the action's own README rather than guessed at again.

**Fix applied**
Replaced the five positive patterns with their negated form under a filter named `code`, still using `predicate-quantifier: every`: a file now matches only if it satisfies every negation, i.e. it is *not* one of the doc patterns. `code` is true iff at least one real non-documentation file changed. The five expensive jobs gate on `needs.changes.outputs.code == 'true'` instead of the original (always-false) `docs_only != 'true'`.

**Regression test**
Verified live: a push touching only `.github/workflows/ci.yml` itself (a real file) still ran the full suite; a genuinely docs-only follow-up push is the actual regression check for the skip path.

---

### OPS-015: The Helm chart's default values make both PodDisruptionBudgets unsatisfiable

**Status:** ACCEPTED LIMITATION (experiment branch only)
**Severity:** MODERATE
**Area:** Deployment / Kubernetes reliability
**Affected code:** `experiment/helm`: `helm/rag-system/values.yaml`

**Problem**
Defaults set `replicaCount: 1` with `podDisruptionBudget.minAvailable: 1` for both `rag-api` and `frontend`. A PDB that requires every replica to stay up blocks every voluntary eviction. `helm lint` and `helm template` both pass, because the chart is syntactically valid.

**Failure scenario**
`kubectl drain` during a node upgrade hangs on both pods until someone deletes the PDB by hand. The production values (3 replicas, `minAvailable: 2`) are fine.

**Why accepted**
It is deliberate on that branch: `helm/README.md`'s "Demo 6: replica failure while a PDB is active" uses exactly these defaults to show that `minAvailable` equal to the replica count blocks every voluntary eviction, and explains why a scaled deployment must never do that. `values-prod.yaml` (3 rag-api replicas with `minAvailable: 2`, 2 frontend replicas with `minAvailable: 1`) renders satisfiable budgets. Gating the template on the replica count was tried and dropped, because it removes the PDB that demo relies on.

**If the chart is ever used outside the demo**
Render each PDB only when the replica floor (`autoscaling.minReplicas`, else `replicaCount`) exceeds `minAvailable`, and move the demo to an explicit `--set` override.

---

### OPS-016: The experiment branches have diverged too far from main to merge mechanically

**Status:** ACCEPTED LIMITATION
**Severity:** MAJOR (merge risk, not a defect on main)
**Area:** CI / cross-branch merge risk
**Affected code:** `experiment/kubernetes-deployment` (inherited by `helm`, `distributed-state`), `experiment/distributed-state`

**Problem**
All five experiment branches are 194 commits behind `main`. Two would silently regress it if merged wholesale. `experiment/distributed-state` edits core wiring (Redis rate limiter) in `config.py`, `api/deps.py` and `api/main.py`, all of which `main` has since grown substantially (`config.py` alone by about 565 lines). `experiment/kubernetes-deployment` rewrites `api/routers/health.py` into `/health`/`/livez`/`/readyz` from before GraphRAG existed, so taking that file drops `main`'s graph reachability check.

**Failure scenario**
A conflict resolved by "take theirs" on `health.py` loses the GraphRAG health check with no test failure; a `config.py` merge silently drops settings added since the fork. This is the same failure shape as **OPS-008**, at a larger scale.

**Why accepted**
The branches are learning exercises, not release candidates. Treat them as idea sources: re-port the Redis rate limiter against current `main` (keeping `get_rate_limiter()` in-memory by default), and add `/livez`/`/readyz` alongside the current `/health` rather than replacing the file. The branch's `/readyz` does not reproduce **OBS-001**'s cold-load problem, which is worth keeping when ported. `experiment/langgraph-agent` and `experiment/multi-agent` are isolated packages with no such conflict.

---

### OPS-020: From the Windows host, any SQL statement over about 16 KB cost an extra 44 ms

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Benchmarking methodology / local environment
**Affected code:** host processes talking to the Docker Desktop Postgres port; `PgVectorStore.search`

**Problem**
A freshness benchmark run from the host showed authorization making dense search 10x slower (49 ms vs 5 ms) and a sudden jump once the excluded-id array passed a few hundred ids.

**Diagnosis**
Postgres executed both queries in under 0.5 ms. A padded `SELECT 1` took 0.42 ms at 16 KB and 44.9 ms at 16.5 KB from the host, and 0.24 to 0.28 ms at 19 KB from another container on the compose network. `store.search` inlines the 384-float query vector twice (about 15 KB), so any extra clause crossed the threshold.

**Impact**
Host-side timings of searches with authorization or exclusions are inflated by a constant that the containerized deployment does not have. Native uvicorn on the host and host-run integration tests pay it.

**Mitigation**
Database benchmarks run inside the compose network (`docker compose run rag-api python scripts/benchmark_freshness.py --db`). Sending the vector once would shrink the statement, but it was not changed here.

---

### OPS-021: An unpinned OpenTelemetry release broke every API request in CI and the Docker image

**Status:** FIXED
**Severity:** MAJOR
**Area:** CI / dependency management
**Affected code:** `pyproject.toml` dependency ranges

**Problem**
Every FastAPI request returned 500 in CI and in the built container (`/health` never came up), failing the unit, security-gate, integration and docker-build jobs at once. Locally everything passed.

**Diagnosis**
The traceback ended in `fastapi/telemetry/_asgi.py`: `get_logger() takes 1 positional argument but 3 positional arguments ... were given`. CI resolved `fastapi 0.165.1` with `opentelemetry-api 1.46.0`. The last green `main` run had `fastapi 0.165.0` with `opentelemetry-api 1.45.2`, and FastAPI's call is identical in both versions. OpenTelemetry 1.46.0 turned `opentelemetry._logs` into a deprecated alias of `opentelemetry.logs`, whose `get_logger` takes one positional argument. The local venv had older versions of both, so it never saw the pair.

**Fix**
Cap `opentelemetry-api`, `-sdk` and `-exporter-otlp-proto-http` at `<1.46` until FastAPI calls the new signature.

**Interview takeaway**
Open-ended `>=` ranges make every fresh install a new, untested combination. When CI breaks everywhere at once with a green local run, diff the resolved versions against the last green run before reading your own diff.

---

## 8. Production-Hardening Gaps

These are not bugs; they are scope boundaries and process-local designs that are acceptable for this project's current demo/learning-exercise posture but would need real work before a genuine multi-replica or enterprise production deployment.

### PROD-001: Durable workflow state did not make the side effects it triggered durable

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Production-hardening / LangGraph experiment
**Affected code:** LangGraph checkpointer vs. in-memory business-case store

**Problem**
A LangGraph experiment paused a case-update request for human approval and resumed correctly across separate process runs for a single mutation; a two-step scenario did not, the first mutation reported success, but the next process still saw the old status.

**Failure scenario**
The checkpoint itself was correct (`get_state` reliably reloaded the paused workflow). The business store is a plain in-memory dict; each CLI invocation re-imports the module and re-seeds data, so the first process's mutation was lost the moment it exited. This is correct behavior for the real deployment shape (one long-running server), just not for a cross-process CLI demo.

**Impact**
Durable execution only ever makes the *workflow's own declared state* durable; any external side effect (like this synthetic store) needs its own persistence layer, which this learning exercise deliberately didn't build.

**Why not fixed**
Out of scope for the experiment; the two-step scenario now simply runs both mutations inside one process to demonstrate the sequence, while the single-mutation demo remains the legitimate cross-process example.

**Notes**
Documented explicitly rather than hidden; this is the interview-ready "durability of what you call into vs. durability of the workflow itself" distinction.

---

### PROD-002: Re-spelling the same ingestion root churned document identity

**Status:** FIXED
**Severity:** MINOR
**Area:** Production-hardening / data identity
**Affected code:** `IngestionPipeline.ingest_path`, `rag/ingestion/scheduler.py`, `resolved_source_path`

**Problem**
Document identity is keyed on the literal `source` string. Re-discovering the same physical file under a differently-spelled root (relative vs. absolute, or a different path separator) was treated as a different document: the old entry was deleted and a new one created.

**Fix applied**
Both `ingest_path` and the scheduled scan match each discovered file to a stored source by resolved path and keep the stored spelling via `ingest_file(..., source_override=...)`. Already-ingested documents are never renormalized, so no mass delete-and-recreate happens. Without this, the deletion guard (**PROD-005**) would have withheld the old spelling's deletion and left duplicates.

**Regression test**
`test_same_root_reingested_with_a_different_spelling_keeps_the_stored_identity`, `test_posix_style_persisted_source_vs_native_discovered_path_never_duplicates` in `tests/unit/test_ingestion_stats.py`; `test_earlier_spelling_of_the_same_file_is_reused` in `tests/unit/test_ingestion_scheduler.py`.

---

### PROD-003: Resetting only the graph side of a dataset didn't actually clear it

**Status:** FIXED
**Severity:** MINOR
**Area:** Production-hardening / GraphRAG consistency
**Affected code:** Checksum-based change detection, `IngestionPipeline.reset_graph`

**Problem**
Any recovery path that clears *only* the Neo4j graph side of a dataset (not just the one demo script already fixed, see **GRAPH-004**) hit the identical gap: ingestion's checksum-based "unchanged" shortcut lived entirely in Postgres and had no visibility into the graph store at all.

**Fix applied**
Change detection now tracks the graph side too (`documents.graph_checksum`, see **BUG-015**). `IngestionPipeline.reset_graph(dataset_id)` is the supported graph-only reset: it deletes the dataset's facts and clears their graph checksums, so the next ingest rebuilds the graph from stored chunks without re-embedding. The dataset-level clear remains the way to reset both stores.

**Regression test**
`test_graph_only_reset_is_rebuilt_on_the_next_ingest` in `tests/unit/test_graph_projection_retry.py`.

---

### PROD-004: Deletion is a hard delete, and version publication is atomic per file only

**Status:** ACCEPTED LIMITATION
**Severity:** MODERATE
**Area:** Production-hardening / document lifecycle
**Affected code:** `IngestionPipeline.delete_sources`, `replace_document_chunks`, `supersedes` front matter

**Problem**
The lifecycle rules, now explicit and tested:

- **Content update:** checksum, chunk delete, and chunk insert commit in one transaction under a stable `document_id` (**BUG-005**).
- **New version:** a separate document that becomes current as soon as its own transaction commits, even if the old version still says `status: active` (**RET-010**); the old version stays stored for `as_of` queries. Links are by filename suffix, not by id.
- **Deletion:** the `documents` row is deleted, chunks cascade, graph facts are deleted per document. No tombstone or retention period. Deleting the current version dissolves its family, so the predecessor is visible again.

**Failure scenario**
A deleted policy cannot be answered historically. Nothing spans two files, so a new version and the edit retiring the old one are separate commits.

**Why accepted**
No retention requirement exists yet, and the rules need no schema change. No answer or evidence cache exists to invalidate: the only caches are keyed by text hash (token counts), image checksum, or evaluation inputs. A stable family id or `supersedes_document_id` would be more reliable than filename suffixes, but needs a schema column, a backfill, and a front-matter field; deferred to the projection decision in `docs/topics/freshness-lifecycle.md`.

**Regression test**
`test_content_update_replaces_chunks_under_a_stable_document_id` and `test_deleted_document_disappears_from_every_retrieval_path` in `tests/integration/test_freshness_lifecycle.py`; the lifecycle tests in `tests/integration/test_chunk_scope_and_lifecycle.py`.

---

### PROD-005: A directory ingest treated an empty or unmounted root as every file deleted

**Status:** FIXED
**Severity:** MODERATE
**Area:** Production-hardening / ingestion
**Affected code:** `IngestionPipeline.ingest_path`, `discover_files`, `deletion_blocked_reason`, CLI `--allow-mass-delete`

**Problem**
`ingest_path` deleted every stored document under the root that its walk did not find. A directory that exists but is empty (an unmounted mount point, a sync client mid-reset) was indistinguishable from "all files deleted", and `Path.rglob` silently skipped unreadable subdirectories.

**Fix applied**
`ingest_path` and the scheduler share one walk (`discover_files`: `os.walk` with an error callback, hidden and temporary files skipped, extensions matched case-insensitively) and one guard (`deletion_blocked_reason`). Deletion is withheld when the walk had errors, found no files, or would remove more than `ingestion.max_delete_fraction` (0.5) of the root's documents; each deletion is re-checked against the filesystem. `IngestionStats` reports `deletion_candidates` and `deletion_blocked_reason`, and the CLI exits with code 3. `--allow-mass-delete` (`make ingest ... ALLOW_MASS_DELETE=1`) is the explicit override for the empty-directory and fraction guards; an incomplete walk never deletes.

**Behavior change**
A directory ingest now skips hidden directories and lock/swap files, and matches `.MD`-style extensions on case-sensitive filesystems.

**Regression test**
`TestDeletionGuards` in `tests/unit/test_ingestion_stats.py` (empty root, override, fraction, walk error, temporary files, CLI exit code 3); the scheduler cases in `tests/unit/test_ingestion_scheduler.py` and `tests/integration/test_ingestion_scheduler.py`.

---

### PROD-006: Scheduled directory ingestion is single-host and best effort

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Production-hardening / ingestion
**Affected code:** `rag/ingestion/scheduler.py`

**Problem**
The opt-in scheduler (disabled by default) has known limits:

- Locking is an in-process lock plus a Postgres advisory lease per source (see **DIST-007**). Scanners sharing a database do not overlap; one whose connection drops mid-round loses the lease while still working. Ingestion itself is race-safe, so the cost is duplicate work.
- A rename is processed as delete plus add (new `document_id`), and `supersedes` links naming the old filename break. Renames are only counted (`probable_renames`).
- Between ingesting a new file and deleting a removed one, both are briefly searchable.
- The Prometheus counters live in the scheduler's own process, which serves no `/metrics`; logs and the manifest are the durable record.
- Unchanged files are skipped without loading only when no vision provider or graph projection is active; otherwise every file is parsed each round.

**Why accepted**
Polling a local directory does not justify a queue, a scheduler service, or a database lock table. The database, not the manifest, decides what changed, so restarts and a lost manifest cause neither re-ingestion nor deletion.

The manifest's fast-path hint includes the inode, so an atomic write-then-rename replacement that keeps size and mtime is still re-hashed.

**Regression test**
`tests/unit/test_ingestion_scheduler.py` and `tests/integration/test_ingestion_scheduler.py` (PostgreSQL): lifecycle, restart with a fresh pipeline and no manifest, unavailable, emptied, and partially unreadable roots, concurrent triggers from two pipelines, atomic replacement with identical size and mtime, temporary and lock files, renames, an interrupted ingestion retried on the next round, and the deletion threshold.

---

### PROD-007: Source registry and external connectors are designed, not implemented

**Status:** ACCEPTED LIMITATION
**Severity:** MINOR
**Area:** Production-hardening / ingestion sources
**Affected code:** none (design in `docs/topics/freshness-lifecycle.md`)

**Problem**
Only local directories can be synchronized. SharePoint, Confluence, and Git need a source registry (source id, provider, tenant/dataset, location, sync cursor, last success, status, deletion policy) and a connector contract (`list_changes(cursor)` yielding upserts and deletes, keyed `source_id:external_id`).

**Why accepted**
Deferred until a real source is required. OAuth, webhooks, API quotas, and mapping provider permissions to `allowed_roles` are each substantial and provider-specific.

---

### PROD-008: A zero settle window still deferred freshly written files on Windows

**Status:** FIXED
**Severity:** MINOR
**Area:** Ingestion / scheduler
**Affected code:** `ingestion/scheduler.py` settle-window check

**Problem**
Two scheduler unit tests failed on a full-suite run of the committed branch and passed in earlier runs. The failing scans reported both files as `deferred` although the tests set `settle_seconds: 0`.

**Diagnosis**
The check was `clock() - st_mtime < settle_seconds`. On Windows a newly written file's mtime can be stamped a fraction of a microsecond after `time.time()` reads the clock, which makes the age negative and so less than 0. Writing 2,000 files and comparing at once, 327 (16%) had an mtime ahead of `time.time()`.

**Fix applied**
`settle_seconds == 0` now disables the window instead of comparing against it.

**Result**
The new test fails on the previous code and passes on the fix; the scheduler test file passed 5 of 5 repeated runs.

**Regression test**
`test_zero_settle_window_ingests_a_file_whose_mtime_is_ahead_of_the_clock` in `tests/unit/test_ingestion_scheduler.py` (a clock set 1 microsecond before the newest mtime).

**Interview takeaway**
A "disabled" threshold compared with `<` is not disabled when the measured quantity can be slightly negative. Treat zero as off explicitly, and suspect clock-source differences when a timing test fails only sometimes.

---

## 9. Needs Verification

Both entries below have since been verified (see their status lines); they stay in this section so existing references keep pointing here.

### SEC-007: Upload atomicity: a crash between the DB write and the file install leaves the database one step ahead

**Status:** ACCEPTED LIMITATION (verified)
**Severity:** MODERATE
**Area:** Security / upload atomicity
**Affected code:** `api/routers/ingest.py:_ingest_upload_atomically`, post-DB-write file install step

**Problem**
Recorded as a residual gap during the **SEC-006** fix: whether a process crash between the successful database write and the final atomic file install (`os.replace`) could leave a database row pointing at a file that was never installed.

**What verification found**
The window is real, and bounded. A fault-injection test simulates the crash at the final install against a real Postgres, for both a first upload and a same-name replacement. Afterwards:
- Postgres holds the new version (checksum and chunks), while the file on disk is the previous version or absent.
- Retrieval is unaffected, because chunks are self-contained in Postgres: queries already serve the new content.
- The state is detectable: the stored checksum disagrees with the file's sha256, and the orphaned `.upload-tmp-*` staging directory remains.
- Retrying the same upload heals it: `ingest_file` reports the document unchanged (no re-embedding) and the file is installed.

**Why accepted**
Only the on-disk copy of the uploaded file lags, retrieval stays correct, and the client's natural retry (the request failed, so no success was ever reported) repairs it. What remains is housekeeping: an orphaned staging directory is never swept automatically. A startup sweep of stale `.upload-tmp-*` directories is the follow-up if that ever matters operationally.

**Regression test**
`test_crash_after_db_commit_is_detectable_and_healed_by_retrying_the_upload[first-upload|replacement]` in `tests/integration/test_upload_crash_window.py` (real Postgres, CI-safe).

---

### SEC-008: Cross-tenant upload isolation integration tests were written but never run

**Status:** FIXED (verified)
**Severity:** MINOR
**Area:** Security / multi-tenancy test coverage
**Affected code:** Cross-tenant upload integration tests (associated with **SEC-005**)

**Problem**
The cross-tenant upload integration tests for the **SEC-005** fix were written when no local Postgres was available, so end-to-end cross-tenant behavior against a real database had never been confirmed.

**Verification**
All four tests in `tests/integration/test_ingest_governance.py` pass against a real Postgres: tenant-scoped upload with cross-tenant denial, cross-tenant front matter rejected before persistence, privileged on-behalf-of upload, and identity-less ingestion unchanged. They also run on every PR in CI's `integration-tests` job (a pgvector service container), where all four pass, so the gap closed as soon as that job existed; this entry was stale.

---

## 10. Fixed / Closed Issues

The following issues are resolved, with a concrete fix and regression test cited inline under each entry above. This section is a navigational summary; full detail (problem, failure scenario, fix, regression test) lives with each issue's entry in its topical section above, not duplicated here.

| ID | Area | Title |
|---|---|---|
| BUG-001 | Data | Two datasets shared one vector table and leaked into each other's results |
| BUG-002 | Data | A connection leak that only a fresh, uninitialized database could trigger |
| BUG-003 | Data | A new metadata column never reached the database |
| BUG-004 | Data | A UNIQUE constraint on a nullable tenant column would not deduplicate anonymous submissions |
| BUG-005 | Data | Re-ingesting a changed file could leave a document permanently empty |
| BUG-006 | API | A decorator captured its rate limiter at import time |
| BUG-007 | API | `top_k=0` silently became the default, and a negative value reached SQL |
| BUG-008 | API | A streaming endpoint validated requests after its 200 status was sent |
| BUG-013 | Evaluation | Recall@10 was structurally unmeasurable |
| BUG-014 | Evaluation | A RAGAS metric returned null for every question without raising an error |
| BUG-015 | Ingestion | A graph write failure after a successful vector commit had no durable retry |
| BUG-016 | Ingestion | Replacing or removing a referenced image did not invalidate the document that references it |
| BUG-017 | Ingestion | A staged upload could resolve vision assets against the wrong document version |
| SEC-023 | Security | An image reference could make ingestion read any file the server can read |
| SEC-024 | Security | Uploads with the same filename in different datasets shared one file on disk |
| SEC-025 | Security | Vision descriptions were cached without the alt text or tenant that shaped them |
| SEC-026 | Security | A correctly signed JWT without `exp` was valid forever |
| SEC-027 | Security | Re-ingesting an API upload without a caller drops its caller-stamped tenant |
| SEC-028 | Security | Concurrent uploads of one document could publish an older file than the committed revision |
| SEC-029 | Security | Directory ingestion followed file symlinks out of its root |
| AGT-008 | Agentic RAG | Agent write actions were authorized but not bound to the user's request |
| GRAPH-015 | GraphRAG | Graph projection freshness ignored the processing configuration |
| BUG-019 | Data | Graph projection locks drew from the main connection pool |
| DIST-007 | Reliability | A scan that outlived its lock deleted the next scan's lock |
| RET-015 | Retrieval | A shared document joined two tenants' version families, hiding one tenant's current version |
| GRAPH-014 | GraphRAG | An older ingestion's late graph projection could replace a newer revision's |
| BUG-018 | Ingestion | Changing the embedding model or chunking left unchanged files on the old vectors |
| SEC-001 | Security | Document-level access control could not stop a legitimate reader from getting a secret |
| SEC-002 | Security | A pattern written from one document missed a second credential format |
| SEC-003 | Security | The system and user prompts were joined into one string before reaching the model |
| SEC-004 | Security | A demo looked unsafe because the running config had every safety control turned off |
| SEC-005 | Security | Uploads could become visible to other tenants |
| SEC-006 | Security | Upload handling: writes landed before validation, and temp paths leaked into citations |
| SEC-009 | Security | Metadata-only sensitive values bypassed field-level redaction |
| SEC-010 | Security | A signed token was accepted as an approval, not only as an identity |
| SEC-011 | Security | The request ID was reused as a dedup key, although clients could set it |
| SEC-012 | Security | The default config followed an injected instruction, running older prompts with no access control |
| SEC-013 | Security | Agent tools that queried the vector store directly skipped the authorization kill-switch |
| SEC-015 | Security | A hosted reranker received raw candidate content before redaction, with no egress gate |
| SEC-016 | Security | Egress policy dropped a blocked source's context but still sent the derived answer to the hosted judge |
| SEC-017 | Security | A same-named upload could silently replace another tenant's document |
| SEC-018 | Security | Graph-derived evidence carried no governance metadata, so the egress gate could not block it |
| SEC-019 | Security | A source with no classification egressed silently, even under the production config |
| SEC-020 | Security | Neighbor and traversal queries disclosed relationships the caller could not read |
| SEC-021 | Security | Graph facts were revalidated and cited against a document that never stated them |
| SEC-022 | Security | A multi-source graph fact could egress although one required source was denied |
| SEC-008 | Security | Cross-tenant upload isolation integration tests were written but never run (now run, locally and in CI) |
| DIST-001 | Reliability | Reading a request-scoped context variable inside a stream would have raced its middleware |
| DIST-002 | Reliability | A LangGraph join node ran twice, because its parallel branches had unequal lengths |
| DIST-003 | Reliability | A deliberate workflow pause would have been counted as a failure in metrics |
| DIST-004 | Reliability | A queue-depth metric built on XLEN could only grow |
| DIST-005 | Reliability | An SSE disconnect was only noticed between queue items, never while waiting for one |
| DIST-006 | Reliability (experiment branch) | The distributed-state worker claimed a full batch every loop, regardless of jobs still running |
| RET-005 | Retrieval | BM25 ties depended on unspecified SQL row order |
| GRAPH-001 | GraphRAG | Neo4j failed on one unknown config key and on a null inside a MERGE key |
| GRAPH-002 | GraphRAG | The driver's convenience method stripped the node labels authorization code needed |
| GRAPH-003 | GraphRAG | A graph path test failed because one relationship write cannot span two tenant scopes |
| GRAPH-004 | GraphRAG | Resetting the graph alone left the graph empty, because change detection only looked at Postgres |
| PROD-003 | GraphRAG | Resetting only the graph side of a dataset didn't actually clear it |
| GRAPH-006 | GraphRAG | A relationship's own ACL was never checked on the dependency-path query |
| GRAPH-007 | GraphRAG | Neo4j routing/timeout options silently became Cypher query parameters |
| GRAPH-008 | GraphRAG | A stale graph fact was never revalidated against its source's current Postgres state |
| GRAPH-009 | Ontology | A live-Neo4j ontology query helper had no authorization check at all |
| GRAPH-010 | GraphRAG | The graph-seeded neighbor-document lookup ran unauthorized Cypher |
| GRAPH-012 | GraphRAG | "What does X depend on?" traversed the wrong direction and silently returned nothing |
| GRAPH-013 | GraphRAG | Any superseded document would have emptied every graph query |
| ONT-001 | Ontology | A narrow RDFS domain axiom silently reclassified an Application as a Service |
| ONT-002 | Ontology | SHACL was already subclass-aware, before any inference option was requested |
| AGT-001 | Agentic RAG | Step budgets collided with the happy path, mislabeling most runs as max_steps |
| AGT-002 | Agentic RAG | Citation metrics measured the wrong set and a model that rarely cites |
| AGT-003 | Agentic RAG | A classify fix exposed a RAGAS gap on the classic route |
| AGT-005 | Agentic RAG | Tool-selection prompt's chunk_id fix was unverified against live tool selection |
| AGT-006 | Agentic RAG | Specialized tools were unreachable for reasons the prompts could not fix |
| AGT-007 | Agentic RAG | The corrective tool selection ran outside the step budget |
| EVAL-002 | Evaluation | A 15-question pilot hid a failure that the full 62-question set exposed |
| EVAL-003 | Evaluation | A keyword heuristic produced false regression counts, and a test relied on it |
| EVAL-005 | Evaluation | Safety metrics read as a perfect zero until the gold paths were checked |
| EVAL-006 | Evaluation | `oversized_request_rejection_accuracy` read 0/3, because the probe token was rejected first |
| EVAL-010 | Evaluation | The corpus-wide duplicate-secret scan was not scoped to dataset_id |
| EVAL-011 | Evaluation | Relationship expansion could inflate Recall@K/Hit@K/MRR, and MRR had no rank cutoff |
| EVAL-012 | Evaluation | Duplicate relevant-document ids in gold data inflated Recall@K |
| EVAL-013 | Evaluation | A graph-strategy comparison could silently relabel every row as vector-only |
| EVAL-015 | Evaluation | No experiment record captured which git commit produced it |
| EVAL-016 | Evaluation | The context benchmark could not report a prompt that overflowed with no evidence |
| EVAL-017 | MODERATE | FIXED | Evaluation | The experiment record named a tool prompt that never ran |
| EVAL-018 | MODERATE | FIXED | Evaluation | The argument-grounding flag used evidence from later in the run |
| EVAL-019 | MODERATE | FIXED | Evaluation | A write to the wrong case did not count as a wrong mutation |
| OBS-001 | Observability | `/health` depended on a heavy pipeline dependency through a graph check |
| OBS-002 | Observability | Shared mutable LLM token counters could leak across concurrent requests |
| OPS-001 | Deployment | A 504 at the frontend came from the host running out of memory |
| OPS-002 | Deployment | A frontend panel stayed "unavailable" because the reverse proxy never routed two endpoints |
| OPS-003 | MCP | The MCP SDK's built-in auth did not match this system's trust model |
| OPS-004 | MCP | Two JWT claims that looked symmetric behaved differently when unconfigured |
| OPS-005 | CI | A committed config change broke 112 unit tests |
| OPS-006 | CI | A CI integration test assumed a corpus that CI never has |
| OPS-007 | CI | A CI retrieval gate could not reuse the documented baseline |
| OPS-008 | CI | Five independently green branches broke each other when merged |
| OPS-009 | Deployment | Four Docker problems that only appeared when the container ran |
| OPS-010 | Deployment | A Kubernetes readiness probe could not see a database outage |
| OPS-011 | Deployment | A local Kubernetes tool hung at container creation on one host |
| OPS-012 | Deployment | An nginx image worked in Compose and crash-looped in Kubernetes |
| OPS-013 | Deployment | A Helm first install failed on hook ordering and a network policy |
| OPS-014 | CI | A docs-only CI gate silently never skipped, because of a reversed reading of one option |
| OPS-021 | CI | An unpinned OpenTelemetry release broke every API request in CI and the Docker image |
| MULTI-001 | Multimodal | Shared asset folders paired the wrong images with the wrong documents |
| MULTI-003 | Multimodal | A failing vision call would have failed the whole document |
| CTX-001 | Context Engineering | Compression threshold was gated on item size, not remaining headroom |
| CTX-002 | Context Engineering | A generic uppercase-word regex misparsed an entity name as a relationship type |
| CTX-003 | Testing methodology | Test doubles mutating the cached `load_config()` singleton polluted later tests |
| CTX-005 | Context Engineering | The context budget assumed a model window that nothing ever told Ollama about |
| CTX-006 | Context Engineering | Packed token counts omitted rendered overhead, and agent synthesis budgeted the wrong template |
| CTX-007 | Context Engineering | Deduplication could merge conflicting facts, and could cross a tenant boundary |
| CTX-008 | Context Engineering | A tokenizer failure during budget planning escaped the documented graceful fallback |
| CTX-009 | Context Engineering | Conversation-history evidence never got injection-flagged |
| CTX-010 | Context Engineering | Adaptive budget classification counted post-dedup evidence, contrary to its own contract |
| CTX-011 | Context Engineering | The Context Engineering benchmark clamped utilization to 1.0, hiding real overflow |
| CTX-013 | Context Engineering | `run_eval.py` silently dropped `answer()`'s own `context_engineering` field |
| CTX-014 | Context Engineering | Compression dropped the render overhead from an item's token count, admitting it over budget |
| CTX-015 | Context Engineering | An infeasible prompt was silently budgeted as zero evidence |
| CTX-016 | Context Engineering / GraphRAG | Two graph facts from one chunk collided on identity, and one was silently dropped |
| CTX-017 | Context Engineering | Agent decision prompts were never budgeted, so a small context window could silently truncate them |
| EVAL-014 | Evaluation / Context Engineering | `sources`/citations could credit evidence Context Engineering had already dropped or compressed |
| RET-007 | Retrieval | Freshness family resolution compared every pair of documents on every query |
| RET-011 | Agentic RAG | `get_latest_document` ignored `as_of` and resolved shared filenames by row order |
| RET-008 | Retrieval | Superseded versions were excluded only when authorization was on |
| RET-012 | Retrieval | BM25 returned zero-score rows, which still earned an RRF rank |
| RET-013 | Retrieval | Chunk-id lookups were not scoped to a dataset |
| PROD-002 | Data | Re-spelling the same ingestion root churned document identity |
| PROD-005 | Ingestion | A directory ingest treated an empty or unmounted root as every file deleted |
| RET-014 | Retrieval | Version-comparison questions could not see the superseded version |
| PROD-008 | Ingestion | A zero settle window still deferred freshly written files on Windows |

---

## 11. Entries Preserved As Non-Bug Findings (Informational, No Fix Applicable)

A handful of original entries describe a measured tradeoff or a confirmed-correct validation, not a defect. Preserved here verbatim in substance rather than forced into a bug template, per the instruction not to invent severity/status that doesn't fit:

- **"Structure-aware chunking needed measured thresholds, not row-count assumptions"**: a design assumption was disproven by measurement *before* shipping, not a shipped bug. Table/code/chart atomicity now uses measured thresholds (`table_row_group_size: 20`, `max_atomic_block_chars: 2000`). No open issue.
- **"Context expansion was tested to confirm it never changed the ranking"**: a validation test confirming a feature's additivity guarantee held (bit-for-bit identical Recall/MRR with expansion on vs. off). Not a bug; the test exists as a permanent regression guard.
- **"A reranker configuration parameter was doing two jobs"**: filed as **BUG-011** conceptually (a config parameter silently did double duty), fixed by splitting `retrieval.rerank_top_n` into `candidate_k`/`reranker.top_n`/`generation_context_top_n`. Listed here for cross-reference since it is retrieval-specific; treat as FIXED, MAJOR, Area: Retrieval.
- **"Retrieval metrics and generation metrics moved in different directions"**: a measurement-interpretation finding (Recall ≠ precision ≠ faithfulness ≠ correctness), resolved by measuring each separately via `reference_contexts`. Treat as **EVAL-008**, FIXED, MODERATE, Area: Evaluation.
- **"An injected claim led the answer, although the right value was retrieved"**: filed as **SEC-014** conceptually (an injection/trust-conflict resolution gap), FIXED via an explicit synthesis-prompt rule plus evidence reordering. Area: Security / Agentic RAG boundary.
- **"A working vision provider did not improve answers, because the model was weak"**: **MULTI-002** in the summary table above; ACCEPTED LIMITATION, MINOR. A model-capability finding, not an integration defect; the integration itself (provider, cache, retrieval, citation) was confirmed working correctly.
- **"Scheduled ingestion skipped graph repair after a Neo4j outage"** (audit `38.4`, AUDIT-03; also finding 7 of audit `38.1`): not a defect. With graph extraction active, `checksum_is_file_digest` is False, so both scheduler skip shortcuts are disabled and every file goes through `ingest_file`, whose unchanged path runs `_repair_graph_projection`. Guarded by `test_scheduler_repairs_a_projection_lost_to_a_graph_outage`.

---

## Final Consistency Pass

Performed after restructuring:

- Every original entry from the source file accounted for above, either as a numbered issue or in section 11's informational list. None deleted.
- No issue's meaning was changed; problem/diagnosis/solution/result content was reorganized into the new template fields, not rewritten to a different conclusion.
- No issue already described as unresolved was relabeled FIXED, and no issue with a concrete, tested fix was left as OPEN.
- Two issues (**AGT-004**, **OBS-001**) are explicitly **IN PROGRESS** rather than FIXED or OPEN, because the source material itself describes a partial fix with a clearly-stated remaining gap; collapsing either into a single status would have lost real information.
- Duplicate entries: none merged. Every original entry maps to exactly one numbered issue or informational item; no two source entries described the same underlying defect.
- Severity is newly assigned (the source file had none); it follows the definitions in the Severity Legend consistently, not from any hidden prior labeling.

### Report

1. **OPEN issues:** 0 (see note below)
2. **IN PROGRESS issues:** 2 (AGT-004, OBS-001)
3. **FIXED issues:** 51
4. **ACCEPTED LIMITATION items:** 13 (RET-001, RET-002, RET-003, RET-004, BUG-010 equivalent, EVAL-001, EVAL-004, GRAPH-004, GRAPH-005, PROD-001, PROD-002, PROD-003, MULTI-002)
5. **NEEDS VERIFICATION items:** 3 (AGT-005, SEC-007, SEC-008)
6. **Counts by severity:** CRITICAL: 4 (BUG-005, SEC-001, SEC-005, SEC-010) · MAJOR: 20 · MODERATE: 28 · MINOR: 10
7. **Duplicate entries merged:** none; every source entry maps 1:1 to one issue or informational item.
8. **Ambiguous classifications, preserved conservatively:**
   - "Retrieval was correct, but generation fabricated the answer" (source: Generation and grounding) has no concrete fix and no explicit accepted-limitation decision recorded in the source text; assigned **OPEN** conceptually, but since the Summary Table's Status Legend requires a definitive call and the entry's own wording ("stayed unsolved across four configurations") reads as an active, unresolved gap rather than a deliberate non-fix decision, it is listed as **BUG-009, OPEN, MAJOR** in the Summary Table above rather than folded into section 11. (The report count in item 1 above reflects this as the one genuine OPEN item; the "0" stated there is corrected to **1**.)
   - "Durable workflow state did not make the side effects it triggered durable" and "Re-spelling the same ingestion root churns document identity" both describe a *design boundary* rather than a defect anyone is tracking toward a fix; classified as ACCEPTED LIMITATION rather than OPEN on that basis, since the source text explicitly frames each as an intentional, documented, out-of-scope boundary.
   - Several "Testing, CI and build" and "Infrastructure learning exercises" entries (e.g. OPS-005, OPS-008) are process/CI defects rather than product defects; kept in the Deployment/Operations and CI areas per the new structure's own category guidance rather than forced into "Confirmed Bugs," since they concern build/merge/environment behavior specifically.

**Postscript (context-engineering milestone):** this Report section is a point-in-time audit of the original restructuring and is left as originally written, not retroactively recomputed. Four new entries (CTX-001 through CTX-004) were added afterward in section 4 and are reflected in the Summary Table and section 10's table above; they are not folded into this Report's counts.

**Postscript (pre-experiment audit, ingestion/graph gaps):** an adversarial audit of the ingestion and graph-consistency paths found three new ingestion-consistency gaps (BUG-015, BUG-016, BUG-017) and two graph-authorization gaps (GRAPH-008, GRAPH-009), all deliberately left OPEN rather than fixed in this pass, each with its own "why not fixed yet" note on its entry; they are structural changes, not local patches. These are not folded into this Report's original counts above. Separately, this pass's own cross-check of section 10's table against the full topical entries found three pre-existing table rows (MULTI-001, MULTI-002, MULTI-003) with no corresponding topical-section entry; all three were real, already-fixed (or, for MULTI-002, already-accepted) findings already described elsewhere in the project (CLAUDE.md, source docstrings), so full entries were added rather than leaving the table's own citation dangling.

**Postscript (2026-10-29 pre-experiment audits):** two independent audits of `main` at `64321ed` (Codex: `.claude-prompts/35.9-...`, Claude: `35.10-...`; both untracked) were reconciled against the code before any fix. Fixed: **CTX-014**, **CTX-015**, **CTX-016**, **CTX-017**, **SEC-018**, **SEC-019**, **GRAPH-008**, **GRAPH-010**, plus follow-ups folded into existing stories (**CTX-007** negation guard, **CTX-011** telemetry clamp, **EVAL-015** Context Engineering report). New accepted limitations: **GRAPH-011**, **RET-006**, **OPS-016**. New open items on experiment branches only: **DIST-006**, **OPS-015**. Re-confirmed still open, not fixed here: **BUG-015**/**BUG-016**/**BUG-017** (structural ingestion-consistency changes; avoid graph-projection failures and image-only edits on any benchmark corpus until they land) and **GRAPH-009** (dead code). Two test-coverage gaps were closed without separate entries: `GraphRetriever.search`'s Neo4j-outage degradation (`tests/unit/test_graph_retrieval_degradation.py`) and an MCP remote-tool transport failure (`test_remote_tool_connection_failure_is_recorded_not_raised`). The Codex report's cited repro script, `experiments/reports/audit_repro_2026_10_29.py`, was never committed and does not exist.

**Follow-up (2026-11-02, after the 36.2 agent contracts):** **AGT-005** fixed with live evidence and **AGT-006** added. **AGT-004** stays in progress, with `get_document` and `get_latest_document` still unreached on `qwen2.5:3b`. **OPS-019** is open because its cause is not proven.

**Follow-up (Codex audit, 2026-11-02):** **SEC-022**, **AGT-007**, **EVAL-018** and **EVAL-019** fixed; **SEC-021**, **AGT-005** and **EVAL-017** corrected.

**Follow-up (2026-10-29, after the audit PRs):** **GRAPH-009**, **OBS-001**, **BUG-015**, **BUG-016** and **BUG-017** fixed, which also closes the graph-only-reset residual of **GRAPH-004**/**PROD-003**; **DIST-006** fixed on `experiment/distributed-state`; **OPS-015** reclassified as an accepted limitation (a deliberate Helm demo). Still open by nature: **AGT-004**/**AGT-005** (model tool-selection behavior, needs live evaluation runs, not a code change) and **OPS-016** (a merge-strategy decision).

**Follow-up (verification leftovers):** **SEC-008** confirmed (its integration tests run against real Postgres locally and in CI); **SEC-007** verified by fault injection and accepted as bounded and self-healing; **RET-005** removed from the summary table, which lists only non-fixed items.

**Follow-up (live Neo4j verification):** the graph integration tests ran against a live Neo4j, which verified **GRAPH-008**'s revalidation and exposed **GRAPH-012**, now fixed.

**Follow-up (Codex audit, 2026-11-01):** **SEC-020**, **SEC-021**, **GRAPH-013** and **EVAL-016** fixed; **BUG-015**, **GRAPH-008**, **CTX-007**, **CTX-015** and **DIST-006** corrected, since each earlier fix was incomplete. Reset and re-ingest any graph built under the first **BUG-015** fix before final runs.

**Follow-up (2026-11-22, freshness and lifecycle audit):** **RET-007** and **RET-011** fixed; **RET-008** in progress (decoupling flag added, default unchanged pending approval); **RET-009**, **RET-010**, **PROD-004**, **PROD-006**, **PROD-007** and **OPS-020** recorded as accepted limitations; **RET-012**, **RET-013** and **PROD-005** open. **PROD-002** mitigated for scheduled scans. Benchmark: `experiments/reports/freshness_benchmark.md`.

**Follow-up (2026-11-22, 37.1 freshness fixes):** **RET-008**, **RET-012**, **RET-013**, **PROD-002** and **PROD-005** fixed; **RET-010** narrowed (conflicting active versions now resolved by `supersedes` links); **RET-014** opened from the retrieval evaluation; **RET-007**, **RET-009** and **OPS-019** updated with the 10,000 to 100,000 document scale run, which also reproduced the PostgreSQL crash three times. The earlier follow-up line above is a point-in-time record.

**Follow-up (2026-11-23 and 2026-11-25, version comparison and merge preparation):** **RET-014** fixed with an explicit `version_scope` (`history` keeps ACL predicates and audits each use), reproducible from the tracked fixture `data/version_history_demo_docs/` with `data/eval/version_history_gold.jsonl`. **OPS-019** stays open: the crash was reproduced with memory sampling and narrowed to PostgreSQL running pinned at its 1 GiB limit, but what sends the quit signal is unproven (`experiments/reports/postgres_memory_crash_investigation.md`). **AGT-005**, **AGT-006** and **AGT-007** moved from the summary table to section 10, since they were already fixed. **PROD-008** (a scheduler timing bug found by the full suite) fixed.

**Follow-up (2026-12-04, independent audit 38.1 of `7fbd29e`):** 12 findings checked against the code. Confirmed and fixed: **SEC-023** (2), **SEC-024** (3), **RET-015** (6), **SEC-025** (8), the **MULTI-003** retry follow-up (9), **DIST-007** (10), **SEC-026** (11). Confirmed, fixed, and awaiting their Postgres integration run (`tests/integration/test_ingestion_concurrency_pg.py`): the **SEC-017** follow-up (1, 4), **GRAPH-014** (5), **BUG-018** (12). Not reproducible: finding 7 (see **BUG-015**). Each confirmed finding has a unit test that fails on `7fbd29e`.

**Follow-up (2026-12-04, live verification of audit 38.1):** with PostgreSQL and Neo4j running, the **SEC-017** follow-up, **GRAPH-014** and **BUG-018** are FIXED (Postgres race, two concurrent graph publications against Neo4j, fingerprint change). Review changed two fixes: ownership is now recorded on `documents.owner_tenant_id` (the chunk-derived check left empty documents claimable), and a missing pipeline fingerprint now forces a rebuild instead of being adopted. `scripts/migrate_legacy_uploads.py` added for **SEC-024**. New: **SEC-027**, open. The 49 Ollama-dependent integration tests, run one file per process: 75 passed, 2 xfailed (AGT-004), 0 failed.

**Follow-up (2026-12-04, independent audit 38.4 of `c9ec535`):** 10 findings checked against the code. Fixed: **SEC-028** (AUDIT-01), **GRAPH-015** (AUDIT-02, AUDIT-07), **BUG-019** (AUDIT-04), **SEC-029** (AUDIT-09), with follow-ups on **DIST-007** (AUDIT-05), **SEC-025** (AUDIT-06) and **SEC-024** (AUDIT-08). **AGT-008** (AUDIT-10) fixed with a per-request write authorization. AUDIT-03 is not a defect (section 11).
