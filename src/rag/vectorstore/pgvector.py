"""pgvector `VectorStore` backend: Postgres + the pgvector extension."""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
from psycopg2.extensions import connection as PgConnection
from psycopg2.pool import ThreadedConnectionPool
from rank_bm25 import BM25Okapi

from rag.audit import log_audit_event
from rag.retrieval.authorization import AuthorizationContext
from rag.schemas import Chunk, ChunkMetadata, DocumentVersionInfo, SearchResult
from rag.vectorstore.base import (
    ALLOWED_FILTER_FIELDS,
    GOVERNANCE_FIELDS,
    DocumentGovernance,
    TenantMismatchPolicy,
    VectorStore,
    apply_governance,
    resolve_document_governance,
)

GOVERNANCE_AUDIT_TABLE = "document_governance_audit"


_DISTANCE_OPERATORS = {"cosine": "<=>", "l2": "<->", "inner_product": "<#>"}
_TOKEN_RE = re.compile(r"\w+")

# Placeholder `documents.checksum` value for a row whose real checksum has
# not yet been durably committed together with its chunks (see
# `PgVectorStore.get_or_create_document_id`/`replace_document_chunks`). A
# real checksum is always a 64-character sha256 hex digest, so this can
# never collide with one -- a document holding this sentinel is always
# correctly reported as `changed` on its next `get_or_create_document_id`
# call, whether it's brand new or mid-retry after an interrupted write.
_PENDING_CHECKSUM = ""

_INSERT_CHUNKS_SQL_TEMPLATE = """INSERT INTO {chunks_table}
    (chunk_id, document_id, chunk_index, content, embedding,
     source, source_type, title, author, url,
     created_at, last_modified, language, category, dataset_id,
     content_type, section_path, code_language, table_headers,
     attachment_name, source_anchor, parent_chunk_id,
     vision_generated, vision_description, sensitive_field_ids,
     tenant_id, allowed_roles, classification, status,
     document_version, effective_from, trust_level,
     doc_source_type, supersedes_source, page)
    VALUES %s
    ON CONFLICT (chunk_id) DO UPDATE SET
        content = EXCLUDED.content,
        embedding = EXCLUDED.embedding,
        last_modified = EXCLUDED.last_modified,
        category = EXCLUDED.category,
        dataset_id = EXCLUDED.dataset_id,
        content_type = EXCLUDED.content_type,
        section_path = EXCLUDED.section_path,
        code_language = EXCLUDED.code_language,
        table_headers = EXCLUDED.table_headers,
        attachment_name = EXCLUDED.attachment_name,
        source_anchor = EXCLUDED.source_anchor,
        parent_chunk_id = EXCLUDED.parent_chunk_id,
        vision_generated = EXCLUDED.vision_generated,
        vision_description = EXCLUDED.vision_description,
        sensitive_field_ids = EXCLUDED.sensitive_field_ids,
        tenant_id = EXCLUDED.tenant_id,
        allowed_roles = EXCLUDED.allowed_roles,
        classification = EXCLUDED.classification,
        status = EXCLUDED.status,
        document_version = EXCLUDED.document_version,
        effective_from = EXCLUDED.effective_from,
        trust_level = EXCLUDED.trust_level,
        doc_source_type = EXCLUDED.doc_source_type,
        supersedes_source = EXCLUDED.supersedes_source,
        page = EXCLUDED.page"""


def _chunk_rows(chunks: list[Chunk]) -> list[tuple[Any, ...]]:
    """Build the `_INSERT_CHUNKS_SQL_TEMPLATE`-shaped row tuples for `chunks`.

    Shared by `add_chunks` and `replace_document_chunks` so both insert
    paths stay in sync with the same column order.

    Parameters
    ----------
    chunks : list[Chunk]
        Chunks to convert, each with its embedding already set.

    Returns
    -------
    list[tuple[Any, ...]]
        One row tuple per chunk, in `_INSERT_CHUNKS_SQL_TEMPLATE` column order.
    """
    return [
        (
            c.metadata.chunk_id,
            c.metadata.document_id,
            c.metadata.chunk_index,
            c.content,
            c.embedding,
            c.metadata.source,
            c.metadata.source_type,
            c.metadata.title,
            c.metadata.author,
            c.metadata.url,
            c.metadata.created_at,
            c.metadata.last_modified,
            c.metadata.language,
            c.metadata.category,
            c.metadata.dataset_id,
            c.metadata.content_type,
            c.metadata.section_path,
            c.metadata.code_language,
            c.metadata.table_headers,
            c.metadata.attachment_name,
            c.metadata.source_anchor,
            c.metadata.parent_chunk_id,
            c.metadata.vision_generated,
            c.metadata.vision_description,
            c.metadata.sensitive_field_ids,
            c.metadata.tenant_id,
            c.metadata.allowed_roles,
            c.metadata.classification,
            c.metadata.status,
            c.metadata.document_version,
            c.metadata.effective_from,
            c.metadata.trust_level,
            c.metadata.doc_source_type,
            c.metadata.supersedes_source,
            c.metadata.page,
        )
        for c in chunks
    ]


# Columns shared by search()'s and search_keyword()'s SELECTs (everything
# except the dense-only `embedding`/`distance` and keyword-only ranking).
_METADATA_COLUMNS = """chunk_id, document_id, chunk_index, content,
    source, source_type, title, author, url,
    created_at, last_modified, language, category, dataset_id,
    content_type, section_path, code_language, table_headers,
    attachment_name, source_anchor, parent_chunk_id,
    vision_generated, vision_description, sensitive_field_ids,
    tenant_id, allowed_roles, classification, status, document_version,
    effective_from, trust_level, doc_source_type, supersedes_source, page"""


def _build_where_clause(filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
    """Build a `WHERE ...` SQL fragment and its bound params from a filters dict.

    Shared by `PgVectorStore.search` and `.search_keyword`. Dense search
    ranks and limits in SQL, while keyword search fetches the filtered
    corpus and ranks it in Python with BM25.

    Parameters
    ----------
    filters : dict[str, Any] | None
        Exact-match metadata filters; keys must be in `ALLOWED_FILTER_FIELDS`.

    Returns
    -------
    tuple[str, list[Any]]
        ``(where_sql, params)``. `where_sql` is ``""`` or
        ``"WHERE key = %s AND ..."``; `params` holds the bound values in
        the same order as the `%s` placeholders.

    Raises
    ------
    ValueError
        If `filters` contains a key not in `ALLOWED_FILTER_FIELDS`.
    """
    where_clauses = []
    params: list[Any] = []
    if filters:
        for key, value in filters.items():
            if key not in ALLOWED_FILTER_FIELDS:
                raise ValueError(f"Filtering on '{key}' is not allowed")
            where_clauses.append(f"{key} = %s")
            params.append(value)
    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    return where_sql, params


def build_authorization_where_clause(
    auth: AuthorizationContext | None, cross_tenant_support_roles: list[str]
) -> tuple[str, list[Any]]:
    """Build the authorization/freshness `AND (...)` SQL fragment for one query.

    Module-level and unit-testable without a DB connection. Structurally
    separate from `_build_where_clause`: this predicate is built only from
    a pipeline-constructed `AuthorizationContext`, never from
    caller-suppliable input, and is always ANDed on top of
    `_build_where_clause`'s fragment so it can only narrow results.

    Enforcement rule: a chunk is visible when its `tenant_id IS NULL`
    (untenanted content, never gated), OR the caller's tenant matches, OR
    the caller holds a configured cross-tenant support role that is also
    listed in that chunk's own `allowed_roles`. Independently, when
    `allowed_roles` is set at all, the caller must hold at least one of
    them. This is what still subjects a same-tenant request to role
    checks. `resolved_excluded_document_ids` and `require_trust_level`
    (when set) are ANDed in as further, independent exclusions. A
    freshness-only context (`auth.acl_enforced` is `False`) contributes
    only the document exclusions.

    Parameters
    ----------
    auth : AuthorizationContext | None
        `None` produces an empty (unrestricted) fragment.
    cross_tenant_support_roles : list[str]
        Server policy for cross-tenant support access; never
        caller-supplied.

    Returns
    -------
    tuple[str, list[Any]]
        ``(sql_fragment, params)``. `sql_fragment` is `""` (unrestricted)
        or a bare, unprefixed boolean expression (no leading `WHERE`/`AND`);
        see `_combine_where_clauses` for how it's joined with
        `_build_where_clause`'s own fragment. Params are in placeholder order.
    """
    if auth is None:
        return "", []

    clauses: list[str] = []
    params: list[Any] = []
    if auth.acl_enforced:
        caller_support_roles = [role for role in auth.roles if role in cross_tenant_support_roles]
        clauses.append(
            """(
            tenant_id IS NULL
            OR tenant_id = %s
            OR (allowed_roles IS NOT NULL AND allowed_roles && %s::text[])
        )
        AND (
            allowed_roles IS NULL
            OR allowed_roles && %s::text[]
        )"""
        )
        params.extend([auth.tenant_id, caller_support_roles, auth.roles])

    if auth.resolved_excluded_document_ids:
        clauses.append("NOT (document_id::text = ANY(%s))")
        params.append(auth.resolved_excluded_document_ids)

    if auth.acl_enforced and auth.require_trust_level:
        clauses.append("(trust_level IS NULL OR trust_level = %s)")
        params.append(auth.require_trust_level)

    return " AND ".join(clauses), params


def _combine_where_clauses(where_sql: str, auth_sql: str) -> str:
    """Join `_build_where_clause`'s and `build_authorization_where_clause`'s fragments.

    Parameters
    ----------
    where_sql : str
        `""` or a `"WHERE ..."`-prefixed fragment (caller-suppliable filters).
    auth_sql : str
        `""` or a bare boolean expression (authorization/freshness).

    Returns
    -------
    str
        `""`, `"WHERE ..."`, or `"WHERE (...) AND (...)"`.
    """
    if where_sql and auth_sql:
        return f"{where_sql} AND ({auth_sql})"
    if auth_sql:
        return f"WHERE ({auth_sql})"
    return where_sql


def _row_to_metadata(row: tuple[Any, ...]) -> tuple[str, str, ChunkMetadata]:
    """Unpack one `_METADATA_COLUMNS`-shaped row into (chunk_id, content, ChunkMetadata)."""
    (
        chunk_id,
        document_id,
        chunk_index,
        content,
        source,
        source_type,
        title,
        author,
        url,
        created_at,
        last_modified,
        language,
        category,
        dataset_id,
        content_type,
        section_path,
        code_language,
        table_headers,
        attachment_name,
        source_anchor,
        parent_chunk_id,
        vision_generated,
        vision_description,
        sensitive_field_ids,
        tenant_id,
        allowed_roles,
        classification,
        status,
        document_version,
        effective_from,
        trust_level,
        doc_source_type,
        supersedes_source,
        page,
    ) = row
    metadata = ChunkMetadata(
        document_id=str(document_id),
        chunk_id=chunk_id,
        source=source,
        source_type=source_type,
        title=title,
        author=author,
        url=url,
        created_at=created_at,
        last_modified=last_modified,
        language=language,
        chunk_index=chunk_index,
        category=category,
        dataset_id=dataset_id,
        content_type=content_type,
        section_path=section_path,
        code_language=code_language,
        table_headers=list(table_headers) if table_headers is not None else None,
        attachment_name=attachment_name,
        source_anchor=source_anchor,
        parent_chunk_id=parent_chunk_id,
        vision_generated=bool(vision_generated),
        vision_description=vision_description,
        sensitive_field_ids=list(sensitive_field_ids) if sensitive_field_ids is not None else None,
        tenant_id=tenant_id,
        allowed_roles=list(allowed_roles) if allowed_roles is not None else None,
        classification=classification,
        status=status,
        document_version=document_version,
        effective_from=effective_from,
        trust_level=trust_level,
        doc_source_type=doc_source_type,
        supersedes_source=supersedes_source,
        page=page,
    )
    return chunk_id, content, metadata


def _tokenize(text: str) -> list[str]:
    r"""Split `text` into lowercase word tokens for BM25.

    Uses `\\w+` (word characters: letters, digits, underscore) rather
    than a plain whitespace split, so punctuation attached to a token
    (e.g. JSON's `"maximum_wait_minutes":`, or a trailing period in
    prose) doesn't prevent it from matching a plain-word query term.
    Still no stemming/lemmatization. Only exact (post-punctuation-
    stripping) token matches.

    Parameters
    ----------
    text : str
        Raw text to tokenize.

    Returns
    -------
    list[str]
        Lowercase word tokens, in order.
    """
    return _TOKEN_RE.findall(text.lower())


def rank_keyword_matches(
    tokenized_corpus: list[list[str]], query_tokens: list[str], chunk_ids: list[str]
) -> list[tuple[int, float]]:
    """Rank corpus rows by BM25, keeping only rows that genuinely match the query.

    A row is kept only if it contains at least one query term, so a row with
    no match never earns a reciprocal-rank-fusion rank. When the query has a
    term that occurs in at most half the rows, a row must contain one of
    those terms: matches only on words common to most of the corpus carry no
    signal. The BM25 score only orders the kept rows (it can be negative in
    a tiny corpus where a term is in every row). Ties break by `chunk_id`,
    matching dense search's `ORDER BY embedding <=> ..., chunk_id ASC`.

    Parameters
    ----------
    tokenized_corpus : list[list[str]]
        Tokens of each row, in row order.
    query_tokens : list[str]
        Query tokens.
    chunk_ids : list[str]
        Each row's `chunk_id`, for deterministic tie-breaking.

    Returns
    -------
    list[tuple[int, float]]
        `(row_index, score)` pairs, best first.
    """
    if not tokenized_corpus or not query_tokens:
        return []
    scores = BM25Okapi(tokenized_corpus).get_scores(query_tokens)
    token_sets = [set(tokens) for tokens in tokenized_corpus]
    terms = set(query_tokens)
    half = len(token_sets) / 2
    specific = {term for term in terms if sum(term in ts for ts in token_sets) <= half}
    required = specific or terms
    eligible = [i for i in range(len(token_sets)) if token_sets[i] & required]
    eligible.sort(key=lambda i: (-scores[i], chunk_ids[i]))
    return [(i, float(scores[i])) for i in eligible]


class PgVectorStore(VectorStore):
    """v1 VectorStore backend: Postgres + the pgvector extension."""

    def __init__(
        self,
        dsn: str,
        documents_table: str = "documents",
        chunks_table: str = "chunks",
        distance_metric: str = "cosine",
        minconn: int = 1,
        maxconn: int = 5,
        cross_tenant_support_roles: list[str] | None = None,
        connect_timeout_seconds: int = 5,
        statement_timeout_ms: int = 30_000,
        coordination_maxconn: int = 4,
    ) -> None:
        """Open a threaded connection pool against `dsn`.

        Parameters
        ----------
        dsn : str
            Postgres connection string.
        documents_table : str, optional
            Name of the documents table, by default ``"documents"``.
        chunks_table : str, optional
            Name of the chunks table, by default ``"chunks"``.
        distance_metric : str, optional
            One of ``"cosine"``, ``"l2"``, ``"inner_product"``, by default
            ``"cosine"``.
        minconn : int, optional
            Minimum pooled connections, by default 1.
        maxconn : int, optional
            Maximum pooled connections, by default 5.
        cross_tenant_support_roles : list[str] | None, optional
            Server policy for `build_authorization_where_clause`, by
            default `["techfusion_support"]` when omitted.
        connect_timeout_seconds : int, optional
            `psycopg2.connect`'s `connect_timeout`, in seconds, by default
            5. Bounds how long opening a new pooled connection can block.
        statement_timeout_ms : int, optional
            Postgres's own `statement_timeout`, in milliseconds, applied
            via `options='-c statement_timeout=<ms>'` on every new
            connection, by default 30000. Bounds how long any single query
            can hold a pooled connection open.
        coordination_maxconn : int, optional
            Size of the separate pool that holds graph projection locks, by
            default 4. Also the most graph projections that run at once;
            further ones wait for a slot. Keeps long-held locks from
            draining the main pool.
        """
        self._documents_table = documents_table
        self._chunks_table = chunks_table
        self._distance_op = _DISTANCE_OPERATORS[distance_metric]
        self._dsn = dsn
        self._connect_timeout_seconds = connect_timeout_seconds
        self._pool = ThreadedConnectionPool(
            minconn,
            maxconn,
            dsn,
            connect_timeout=connect_timeout_seconds,
            options=f"-c statement_timeout={statement_timeout_ms}",
        )
        # Lock waits on this pool may outlast statement_timeout, so it is disabled.
        self._coordination_pool = ThreadedConnectionPool(
            0,
            coordination_maxconn,
            dsn,
            connect_timeout=connect_timeout_seconds,
            options="-c statement_timeout=0",
        )
        self._coordination_slots = threading.BoundedSemaphore(coordination_maxconn)
        self._cross_tenant_support_roles = (
            cross_tenant_support_roles
            if cross_tenant_support_roles is not None
            else ["techfusion_support"]
        )

    @contextmanager
    def _connection(self) -> Iterator[PgConnection]:
        """Check out a pooled connection, guaranteeing it's always returned.

        `register_vector(conn)` runs inside the try/finally, so a failure
        registering the vector type adapter still returns the connection
        to the pool.

        Yields
        ------
        PgConnection
            A pooled connection with the pgvector type adapter registered.
        """
        conn = self._pool.getconn()
        try:
            register_vector(conn)
            yield conn
        finally:
            self._pool.putconn(conn)

    def health_check(self) -> bool:
        """See `VectorStore.health_check`."""
        try:
            with self._connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
            return True
        except Exception:
            return False

    def get_or_create_document_id(
        self,
        source: str,
        checksum: str,
        dataset_id: str,
        pipeline_fingerprint: str | None = None,
    ) -> tuple[str, bool]:
        """See `VectorStore.get_or_create_document_id`.

        Resolves (or creates) the document_id atomically and race-safely:
        `INSERT ... ON CONFLICT (source, dataset_id) DO NOTHING` means two
        concurrent first-time callers for the same brand-new
        `(source, dataset_id)` both resolve to the SAME winning
        document_id, instead of the loser raising an unhandled
        `UniqueViolation` from a bare `SELECT`-then-`INSERT`.

        Deliberately does NOT persist the real `checksum` here (a brand
        new row is inserted with the `_PENDING_CHECKSUM` sentinel, not
        `checksum` itself; an existing row's checksum is only read, never
        written). The real checksum is only ever committed by
        `replace_document_chunks`, in the same transaction as the chunks
        it belongs to -- see that method's docstring for the corruption
        this closes (a checksum committed standalone, ahead of chunks that
        then fail to write, used to leave `changed` reading `False`
        forever on retry).
        """
        candidate_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"""INSERT INTO {self._documents_table}
                        (document_id, source, dataset_id, checksum,
                         created_at, last_modified)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (source, dataset_id) DO NOTHING
                        RETURNING document_id, checksum, pipeline_fingerprint""",
                    (candidate_id, source, dataset_id, _PENDING_CHECKSUM, now, now),
                )
                row = cur.fetchone()
                if row is None:
                    cur.execute(
                        f"""SELECT document_id, checksum, pipeline_fingerprint
                            FROM {self._documents_table}
                            WHERE source = %s AND dataset_id = %s""",
                        (source, dataset_id),
                    )
                    row = cur.fetchone()
                # The fallback SELECT above only runs after the INSERT hit
                # ON CONFLICT, meaning a row for (source, dataset_id)
                # definitely exists; a still-empty result would indicate a
                # concurrent delete racing this call, which this codebase
                # has no code path for during normal ingestion.
                assert row is not None, (
                    f"documents row for (source={source!r}, dataset_id={dataset_id!r}) "
                    "vanished between the conflicting INSERT and the fallback SELECT"
                )
                document_id, existing_checksum, existing_fingerprint = row
                changed = existing_checksum != checksum or (
                    pipeline_fingerprint is not None
                    and existing_fingerprint != pipeline_fingerprint
                )
                return str(document_id), changed

    def _stored_governance(self, cur: Any, document_id: str) -> DocumentGovernance | None:
        """Read the recorded governance, falling back to the first chunk for unbackfilled rows."""
        cur.execute(
            f"""SELECT d.governance_recorded, d.owner_tenant_id, d.allowed_roles,
                    d.classification, c.document_id IS NOT NULL,
                    c.tenant_id, c.allowed_roles, c.classification
                FROM {self._documents_table} d
                LEFT JOIN LATERAL (
                    SELECT document_id, tenant_id, allowed_roles, classification
                    FROM {self._chunks_table}
                    WHERE document_id = d.document_id
                    ORDER BY chunk_index LIMIT 1
                ) c ON TRUE
                WHERE d.document_id = %s""",
            (document_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        recorded, owner, roles, classification, has_chunk, c_owner, c_roles, c_class = row
        if recorded:
            return DocumentGovernance(
                tenant_id=owner, allowed_roles=roles, classification=classification
            )
        if has_chunk:
            return DocumentGovernance(
                tenant_id=c_owner, allowed_roles=c_roles, classification=c_class
            )
        return DocumentGovernance(tenant_id=owner) if owner is not None else None

    def get_document_owner_tenant_id(self, document_id: str) -> str | None:
        """See `VectorStore.get_document_owner_tenant_id`."""
        stored = self.get_document_governance_record(document_id)
        return stored.tenant_id if stored is not None else None

    def get_document_governance_record(self, document_id: str) -> DocumentGovernance | None:
        """See `VectorStore.get_document_governance_record`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                return self._stored_governance(cur, document_id)

    def set_document_governance(
        self, document_id: str, governance: DocumentGovernance, *, actor: str, reason: str
    ) -> tuple[DocumentGovernance | None, DocumentGovernance]:
        """See `VectorStore.set_document_governance`.

        Holds the document's graph projection lock, so an in-flight
        projection finishes first and cannot certify the old governance
        after the change.
        """
        if not actor.strip() or not reason.strip():
            raise ValueError("actor and reason are required for a governance change")
        with self.graph_projection_lock(document_id), self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT 1 FROM {self._documents_table} WHERE document_id = %s FOR UPDATE",
                    (document_id,),
                )
                if cur.fetchone() is None:
                    raise KeyError(document_id)
                previous = self._stored_governance(cur, document_id)
                cur.execute(
                    f"""UPDATE {self._documents_table}
                        SET owner_tenant_id = %s, allowed_roles = %s, classification = %s,
                            governance_recorded = TRUE, graph_checksum = NULL
                        WHERE document_id = %s""",
                    (
                        governance.tenant_id,
                        governance.allowed_roles,
                        governance.classification,
                        document_id,
                    ),
                )
                cur.execute(
                    f"""UPDATE {self._chunks_table}
                        SET tenant_id = %s, allowed_roles = %s, classification = %s
                        WHERE document_id = %s""",
                    (
                        governance.tenant_id,
                        governance.allowed_roles,
                        governance.classification,
                        document_id,
                    ),
                )
                cur.execute(
                    f"""INSERT INTO {GOVERNANCE_AUDIT_TABLE}
                        (document_id, actor, reason, previous, new)
                        VALUES (%s, %s, %s, %s, %s)""",
                    (
                        document_id,
                        actor,
                        reason,
                        json.dumps(previous.model_dump()) if previous else None,
                        json.dumps(governance.model_dump()),
                    ),
                )
        log_audit_event(
            "document_governance_changed",
            document_id=document_id,
            changed_fields=[
                f
                for f in GOVERNANCE_FIELDS
                if previous is None or getattr(previous, f) != getattr(governance, f)
            ],
        )
        return previous, governance

    def delete_chunks_by_document_id(self, document_id: str) -> None:
        """See `VectorStore.delete_chunks_by_document_id`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._chunks_table} WHERE document_id = %s",
                    (document_id,),
                )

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
        """See `VectorStore.replace_document_chunks`.

        Commits the document's checksum, deletes its old chunks, and
        inserts its new ones in ONE transaction (one pooled connection,
        one `with conn:` scope), closing the CRITICAL data-loss bug this
        was written to fix: previously, `get_or_create_document_id`
        committed the new checksum in its own, already-closed transaction,
        and chunk embedding/deletion/insertion happened afterward across
        separate transactions of their own. A failure anywhere in that
        window (an embedder OOM, a dropped DB connection, a killed
        process) left `documents.checksum` already advanced to the new
        value while `chunks` held stale or zero rows for that document --
        and because the checksum already matched, every subsequent
        re-ingestion attempt (including a deliberate retry) saw
        `changed=False` and silently skipped rewriting chunks forever.

        With this method as the only place `checksum` is ever durably
        written (see `get_or_create_document_id`'s docstring), a failure
        at any point in this transaction rolls back the checksum update
        together with the chunk delete/insert, so `documents.checksum`
        never advances past what `chunks` actually holds. The next
        `get_or_create_document_id` call correctly reports `changed=True`
        again and the write is retried, rather than being silently and
        permanently skipped.

        The `documents` row is locked first (`FOR UPDATE`), so concurrent
        replacements of one document serialize, and governance is resolved
        against what the previous writer committed.
        """
        now = datetime.now(UTC)
        if governance is None:
            first = chunks[0].metadata if chunks else None
            governance = DocumentGovernance(
                tenant_id=first.tenant_id if first else None,
                allowed_roles=first.allowed_roles if first else None,
                classification=first.classification if first else None,
            )
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT 1 FROM {self._documents_table} WHERE document_id = %s FOR UPDATE",
                    (document_id,),
                )
                stored = self._stored_governance(cur, document_id)
                effective = resolve_document_governance(
                    document_id, stored, governance, on_tenant_mismatch
                )
                cur.execute(
                    f"""UPDATE {self._documents_table}
                        SET checksum = %s, last_modified = %s, pipeline_fingerprint = %s,
                            owner_tenant_id = %s, allowed_roles = %s, classification = %s,
                            governance_recorded = TRUE
                        WHERE document_id = %s""",
                    (
                        checksum,
                        now,
                        pipeline_fingerprint,
                        effective.tenant_id,
                        effective.allowed_roles,
                        effective.classification,
                        document_id,
                    ),
                )
                cur.execute(
                    f"DELETE FROM {self._chunks_table} WHERE document_id = %s",
                    (document_id,),
                )
                if chunks:
                    psycopg2.extras.execute_values(
                        cur,
                        _INSERT_CHUNKS_SQL_TEMPLATE.format(chunks_table=self._chunks_table),
                        _chunk_rows(apply_governance(chunks, effective)),
                    )
        preserved = [
            f for f in GOVERNANCE_FIELDS if getattr(governance, f) != getattr(effective, f)
        ]
        if preserved:
            log_audit_event(
                "ingest_governance_preserved", document_id=document_id, preserved_fields=preserved
            )
        return effective

    def delete_document(self, document_id: str) -> None:
        """See `VectorStore.delete_document`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._documents_table} WHERE document_id = %s",
                    (document_id,),
                )

    def delete_dataset(self, dataset_id: str) -> None:
        """See `VectorStore.delete_dataset`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._documents_table} WHERE dataset_id = %s",
                    (dataset_id,),
                )

    def list_document_sources(self, dataset_id: str) -> list[str]:
        """See `VectorStore.list_document_sources`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source FROM {self._documents_table} WHERE dataset_id = %s",
                (dataset_id,),
            )
            return [row[0] for row in cur.fetchall()]

    def delete_documents_by_source(self, dataset_id: str, sources: list[str]) -> int:
        """See `VectorStore.delete_documents_by_source`."""
        if not sources:
            return 0
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"""DELETE FROM {self._documents_table}
                        WHERE dataset_id = %s AND source = ANY(%s)""",
                    (dataset_id, sources),
                )
                return cur.rowcount

    def count_chunks_by_document(self, dataset_id: str) -> dict[str, int]:
        """See `VectorStore.count_chunks_by_document`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""SELECT document_id, COUNT(*) FROM {self._chunks_table}
                    WHERE dataset_id = %s GROUP BY document_id""",
                (dataset_id,),
            )
            return {str(document_id): count for document_id, count in cur.fetchall()}

    def list_document_versions(self, dataset_id: str | None) -> list[DocumentVersionInfo]:
        """See `VectorStore.list_document_versions`.

        Reads only each document's first chunk: every chunk of a document is
        written from one `RawDocument` in one transaction, so they share
        these fields, and this avoids de-duplicating every chunk row.
        """
        scope_sql, params = ("AND dataset_id = %s", (dataset_id,)) if dataset_id else ("", ())
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""SELECT document_id, source, status, document_version,
                        effective_from, supersedes_source, tenant_id, dataset_id
                    FROM {self._chunks_table}
                    WHERE chunk_index = 0 {scope_sql}""",
                params,
            )
            rows = cur.fetchall()
        return [
            DocumentVersionInfo(
                document_id=str(document_id),
                source=source,
                status=status,
                document_version=document_version,
                effective_from=effective_from,
                supersedes_source=supersedes_source,
                tenant_id=tenant_id,
                dataset_id=row_dataset_id,
            )
            for (
                document_id,
                source,
                status,
                document_version,
                effective_from,
                supersedes_source,
                tenant_id,
                row_dataset_id,
            ) in rows
        ]

    def count_chunks_by_content_type(self, dataset_id: str) -> dict[str, int]:
        """See `VectorStore.count_chunks_by_content_type`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""SELECT content_type, COUNT(*) FROM {self._chunks_table}
                    WHERE dataset_id = %s GROUP BY content_type""",
                (dataset_id,),
            )
            return {(content_type or "prose"): count for content_type, count in cur.fetchall()}

    def get_document_checksums(self, dataset_id: str) -> dict[str, str]:
        """See `VectorStore.get_document_checksums`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source, checksum FROM {self._documents_table} WHERE dataset_id = %s",
                (dataset_id,),
            )
            return dict(cur.fetchall())

    def get_graph_checksum(self, document_id: str) -> str | None:
        """See `VectorStore.get_graph_checksum`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT graph_checksum FROM {self._documents_table} WHERE document_id = %s",
                (document_id,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def set_graph_checksum(
        self,
        document_id: str,
        checksum: str,
        *,
        pipeline_fingerprint: str | None = None,
        graph_revision: str | None = None,
    ) -> None:
        """See `VectorStore.set_graph_checksum`."""
        sql = (
            f"UPDATE {self._documents_table} SET graph_checksum = %s "
            "WHERE document_id = %s AND checksum = %s"
        )
        params: list[Any] = [graph_revision or checksum, document_id, checksum]
        if pipeline_fingerprint is not None:
            sql += " AND pipeline_fingerprint = %s"
            params.append(pipeline_fingerprint)
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(sql, params)

    def get_document_revision(self, document_id: str) -> tuple[str, str | None] | None:
        """See `VectorStore.get_document_revision`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT checksum, pipeline_fingerprint FROM {self._documents_table} "
                "WHERE document_id = %s",
                (document_id,),
            )
            row = cur.fetchone()
        return (row[0], row[1]) if row else None

    @contextmanager
    def graph_projection_lock(self, document_id: str) -> Iterator[None]:
        """See `VectorStore.graph_projection_lock`.

        A session-level Postgres advisory lock on a connection from the
        coordination pool, so a long projection never holds a main-pool
        connection. Waits for a free slot rather than failing when every
        slot is in use. If unlocking fails, the connection is closed
        instead of returned, which also releases the lock.
        """
        key = f"graph-projection:{document_id}"
        with self._coordination_slots:
            conn = self._coordination_pool.getconn()
            healthy = False
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
                conn.commit()
                try:
                    yield
                finally:
                    with conn.cursor() as cur:
                        cur.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))
                    conn.commit()
                    healthy = True
            finally:
                self._coordination_pool.putconn(conn, close=not healthy)

    @contextmanager
    def document_install_lock(self, document_id: str) -> Iterator[str | None]:
        """See `VectorStore.document_install_lock`.

        A transaction-level advisory lock, so it is released at commit or
        when the connection drops.
        """
        key = f"document-install:{document_id}"
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
                cur.execute(
                    f"SELECT checksum FROM {self._documents_table} WHERE document_id = %s",
                    (document_id,),
                )
                row = cur.fetchone()
                yield row[0] if row else None

    @contextmanager
    def exclusive_lease(self, name: str) -> Iterator[bool]:
        """See `VectorStore.exclusive_lease`.

        A session-level advisory lock on its own connection, outside both
        pools. Closing the connection releases it, so a crashed holder
        never leaves a lease behind and no stale-lease takeover exists.
        """
        conn = psycopg2.connect(self._dsn, connect_timeout=self._connect_timeout_seconds)
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (name,))
                row = cur.fetchone()
            yield bool(row and row[0])
        finally:
            conn.close()

    def get_document_pipeline_fingerprints(self, dataset_id: str) -> dict[str, str | None]:
        """See `VectorStore.get_document_pipeline_fingerprints`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source, pipeline_fingerprint FROM {self._documents_table} "
                "WHERE dataset_id = %s",
                (dataset_id,),
            )
            return dict(cur.fetchall())

    def clear_graph_checksums(self, dataset_id: str) -> None:
        """See `VectorStore.clear_graph_checksums`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {self._documents_table} SET graph_checksum = NULL "
                    "WHERE dataset_id = %s",
                    (dataset_id,),
                )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """See `VectorStore.add_chunks`."""
        if not chunks:
            return
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    _INSERT_CHUNKS_SQL_TEMPLATE.format(chunks_table=self._chunks_table),
                    _chunk_rows(chunks),
                )

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
        auth: AuthorizationContext | None = None,
    ) -> list[SearchResult]:
        """See `VectorStore.search`."""
        where_sql, filter_params = _build_where_clause(filters)
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses(where_sql, auth_sql)
        params: list[Any] = [
            query_embedding,
            *filter_params,
            *auth_params,
            query_embedding,
            top_k,
        ]

        sql = f"""
            SELECT {_METADATA_COLUMNS},
                   embedding {self._distance_op} %s::vector AS distance
            FROM {self._chunks_table}
            {where_sql}
            ORDER BY embedding {self._distance_op} %s::vector, chunk_id ASC
            LIMIT %s
        """

        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        results = []
        for row in rows:
            *metadata_row, distance = row
            chunk_id, content, metadata = _row_to_metadata(tuple(metadata_row))
            chunk = Chunk(id=chunk_id, content=content, metadata=metadata)
            score = 1.0 - distance if self._distance_op == "<=>" else -distance
            results.append(SearchResult(chunk=chunk, score=score))
        return results

    def search_keyword(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        auth: AuthorizationContext | None = None,
    ) -> list[SearchResult]:
        """See `VectorStore.search_keyword`.

        Builds a fresh in-memory `rank_bm25.BM25Okapi` index per call over
        the filtered chunk content fetched via SQL; no persistent index or
        cache. See `_tokenize` for tokenization behavior.
        """
        where_sql, filter_params = _build_where_clause(filters)
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses(where_sql, auth_sql)
        # ORDER BY chunk_id, mirroring dense search's own tie-break
        # (ORDER BY embedding <=> ..., chunk_id ASC): without it, a tied
        # BM25 score's rank depends on whatever order Postgres happens to
        # return rows in, which is not guaranteed stable across a reload
        # or a query-plan change, for identical config and corpus.
        sql = f"SELECT {_METADATA_COLUMNS} FROM {self._chunks_table} {where_sql} ORDER BY chunk_id"

        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, [*filter_params, *auth_params])
            rows = cur.fetchall()

        if not rows:
            return []

        unpacked = [_row_to_metadata(row) for row in rows]
        ranked = rank_keyword_matches(
            [_tokenize(content) for _, content, _ in unpacked],
            _tokenize(query),
            [chunk_id for chunk_id, _, _ in unpacked],
        )
        results = []
        for i, score in ranked[:top_k]:
            chunk_id, content, metadata = unpacked[i]
            chunk = Chunk(id=chunk_id, content=content, metadata=metadata)
            results.append(SearchResult(chunk=chunk, score=score))
        return results

    def count_excluded_by_authorization(
        self, filters: dict[str, Any] | None, auth: AuthorizationContext
    ) -> int:
        """See `VectorStore.count_excluded_by_authorization`.

        Two lightweight `SELECT COUNT(*)` queries over the same pooled
        connection: one with only `filters` applied, one with `filters`
        plus the authorization predicate. Never fetches or ranks rows.
        """
        where_sql, filter_params = _build_where_clause(filters)
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        restricted_sql = _combine_where_clauses(where_sql, auth_sql)

        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self._chunks_table} {where_sql}", filter_params)
            unrestricted_row = cur.fetchone()
            unrestricted_count = unrestricted_row[0] if unrestricted_row else 0
            cur.execute(
                f"SELECT COUNT(*) FROM {self._chunks_table} {restricted_sql}",
                [*filter_params, *auth_params],
            )
            restricted_row = cur.fetchone()
            restricted_count = restricted_row[0] if restricted_row else 0
        return max(unrestricted_count - restricted_count, 0)

    def get_chunks_by_ids(
        self,
        chunk_ids: list[str],
        dataset_id: str | None,
        auth: AuthorizationContext | None = None,
    ) -> list[Chunk]:
        """See `VectorStore.get_chunks_by_ids`."""
        if not chunk_ids:
            return []
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses(
            "WHERE chunk_id = ANY(%s) AND dataset_id IS NOT DISTINCT FROM %s", auth_sql
        )
        sql = f"SELECT {_METADATA_COLUMNS} FROM {self._chunks_table} {where_sql}"
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, [chunk_ids, dataset_id, *auth_params])
            rows = cur.fetchall()
        return [
            Chunk(id=chunk_id, content=content, metadata=metadata)
            for chunk_id, content, metadata in (_row_to_metadata(row) for row in rows)
        ]

    def get_document_governance(
        self, document_ids: list[str], dataset_id: str, auth: AuthorizationContext | None = None
    ) -> dict[str, ChunkMetadata]:
        """See `VectorStore.get_document_governance`."""
        unique_ids = sorted({doc_id for doc_id in document_ids if doc_id})
        if not unique_ids:
            return {}
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses(
            "WHERE document_id::text = ANY(%s) AND dataset_id = %s", auth_sql
        )
        sql = f"""SELECT DISTINCT ON (document_id) {_METADATA_COLUMNS} FROM {self._chunks_table}
            {where_sql}
            ORDER BY document_id, chunk_index"""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, [unique_ids, dataset_id, *auth_params])
            rows = cur.fetchall()
        return {metadata.document_id: metadata for _, _, metadata in map(_row_to_metadata, rows)}

    def get_document_checksums_by_id(
        self, document_ids: list[str], dataset_id: str
    ) -> dict[str, str]:
        """See `VectorStore.get_document_checksums_by_id`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT document_id::text, checksum FROM {self._documents_table} "
                "WHERE document_id::text = ANY(%s) AND dataset_id = %s",
                (sorted(set(document_ids)), dataset_id),
            )
            return dict(cur.fetchall())

    def get_chunks_by_section(
        self,
        document_id: str,
        section_path: str | None,
        dataset_id: str | None,
        auth: AuthorizationContext | None = None,
    ) -> list[Chunk]:
        """See `VectorStore.get_chunks_by_section`."""
        section_clause = "section_path = %s" if section_path is not None else "section_path IS NULL"
        base_sql = f"document_id = %s AND {section_clause} AND dataset_id IS NOT DISTINCT FROM %s"
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses(f"WHERE {base_sql}", auth_sql)
        sql = f"""SELECT {_METADATA_COLUMNS} FROM {self._chunks_table}
            {where_sql}
            ORDER BY chunk_index"""
        params: list[Any] = (
            [document_id, section_path] if section_path is not None else [document_id]
        )
        params.append(dataset_id)
        params.extend(auth_params)
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            Chunk(id=chunk_id, content=content, metadata=metadata)
            for chunk_id, content, metadata in (_row_to_metadata(row) for row in rows)
        ]

    def get_chunks_by_source(
        self,
        source: str,
        dataset_id: str,
        auth: AuthorizationContext | None = None,
        limit: int | None = None,
    ) -> list[Chunk]:
        """See `VectorStore.get_chunks_by_source`."""
        auth_sql, auth_params = build_authorization_where_clause(
            auth, self._cross_tenant_support_roles
        )
        where_sql = _combine_where_clauses("WHERE source = %s AND dataset_id = %s", auth_sql)
        limit_sql = " LIMIT %s" if limit is not None else ""
        sql = f"""SELECT {_METADATA_COLUMNS} FROM {self._chunks_table}
            {where_sql}
            ORDER BY chunk_index{limit_sql}"""
        params: list[Any] = [source, dataset_id, *auth_params]
        if limit is not None:
            params.append(limit)
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            Chunk(id=chunk_id, content=content, metadata=metadata)
            for chunk_id, content, metadata in (_row_to_metadata(row) for row in rows)
        ]

    def get_cached_image_description(
        self, image_checksum: str, provider: str, model_name: str, prompt_version: str
    ) -> str | None:
        """See `VectorStore.get_cached_image_description`."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """SELECT description FROM image_description_cache
                    WHERE image_checksum = %s AND provider = %s
                        AND model_name = %s AND prompt_version = %s""",
                (image_checksum, provider, model_name, prompt_version),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def cache_image_description(
        self,
        image_checksum: str,
        source_path: str,
        provider: str,
        model_name: str,
        prompt_version: str,
        description: str,
    ) -> None:
        """See `VectorStore.cache_image_description`."""
        with self._connection() as conn:
            with conn, conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO image_description_cache
                        (image_checksum, source_path, provider, model_name,
                         prompt_version, description)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (image_checksum, provider, model_name, prompt_version)
                        DO UPDATE SET
                            source_path = EXCLUDED.source_path,
                            description = EXCLUDED.description""",
                    (
                        image_checksum,
                        source_path,
                        provider,
                        model_name,
                        prompt_version,
                        description,
                    ),
                )
