"""`POST /agent/query`: answer a question via the bounded agentic RAG workflow.

A separate endpoint from `POST /query`, not a mode flag. Reuses, rather
than reimplements, `/query`'s exact JWT-precedence and DoS-limit logic
(`rag.api.request_auth`) and the same DI singletons (`rag.api.deps`), so
this route's identity/authorization/rate-limit/audit behavior is
byte-identical to `/query`'s.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from starlette.applications import Starlette

from rag.agent.graph import run_agent
from rag.agent.state import AgentState, ToolCallRecord
from rag.agent.tool_schemas import REMOTE_MCP_TOOL_NAMES
from rag.api.auth import VerifiedIdentity
from rag.api.deps import (
    get_config,
    get_current_identity,
    get_embedder,
    get_graph_client,
    get_graph_retriever,
    get_llm,
    get_mcp_asgi_app,
    get_rate_limiter,
    get_retrieval_pipeline,
    get_vectorstore,
)
from rag.api.request_auth import (
    build_authorization_context,
    enforce_case_approval_limits,
    enforce_dataset_scope,
    enforce_dos_limits,
    enforce_history_limits,
    resolve_authorized_case_actions,
    resolve_case_approvals,
)
from rag.api.routers.query import SourceItem
from rag.config import AppConfig
from rag.context.types import ConversationTurn
from rag.embedders.base import Embedder
from rag.generation.base import LLM
from rag.graph.client import Neo4jClient
from rag.graph.retrieval import GraphRetriever
from rag.logging_config import get_request_id
from rag.mcp.business.schemas import MAX_CASE_APPROVALS, CaseApproval
from rag.retrieval.pipeline import RetrievalPipeline
from rag.vectorstore.base import VectorStore

router = APIRouter()
_limiter = get_rate_limiter()


class AgentQueryRequest(BaseModel):
    """Request body for `POST /agent/query`.

    Same identity-claim precedence as `QueryRequest` (see
    `rag.api.request_auth.build_authorization_context`): `tenant_id`/
    `roles` are only trusted when no verified JWT identity is present.
    `case_approvals` is honored only when the verified caller holds an
    `mcp.business_actions.approval_roles` role (see
    `rag.api.request_auth.resolve_case_approvals`); it is silently
    dropped, not trusted, otherwise. `authorized_case_actions` names the
    exact `(case_id, new_status)` changes the caller authorizes the agent
    to make; an agent write outside it (and outside `case_approvals`) is
    refused with `outcome="action_proposed"`. It is dropped for an
    unauthenticated caller. `conversation_history` follows
    `QueryRequest`'s same caller-asserted, no-server-side-session-store
    convention (see that model's docstring and
    `rag.context.history`'s module docstring); consumed only by the
    `synthesize` node / `classic_rag` fast path, never by the earlier
    decision prompts (see `AgentState.conversation_history`).
    """

    query: str
    filters: dict[str, Any] | None = None
    tenant_id: str | None = None
    roles: list[str] | None = None
    as_of: date | None = None
    require_trust_level: str | None = None
    version_scope: Literal["current", "history"] = "current"
    case_approvals: list[CaseApproval] | None = Field(default=None, max_length=MAX_CASE_APPROVALS)
    authorized_case_actions: list[CaseApproval] | None = Field(
        default=None, max_length=MAX_CASE_APPROVALS
    )
    conversation_history: list[ConversationTurn] | None = None


class ToolCallDetail(BaseModel):
    """One tool dispatch's safe, UI-facing summary.

    Deliberately narrower than `ToolCallRecord`: never `args` or the raw
    `error` message, only name, where it ran, whether it succeeded, and
    how long it took. `execution` is derived from `REMOTE_MCP_TOOL_NAMES`,
    the same lookup `rag.agent.graph._execute_tool` uses to route the
    dispatch, not a second, independently-maintained list.
    """

    tool_name: str
    execution: Literal["local", "mcp_remote"]
    success: bool
    result_count: int
    latency_ms: float


def _tool_call_details(records: list[ToolCallRecord]) -> list[ToolCallDetail]:
    """Build the safe per-tool-call summary from the agent run's full `tool_call_history`."""
    return [
        ToolCallDetail(
            tool_name=record.tool_name,
            execution="mcp_remote" if record.tool_name in REMOTE_MCP_TOOL_NAMES else "local",
            success=record.success,
            result_count=record.result_count,
            latency_ms=record.latency_ms,
        )
        for record in records
    ]


class AgentQueryResponse(BaseModel):
    """Response body for `POST /agent/query`.

    `request_id` mirrors `QueryResponse.request_id`. `tool_calls` stays a
    bare name list for backward compatibility; `tool_call_details` is the
    richer form (see `ToolCallDetail`). `context_engineering` mirrors
    `QueryResponse.context_engineering`.
    """

    answer: str
    sources: list[SourceItem]
    route: str
    termination_reason: str | None
    steps: int
    tool_calls: list[str]
    tool_call_details: list[ToolCallDetail] = Field(default_factory=list)
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    request_id: str | None = None
    context_engineering: dict[str, Any] | None = None


def _agent_rate_limit_string() -> str:
    """Return the current `requests_per_minute` config value as a slowapi limit string.

    Reuses the same `security.rate_limit` budget as `/query`, not a
    separate agent-specific limit.
    """
    return f"{get_config().security.rate_limit.requests_per_minute}/minute"


@router.post("/agent/query", response_model=AgentQueryResponse)
@_limiter.limit(_agent_rate_limit_string)
def agent_query(
    request: Request,
    body: AgentQueryRequest,
    identity: VerifiedIdentity | None = Depends(get_current_identity),
    pipeline: RetrievalPipeline = Depends(get_retrieval_pipeline),
    vectorstore: VectorStore = Depends(get_vectorstore),
    embedder: Embedder = Depends(get_embedder),
    llm: LLM = Depends(get_llm),
    config: AppConfig = Depends(get_config),
    mcp_app: Starlette | None = Depends(get_mcp_asgi_app),
    graph_retriever: GraphRetriever | None = Depends(get_graph_retriever),
    graph_client: Neo4jClient | None = Depends(get_graph_client),
) -> AgentQueryResponse:
    """Run `body.query` through the bounded agent graph and return the answer.

    Parameters
    ----------
    request : Request
        The raw HTTP request, required by `slowapi`'s rate-limit
        decorator and passed to `get_current_identity`.
    body : AgentQueryRequest
        The query, plus optional `filters` and identity-claim fields.
    identity : VerifiedIdentity | None
        The verified caller identity, or `None` when JWT auth is disabled.
    pipeline, vectorstore, embedder, llm : injected singletons
        The same process-wide instances `/query` uses.
    config : AppConfig
        Application configuration; `config.agent` governs routing/bounds.
    mcp_app : Starlette | None
        The process-wide MCP ASGI app singleton (see
        `rag.api.deps.get_mcp_asgi_app`), threaded through to
        `run_agent` for the two remote business tools; `None` whenever
        `mcp.enabled=False`.

    Returns
    -------
    AgentQueryResponse
        The generated answer, its sources, and the route/step/tool-call
        summary. When `config.agent.enabled` is `False`, always takes the
        `"classic_rag"` route with zero extra LLM calls.
    """
    enforce_dos_limits(body.query, None, body.filters, config)
    filters = enforce_dataset_scope(body.filters, config)
    enforce_case_approval_limits(body.case_approvals, config)
    enforce_case_approval_limits(
        body.authorized_case_actions, config, field="authorized_case_actions"
    )
    enforce_history_limits(body.conversation_history, config)
    auth = build_authorization_context(
        identity,
        body.tenant_id,
        body.roles,
        body.as_of,
        body.require_trust_level,
        body.version_scope,
    )
    case_approvals = resolve_case_approvals(identity, body.case_approvals, config)
    state = AgentState(
        original_query=body.query,
        authorization_context=auth,
        filters=filters,
        case_approvals=case_approvals,
        authorized_case_actions=resolve_authorized_case_actions(
            identity, body.authorized_case_actions
        ),
        conversation_history=body.conversation_history or [],
    )
    result = run_agent(
        state,
        pipeline=pipeline,
        vectorstore=vectorstore,
        embedder=embedder,
        llm=llm,
        config=config,
        mcp_app=mcp_app,
        graph_retriever=graph_retriever,
        graph_client=graph_client,
    )
    final_state = result.state
    return AgentQueryResponse(
        answer=final_state.final_answer or "",
        sources=[
            SourceItem(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                source=c.source,
                category=c.category,
                score=c.score if c.score is not None else 0.0,
                content_type=c.content_type,
                section_path=c.section_path,
                page=c.page,
                attachment_name=c.attachment_name,
                source_anchor=c.source_anchor,
                vision_generated=c.vision_generated,
                origin=c.origin,
            )
            for c in final_state.citations
        ],
        route=result.route,
        termination_reason=final_state.termination_reason,
        steps=final_state.step_count,
        tool_calls=[record.tool_name for record in final_state.tool_call_history],
        tool_call_details=_tool_call_details(final_state.tool_call_history),
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
        total_ms=result.total_ms,
        request_id=get_request_id(),
        context_engineering=final_state.context_engineering,
    )
