"""Agent run state: only what the bounded graph driver needs, nothing more.

Deliberately excludes raw JWT tokens and other unrestricted sensitive
data. Identity is carried only as an already-verified
`AuthorizationContext`, never a `VerifiedIdentity`/raw `sub` claim.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from rag.context.types import ConversationTurn
from rag.mcp.business.schemas import CaseApproval
from rag.retrieval.authorization import AuthorizationContext
from rag.schemas import SearchResult


class Citation(BaseModel):
    """One retrieved-chunk citation surfaced in an agent run's final answer.

    Mirrors `api.routers.query.SourceItem`'s shape so the API layer can
    convert between them without reshaping data; kept as a separate model
    here so `rag.agent` never imports from `rag.api` (agent logic sits
    below the API boundary, not beside it).
    """

    chunk_id: str
    document_id: str
    source: str
    category: str | None = None
    score: float | None = None
    content_type: str | None = None
    section_path: str | None = None
    page: int | None = None
    attachment_name: str | None = None
    source_anchor: str | None = None
    vision_generated: bool = False
    origin: Literal["retrieved", "expanded", "tool_fetched", "mcp_remote", "graph"] = "retrieved"


class NodeInvocationTiming(BaseModel):
    """One graph-node call's timing, split into LLM-inference time and everything else.

    `llm_ms`/`overhead_ms` are `None` for a node that makes no direct LLM
    call (`tool_execute`). Deliberately not `0.0`, which would misread
    as "an LLM call happened and took no time."

    Attributes
    ----------
    total_ms : float
        Total wall-clock time for this node invocation.
    llm_ms : float | None
        The portion of `total_ms` spent inside `LLM.generate()` calls,
        summed across any JSON-parse retries made this invocation.
    overhead_ms : float | None
        `total_ms - llm_ms`: JSON parsing/validation, prompt-template
        rendering, and any other node-local work that isn't the model
        call itself.
    """

    total_ms: float
    llm_ms: float | None = None
    overhead_ms: float | None = None


class ToolCallRecord(BaseModel):
    """One tool dispatch's outcome, for observability and bounding.

    `args` holds only the validated, LLM-writable fields actually passed
    to the tool (see `rag.agent.tool_schemas`). Never `auth`/`tenant_id`/
    `roles`, which are never LLM-writable in the first place.
    `chunk_id_shown_in_evidence` is set for a validated `get_related_context`
    call, from the evidence summary the model saw when it chose that id.
    """

    tool_name: Literal[
        "search_knowledge_base",
        "get_document",
        "get_latest_document",
        "get_related_context",
        "get_customer_case",
        "get_case_status",
        "update_case_status",
        "search_knowledge_graph",
        "get_entity",
        "get_neighbors",
        "find_dependency_path",
    ]
    args: dict[str, Any] = Field(default_factory=dict)
    result_count: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: str | None = None
    chunk_id_shown_in_evidence: bool | None = None


class AgentState(BaseModel):
    """Mutable state threaded through the hand-rolled agent graph driver.

    Attributes
    ----------
    tool_selection_parse_failures : int
        Tool-select decisions that stayed unparsable after every retry. Each
        one ends the tool loop, so no `ToolCallRecord` exists for it.
    repeated_tool_proposals : int
        Tool proposals rejected for exactly repeating an earlier call this run.
    original_query : str
        The user's original question, unmodified.
    authorization_context : AuthorizationContext | None
        The caller's verified identity/date context, set once by the API
        router before the graph runs and never reconstructed from
        anything LLM-derived. Carries no raw credential.
    filters : dict[str, Any] | None
        Exact-match retrieval filters (notably `dataset_id`, the hard
        dataset namespace boundary), set once from the request and never
        mutated by any LLM decision.
    case_approvals : list[CaseApproval]
        Pre-authorized `(case_id, new_status)` pairs for the
        `update_case_status` write-action tool, set once by the API
        router from a role-gated request field and never derived from
        anything LLM-produced. Empty unless the caller's verified
        identity holds an `mcp.business_actions.approval_roles` role.
    authorized_case_actions : list[CaseApproval]
        The exact `(case_id, new_status)` changes the end user's request
        authorized, set once by the API router and never derived from
        anything LLM-produced. The MCP server refuses an agent write
        outside this list and `case_approvals`.
    conversation_history : list[ConversationTurn]
        Caller-supplied prior conversation turns, set once by the API
        router from the request body and never mutated by any node.
        Consumed only by the `synthesize` node (and the `classic_rag`
        fast path), via `RetrievalPipeline.build_context_text`; the
        earlier decision prompts (`classify`/`decompose`/`tool_select`/
        `evidence_sufficiency`) deliberately stay history-free, a
        scoping decision, not an oversight: those prompts reason about
        what evidence to gather for the *current* question, which
        doesn't change based on how a prior turn was phrased.
    query_type : {"simple", "complex"} or None
        `classify_query`'s routing decision.
    subquestions : list[str]
        `decompose`'s output, bounded to a small number.
    current_query : str
        The query text the next tool call/decision should use. Starts
        as `original_query` or the first subquestion, and may be replaced
        by a reformulated query after an insufficient-evidence decision.
    retrieved_evidence : list[SearchResult]
        Accumulated evidence from every tool call so far, always passed
        through `RetrievalPipeline.sanitize_evidence` before being
        appended here.
    tool_call_history : list[ToolCallRecord]
        One record per tool dispatch, in order.
    retrieval_attempts : int
        Count of `search_knowledge_base` dispatches specifically. The
        counter `max_retrieval_attempts` bounds.
    tool_call_count : int
        Count of all tool dispatches (any tool). The counter
        `max_tool_calls` bounds.
    step_count : int
        Count of graph node executions. The counter `max_agent_steps`
        bounds.
    prompt_tokens, completion_tokens : int
        Best-effort accumulated token usage across every LLM call this
        run made. `0` for an `LLM` implementation that doesn't track
        them. On a retried decision call, only the last attempt's tokens
        are counted, since the tracking attribute is overwritten per
        call rather than accumulated; a documented undercount, not a
        crash risk.
    evidence_sufficient : bool | None
        `evaluate_evidence`'s most recent decision.
    final_answer : str | None
        The synthesized (or insufficient-evidence) answer text.
    citations : list[Citation]
        Sources backing `final_answer`.
    termination_reason : str or None
        Why the run stopped; `None` only while still in progress.
    node_timings_ms : dict[str, list[NodeInvocationTiming]]
        Every node invocation's timing, keyed by node name (`classify`/
        `decompose`/`tool_select`/`tool_execute`/`evidence_sufficiency`/
        `synthesize`). A list, not a single value, because
        `tool_select`/`tool_execute`/`evidence_sufficiency` can run more
        than once per request (the bounded retry loop). Both individual
        invocation timing and aggregate-across-invocations timing are
        derivable from this, never just the aggregate. Populated by
        `rag.agent.graph`'s node-timing wrapper, not by node functions
        themselves.
    node_token_usage : dict[str, dict[str, int]]
        Per-node-type `{"prompt": int, "completion": int}` token totals,
        summed across every invocation of that node type this run made.
        Same best-effort/per-call-overwrite caveat as `prompt_tokens`/
        `completion_tokens` applies per invocation.
    context_engineering : dict[str, Any] | None
        `rag.context.engine.context_engineering_summary()`'s output from
        whichever call built this run's final prompt context
        (`_synthesize` on the agent route, `pipeline.answer()`'s own
        result on the `classic_rag` route). `None` when
        `config.context.enabled=False`.
    """

    original_query: str
    authorization_context: AuthorizationContext | None = None
    filters: dict[str, Any] | None = None
    case_approvals: list[CaseApproval] = Field(default_factory=list)
    authorized_case_actions: list[CaseApproval] = Field(default_factory=list)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    query_type: Literal["simple", "complex"] | None = None
    subquestions: list[str] = Field(default_factory=list)
    current_query: str = ""
    retrieved_evidence: list[SearchResult] = Field(default_factory=list)
    tool_call_history: list[ToolCallRecord] = Field(default_factory=list)
    retrieval_attempts: int = 0
    tool_call_count: int = 0
    tool_selection_parse_failures: int = 0
    repeated_tool_proposals: int = 0
    step_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    node_timings_ms: dict[str, list[NodeInvocationTiming]] = Field(default_factory=dict)
    node_token_usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    context_engineering: dict[str, Any] | None = None
    evidence_sufficient: bool | None = None
    final_answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    termination_reason: (
        Literal[
            "synthesized",
            "max_steps",
            "max_retrieval_attempts",
            "max_tool_calls",
            "insufficient_evidence",
            "cancelled",
        ]
        | None
    ) = None
