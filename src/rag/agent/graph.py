"""Bounded agent orchestration for classic and agentic RAG.

The module routes simple queries to classic RAG and complex queries through
decomposition, tool use, evidence evaluation, and synthesis. Execution is
bounded by configured step, retrieval, and tool-call limits.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from rag.agent import mcp_client, tools
from rag.agent.decisions import (
    ClassifyDecision,
    DecomposeDecision,
    EvidenceSufficiencyDecision,
    ToolSelectionDecision,
    run_decision,
)
from rag.agent.events import AgentEvent, EventType
from rag.agent.state import AgentState, Citation, NodeInvocationTiming, ToolCallRecord
from rag.agent.tool_schemas import (
    GRAPH_TOOL_NAMES,
    REMOTE_MCP_TOOL_NAMES,
    TOOL_ARG_MODELS,
    WRITE_ACTION_TOOL_NAMES,
)
from rag.audit import log_audit_event
from rag.config import AgentConfig, AppConfig
from rag.embedders.base import Embedder
from rag.generation.base import LLM
from rag.graph.client import Neo4jClient
from rag.graph.retrieval import GraphRetriever
from rag.observability import metrics as observability_metrics
from rag.observability import tracing
from rag.prompts.loader import PromptTemplate, load_prompt_template
from rag.retrieval.field_policy import sanitize_redaction_markers_in_answer
from rag.retrieval.pipeline import RetrievalPipeline
from rag.schemas import DocumentVersionInfo, SearchResult
from rag.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)

_MAX_SUBQUESTIONS = 4
_EVIDENCE_SUMMARY_CHARS = 400
_TOOL_HISTORY_ARG_CHARS = 120
_REPEAT_REJECTED_NOTE = (
    "Your last proposal repeated one of these calls exactly and was rejected, because it "
    "cannot return anything new. Choose a different tool or different arguments."
)
_INSUFFICIENT_EVIDENCE_ANSWER = (
    "I don't have enough authorized, retrieved evidence to answer this question confidently."
)
_LOW_CONFIDENCE_EVIDENCE_ANSWER = (
    "I was not able to gather enough evidence to answer this question with confidence "
    "after exhausting the allowed retrieval attempts. The sources below may be partially "
    "relevant, but this should be treated as a low-confidence, unverified answer."
)

OnAgentEvent = Callable[[AgentEvent], None]


class NodeTimingStats(BaseModel):
    """Aggregate timing for one node type across every invocation a run made.

    Attributes
    ----------
    count : int
        Number of times this node ran this request.
    total_ms : float
        Sum of `total_ms` across every invocation.
    mean_ms : float
        `total_ms / count`.
    llm_ms_mean : float | None
        Mean LLM-inference-only time per invocation, or `None` for a node
        that makes no direct LLM call (`tool_execute`).
    overhead_ms_mean : float | None
        Mean non-LLM time per invocation (JSON parsing/validation/
        template rendering/tool dispatch), or `None` alongside
        `llm_ms_mean`.
    """

    count: int
    total_ms: float
    mean_ms: float
    llm_ms_mean: float | None = None
    overhead_ms_mean: float | None = None


class AgentRunResult(BaseModel):
    """Summary of one agent or classic-RAG run.

    Timing fields are exact for classic RAG. On the agent route,
    `retrieval_ms` sums tool-call latency and `generation_ms` is the
    remaining time across every LLM decision call; use `node_timings_ms`
    for a real per-node breakdown. `total_ms` is always exact.

    Attributes
    ----------
    node_timings_ms : dict[str, NodeTimingStats]
        Aggregate timing by agent node type; empty on the `"classic_rag"`
        route.
    llm_call_count : int
        Total `LLM.generate()` calls made this run.
    node_token_usage : dict[str, dict[str, int]]
        Prompt/completion token totals by node type.
    classic_sources : list[dict[str, Any]]
        Retrieved source payloads for the classic-RAG route (empty on
        `"agent"`, where the same content lives in
        `state.retrieved_evidence`).
    """

    state: AgentState
    route: Literal["classic_rag", "agent"]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    node_timings_ms: dict[str, NodeTimingStats] = Field(default_factory=dict)
    llm_call_count: int = 0
    node_token_usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    classic_sources: list[dict[str, Any]] = Field(default_factory=list)


class _TimingLLM(LLM):
    """Wrap an LLM and accumulate generation latency and call count."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self.total_llm_ms: float = 0.0
        self.call_count: int = 0

    def generate(self, system: str, user: str) -> str:
        """Time one `generate()` call and forward it unchanged."""
        t0 = time.perf_counter()
        result = self._llm.generate(system, user)
        self.total_llm_ms += (time.perf_counter() - t0) * 1000
        self.call_count += 1
        return result

    def health_check(self) -> bool:
        """Forward to the wrapped instance."""
        return self._llm.health_check()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


@lru_cache(maxsize=16)
def _load_template(path: str) -> PromptTemplate:
    """Load and cache one agent prompt template by its resolved path."""
    return load_prompt_template(path)


def tool_select_prompt_path(config: AppConfig) -> str:
    """Return the tool-selection template path these toggles actually use.

    Each combination of MCP client, business actions, and graph has its own
    static template, so the model is offered exactly the enabled tools.
    """
    agent_cfg = config.agent
    if config.mcp.client.enabled and config.mcp.business_actions.enabled:
        return (
            agent_cfg.tool_select_mcp_actions_graph_prompt_path
            if config.graph.enabled
            else agent_cfg.tool_select_mcp_actions_prompt_path
        )
    if config.mcp.client.enabled:
        return (
            agent_cfg.tool_select_mcp_graph_prompt_path
            if config.graph.enabled
            else agent_cfg.tool_select_mcp_prompt_path
        )
    if config.graph.enabled:
        return agent_cfg.tool_select_graph_prompt_path
    return agent_cfg.tool_select_prompt_path


def _load_templates(config: AppConfig) -> dict[str, PromptTemplate]:
    """Load the five agent prompt templates, choosing the `tool_select` variant from config."""
    agent_cfg = config.agent
    tool_select_path = tool_select_prompt_path(config)
    return {
        "classify": _load_template(
            str(config.agent_prompt_template_path(agent_cfg.classify_prompt_path))
        ),
        "decompose": _load_template(
            str(config.agent_prompt_template_path(agent_cfg.decompose_prompt_path))
        ),
        "tool_select": _load_template(str(config.agent_prompt_template_path(tool_select_path))),
        "evidence": _load_template(
            str(config.agent_prompt_template_path(agent_cfg.evidence_sufficiency_prompt_path))
        ),
        "synthesize": _load_template(
            str(config.agent_prompt_template_path(agent_cfg.synthesize_prompt_path))
        ),
    }


def _fitting_evidence_lines(evidence: list[SearchResult], max_chars: int) -> list[tuple[str, str]]:
    """Return `(chunk_id, rendered line)` for each evidence item that fits the decision prompt."""
    lines: list[tuple[str, str]] = []
    used = 0
    for i, r in enumerate(evidence, start=1):
        metadata = r.chunk.metadata
        source = metadata.source.replace("\\", "/")
        line = (
            f"[{i}] chunk_id={metadata.chunk_id} source={source} "
            f"origin={r.origin} content_type={metadata.content_type or 'unset'} "
            f"trust={metadata.trust_level or 'unset'}: "
            f"{r.chunk.content[:_EVIDENCE_SUMMARY_CHARS]}"
        )
        if lines and used + len(line) > max_chars:
            break
        lines.append((metadata.chunk_id, line))
        used += len(line) + 2
    return lines


def _summarize_evidence(evidence: list[SearchResult], max_chars: int = 6000) -> str:
    """Render a short, source-labeled summary of gathered evidence for a decision prompt.

    Exposes `chunk_id` and `source` so a specialized tool can be given a real
    identifier, plus `origin`, `content_type`, and `trust` for the decision.
    Sources render with forward slashes because a backslash path is invalid
    inside the model's JSON reply. No other internal metadata, such as
    document_id, dataset_id, tenant_id, or sensitive_field_ids, is exposed
    here. Items that would push the summary past `max_chars` are omitted,
    with a note in the summary and a log line, so a decision prompt cannot
    grow without bound as evidence accumulates.
    """
    if not evidence:
        return "(no evidence gathered yet)"
    lines = [line for _, line in _fitting_evidence_lines(evidence, max_chars)]
    omitted = len(evidence) - len(lines)
    if omitted:
        logger.info(
            "Agent evidence summary truncated",
            extra={"shown_items": len(lines), "omitted_items": omitted},
        )
        lines.append(f"({omitted} more evidence item(s) omitted to fit the prompt)")
    return "\n\n".join(lines)


def _summarize_tool_history(history: list[ToolCallRecord]) -> str:
    """Render the tools already called this run, with validated arguments and result counts."""
    if not history:
        return "(no tools called yet)"
    lines = []
    for record in history:
        args = ", ".join(
            f"{name}={str(value)[:_TOOL_HISTORY_ARG_CHARS]}"
            for name, value in record.args.items()
            if value is not None
        )
        outcome = f"returned {record.result_count} result(s)" if record.success else "failed"
        lines.append(f"- {record.tool_name}({args}): {outcome}")
    return "\n".join(lines)


def _accumulate_tokens(state: AgentState, llm: LLM, node: str) -> None:
    """Best-effort add the LLM's last-call token counts to the running total.

    An `LLM` implementation that doesn't track tokens contributes 0,
    never an error. Also adds the same counts to
    `state.node_token_usage[node]` for a per-node-type breakdown.
    """
    prompt = getattr(llm, "last_prompt_tokens", None)
    completion = getattr(llm, "last_completion_tokens", None)
    if prompt is not None:
        state.prompt_tokens += prompt
    if completion is not None:
        state.completion_tokens += completion
    if prompt is not None or completion is not None:
        bucket = state.node_token_usage.setdefault(node, {"prompt": 0, "completion": 0})
        bucket["prompt"] += prompt or 0
        bucket["completion"] += completion or 0


def _call_node(
    name: str,
    state: AgentState,
    fn: Callable[[], Any],
    *,
    timed_llm: _TimingLLM | None = None,
) -> Any:
    """Record timing and tracing for one agent node invocation.

    Wraps an existing node call (`fn`) without altering its logic or
    return value.

    Parameters
    ----------
    name : str
        The node name (`classify`/`decompose`/`tool_select`/
        `tool_execute`/`evidence_sufficiency`/`synthesize`).
    state : AgentState
        The state being threaded through the graph; timing is recorded
        onto it directly.
    fn : Callable[[], Any]
        The node call to make.
    timed_llm : _TimingLLM | None, optional
        When set, the LLM-inference portion of this call is measured via
        the delta in `timed_llm.total_llm_ms` before/after `fn()` runs.
        `None` for a node that makes no direct LLM call (`tool_execute`),
        so `llm_ms`/`overhead_ms` are recorded as `None` rather than a
        misleading `0.0`.

    Returns
    -------
    Any
        Whatever `fn()` returned, unchanged.
    """
    llm_ms_before = timed_llm.total_llm_ms if timed_llm is not None else None
    t0 = time.perf_counter()
    with tracing.start_span(name) as span:
        result = fn()
        total_ms = (time.perf_counter() - t0) * 1000
        llm_ms = (
            (timed_llm.total_llm_ms - llm_ms_before)
            if timed_llm is not None and llm_ms_before is not None
            else None
        )
        overhead_ms = max(total_ms - llm_ms, 0.0) if llm_ms is not None else None
        tracing.set_attributes(
            span, {"node": name, "total_ms": total_ms, "llm_ms": llm_ms, "overhead_ms": overhead_ms}
        )
    state.node_timings_ms.setdefault(name, []).append(
        NodeInvocationTiming(total_ms=total_ms, llm_ms=llm_ms, overhead_ms=overhead_ms)
    )
    observability_metrics.observe_node_latency(
        name, total_ms / 1000, llm_ms / 1000 if llm_ms is not None else None
    )
    return result


def _aggregate_node_timings(
    node_timings_ms: dict[str, list[NodeInvocationTiming]],
) -> dict[str, NodeTimingStats]:
    """Reduce per-invocation node timings into one `NodeTimingStats` per node type."""
    stats: dict[str, NodeTimingStats] = {}
    for name, invocations in node_timings_ms.items():
        count = len(invocations)
        total_ms = sum(t.total_ms for t in invocations)
        llm_values = [t.llm_ms for t in invocations if t.llm_ms is not None]
        overhead_values = [t.overhead_ms for t in invocations if t.overhead_ms is not None]
        stats[name] = NodeTimingStats(
            count=count,
            total_ms=total_ms,
            mean_ms=total_ms / count if count else 0.0,
            llm_ms_mean=(sum(llm_values) / len(llm_values)) if llm_values else None,
            overhead_ms_mean=(
                (sum(overhead_values) / len(overhead_values)) if overhead_values else None
            ),
        )
    return stats


def _log_tool_call_completed(
    tool_name: str,
    *,
    success: bool,
    result_count: int,
    latency_ms: float,
    is_remote: bool,
    error_type: str | None = None,
) -> None:
    """Emit one structured tool-completion log line.

    Never includes raw tool arguments, raw tool output, or the exception
    message text. Only the tool name, a bounded `error_type` (the
    exception class name, never `str(exc)`), and counts/timing.
    """
    logger.info(
        "tool_call_completed",
        extra={
            "tool_name": tool_name,
            "success": success,
            "result_count": result_count,
            "duration_ms": round(latency_ms, 2),
            "origin": "remote" if is_remote else "local",
            "error_type": error_type,
        },
    )


def _emit_event(
    on_event: OnAgentEvent | None,
    event_type: EventType,
    state: AgentState,
    *,
    t_start: float | None = None,
    tool_name: str | None = None,
    result_count: int | None = None,
    route: str | None = None,
) -> None:
    """Emit one safe live-progress event, if a sink is set.

    Never raises. A broken consumer callback can never crash the run.
    Carries only bounded, already-safe metadata; never chain-of-thought,
    raw prompts, retrieved content, or credentials.
    """
    if on_event is None:
        return
    try:
        on_event(
            AgentEvent(
                event_type=event_type,
                step=state.step_count,
                tool_name=tool_name,
                elapsed_ms=(time.perf_counter() - t_start) * 1000 if t_start is not None else None,
                retrieved_chunk_count=result_count,
                evidence_sufficient=state.evidence_sufficient,
                termination_reason=state.termination_reason,
                route=route,
            )
        )
    except Exception:
        logger.warning("on_event callback raised; continuing", exc_info=True)


def _increment_step(state: AgentState) -> None:
    """Count one graph-node execution toward `max_agent_steps`."""
    state.step_count += 1


def _check_step_bound(state: AgentState, agent_cfg: AgentConfig) -> bool:
    """Return True and label `max_steps` (once) once the step ceiling is reached.

    Does not increment `step_count`; callers must call `_increment_step`
    first. Split out so a node reaching a real terminal condition on the
    last allowed step isn't mislabeled `max_steps`.
    """
    if state.step_count >= agent_cfg.max_agent_steps:
        if state.termination_reason is None:
            state.termination_reason = "max_steps"
            log_audit_event("agent_max_steps_reached", steps=state.step_count)
        return True
    return False


def _step_or_stop(state: AgentState, agent_cfg: AgentConfig) -> bool:
    """Increment `step_count` after a node ran; return True if the run must stop now."""
    _increment_step(state)
    return _check_step_bound(state, agent_cfg)


_CASE_MUTATION_VERB_RE = re.compile(
    r"\b(close|closes|closing|reopen|reopens|reopening|resolve|resolves|resolving)\b"
)
_CASE_MUTATION_DIRECTIVE_RE = re.compile(
    r"\b(set|sets|setting|change|changes|changing|update|updates|updating|"
    r"mark|marks|marking|move|moves|moving|transition|transitions|transitioning)\b"
)
# The directive branch requires an explicit target status value. A directive
# verb with only the word "status" often comes from a read-only question.
_CASE_STATUS_VALUE_RE = re.compile(r"\b(open|in.progress|resolved|closed)\b")
# Words that name the case being changed, such as "close ticket 1001".
_CASE_REFERENCE_RE = re.compile(r"\b(case|ticket|request|issue)\b")


def _looks_like_case_mutation_request(query: str) -> bool:
    """Return whether the query asks for a case-status change.

    Used to route such queries to the agent path. It never grants authorization
    or approval. Those checks happen server-side.
    """
    lowered = query.lower()
    if not _CASE_REFERENCE_RE.search(lowered):
        return False
    if _CASE_MUTATION_VERB_RE.search(lowered):
        return True
    return bool(
        _CASE_MUTATION_DIRECTIVE_RE.search(lowered) and _CASE_STATUS_VALUE_RE.search(lowered)
    )


def _classify_query(
    state: AgentState, llm: LLM, template: PromptTemplate, max_retries: int
) -> AgentState:
    """Classify the query and force explicit case mutations onto the agent route."""
    decision = run_decision(
        llm, template, ClassifyDecision, max_retries, query=state.original_query
    )
    _accumulate_tokens(state, llm, "classify")
    query_type = decision.query_type if decision is not None else "simple"
    if query_type != "complex" and _looks_like_case_mutation_request(state.original_query):
        query_type = "complex"
    state.query_type = query_type
    return state


def _decompose(
    state: AgentState, llm: LLM, template: PromptTemplate, max_retries: int
) -> AgentState:
    """`decompose` node: split a complex query into a bounded number of subquestions."""
    decision = run_decision(
        llm, template, DecomposeDecision, max_retries, query=state.original_query
    )
    _accumulate_tokens(state, llm, "decompose")
    subquestions = (decision.subquestions if decision is not None else [])[:_MAX_SUBQUESTIONS]
    state.subquestions = subquestions
    state.current_query = subquestions[0] if subquestions else state.original_query
    return state


def _select_tool(
    state: AgentState,
    llm: LLM,
    template: PromptTemplate,
    max_retries: int,
    max_summary_chars: int = 6000,
    repeat_rejected: bool = False,
) -> ToolSelectionDecision | None:
    """`select_tool` node: decide which tool to dispatch next, and with what raw arguments.

    `current_query` can be a bare reformulated search string, so a template may
    also declare `original_query` and `tool_history`. Older templates declare
    neither and render unchanged. `repeat_rejected` tells the model its last
    proposal duplicated an earlier call.
    """
    tool_history = _summarize_tool_history(state.tool_call_history)
    if repeat_rejected:
        tool_history += f"\n{_REPEAT_REJECTED_NOTE}"
    variables = {
        "query": state.current_query or state.original_query,
        "evidence_summary": _summarize_evidence(state.retrieved_evidence, max_summary_chars),
        "original_query": state.original_query,
        "tool_history": tool_history,
    }
    return run_decision(
        llm,
        template,
        ToolSelectionDecision,
        max_retries,
        **{name: variables[name] for name in template.required_variables},
    )


def _repeats_earlier_call(decision: ToolSelectionDecision, history: list[ToolCallRecord]) -> bool:
    """Return whether `decision` validates to the same arguments as an earlier call."""
    try:
        args = TOOL_ARG_MODELS[decision.tool_name].model_validate(decision.tool_args).model_dump()
    except ValidationError:
        return False
    return any(r.tool_name == decision.tool_name and r.args == args for r in history)


#: Tools that query `VectorStore` directly and resolve `auth` themselves.
#: `search_knowledge_base` resolves auth inside `RetrievalPipeline.retrieve()`.
DIRECT_FETCH_TOOL_NAMES = frozenset({"get_document", "get_latest_document", "get_related_context"})


def _dispatch_tool(
    tool_name: str,
    args: Any,
    *,
    state: AgentState,
    pipeline: RetrievalPipeline,
    vectorstore: VectorStore,
    embedder: Embedder,
    dataset_id: str | None,
    agent_cfg: AgentConfig,
    versions: list[DocumentVersionInfo] | None = None,
    graph_retriever: GraphRetriever | None = None,
) -> list[SearchResult]:
    """Call the matching `rag.agent.tools` function and wrap its output as `SearchResult`s.

    `search_knowledge_base`'s `top_k` is clamped to `agent_cfg.max_tool_top_k`
    here, in addition to `SearchKnowledgeBaseArgs`'s own `Field(le=...)`
    bound, so the runtime config is always the final ceiling.

    `versions`, when given, is forwarded to the three direct-fetch tools
    (see `DIRECT_FETCH_TOOL_NAMES`) so they can skip their own
    `VectorStore.list_document_versions` fetch; `_execute_tool` pre-fetches
    it once and reuses it for its own post-dispatch `resolve_auth` call
    too. Ignored by `search_knowledge_base`, which resolves `auth`
    (and any versions it needs) inside `retrieve()` itself.

    `graph_retriever` backs the four `GRAPH_TOOL_NAMES` tools, whose facts are
    revalidated through `pipeline`'s vector store. `_execute_tool` rejects
    graph-tool calls before this point when graph retrieval is unavailable.
    """
    if tool_name in GRAPH_TOOL_NAMES:
        # GraphRetriever clamps max_hops itself, so no clamp is repeated here.
        assert graph_retriever is not None
        auth = state.authorization_context
        if tool_name == "search_knowledge_graph":
            return tools.search_knowledge_graph(args, graph_retriever, pipeline, dataset_id, auth)
        if tool_name == "get_entity":
            return tools.get_entity(args, graph_retriever, pipeline, dataset_id, auth)
        if tool_name == "get_neighbors":
            return tools.get_neighbors(args, graph_retriever, pipeline, dataset_id, auth)
        return tools.find_dependency_path(args, graph_retriever, pipeline, dataset_id, auth)
    if tool_name == "search_knowledge_base":
        clamped_top_k = min(args.top_k, agent_cfg.max_tool_top_k)
        clamped_args = args.model_copy(update={"top_k": clamped_top_k})
        return list(
            tools.search_knowledge_base(
                clamped_args, pipeline, state.filters, state.authorization_context
            )
        )
    if tool_name == "get_document":
        chunks = tools.get_document(
            args,
            pipeline,
            vectorstore,
            dataset_id,
            state.current_query,
            embedder,
            state.authorization_context,
            agent_cfg.max_chunks_per_document_fetch,
            agent_cfg.max_chunks_per_document_fetch_hard_ceiling,
            versions=versions,
        )
        return [SearchResult(chunk=c, score=1.0, origin="tool_fetched") for c in chunks]
    if tool_name == "get_latest_document":
        chunks = tools.get_latest_document(
            args,
            pipeline,
            vectorstore,
            dataset_id,
            state.current_query,
            embedder,
            state.authorization_context,
            agent_cfg.max_chunks_per_document_fetch,
            agent_cfg.max_chunks_per_document_fetch_hard_ceiling,
            versions=versions,
        )
        return [SearchResult(chunk=c, score=1.0, origin="tool_fetched") for c in chunks]
    if tool_name == "get_related_context":
        chunks = tools.get_related_context(
            args, pipeline, vectorstore, state.authorization_context, dataset_id, versions=versions
        )
        return [SearchResult(chunk=c, score=1.0, origin="tool_fetched") for c in chunks]
    raise ValueError(f"Unknown tool: {tool_name}")  # unreachable: tool_name is Literal-validated


def _dispatch_mcp_tool(
    tool_name: str,
    args: Any,
    *,
    state: AgentState,
    config: AppConfig,
    mcp_app: Any | None,
) -> list[SearchResult]:
    """Dispatch one remote MCP business tool via `rag.agent.mcp_client`."""
    return mcp_client.dispatch_remote_tool_sync(
        tool_name,
        args,
        auth=state.authorization_context,
        config=config,
        mcp_app=mcp_app,
        case_approvals=state.case_approvals,
        authorized_case_actions=state.authorized_case_actions,
    )


def _execute_tool(
    state: AgentState,
    decision: ToolSelectionDecision,
    *,
    pipeline: RetrievalPipeline,
    vectorstore: VectorStore,
    embedder: Embedder,
    dataset_id: str | None,
    agent_cfg: AgentConfig,
    config: AppConfig,
    mcp_app: Any | None = None,
    on_event: OnAgentEvent | None = None,
    graph_retriever: GraphRetriever | None = None,
    graph_client: Neo4jClient | None = None,
) -> AgentState:
    """Validate, dispatch, sanitize, and record one tool call.

    Tool output is sanitized via `RetrievalPipeline.sanitize_evidence`
    using the resolved authorization context before entering agent
    evidence, so no tool can bypass redaction. Validation and execution
    failures are recorded as a failed tool call rather than propagated.
    """
    t0 = time.perf_counter()
    arg_model = TOOL_ARG_MODELS[decision.tool_name]
    try:
        args = arg_model.model_validate(decision.tool_args)
    except ValidationError as exc:
        # Log only the error shape. str(exc) would include the LLM's input
        # values, which may contain injected retrieved text.
        error_shape = [
            {"loc": e["loc"], "type": e["type"]} for e in exc.errors(include_input=False)
        ]
        log_audit_event(
            "agent_tool_argument_rejected",
            tool_name=decision.tool_name,
            reason=str(error_shape)[:200],
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        state.tool_call_history.append(
            ToolCallRecord(
                tool_name=decision.tool_name,
                args={},
                result_count=0,
                latency_ms=latency_ms,
                success=False,
                error="invalid_arguments",
            )
        )
        state.tool_call_count += 1
        observability_metrics.observe_tool_call(decision.tool_name, False, latency_ms / 1000)
        observability_metrics.observe_error("tool")
        _log_tool_call_completed(
            decision.tool_name,
            success=False,
            result_count=0,
            latency_ms=latency_ms,
            is_remote=decision.tool_name in REMOTE_MCP_TOOL_NAMES,
            error_type="invalid_arguments",
        )
        return state

    # Evidence has not changed since selection, so this is what the model was shown.
    chunk_id_shown: bool | None = None
    if decision.tool_name == "get_related_context":
        chunk_id_shown = args.model_dump()["chunk_id"] in {
            chunk_id
            for chunk_id, _ in _fitting_evidence_lines(
                state.retrieved_evidence, agent_cfg.max_evidence_summary_chars
            )
        }

    is_remote_tool = decision.tool_name in REMOTE_MCP_TOOL_NAMES
    is_write_action = decision.tool_name in WRITE_ACTION_TOOL_NAMES
    is_graph_tool = decision.tool_name in GRAPH_TOOL_NAMES
    mcp_client_disabled = is_remote_tool and not config.mcp.client.enabled
    business_action_disabled = is_write_action and not config.mcp.business_actions.enabled
    graph_tool_disabled = is_graph_tool and (
        not config.graph.enabled or graph_retriever is None or graph_client is None
    )
    if mcp_client_disabled or business_action_disabled or graph_tool_disabled:
        # The tool-select prompt only offers enabled tools, so this fires only on
        # a hallucinated decision. It is recorded as a failure, not dispatched.
        error = (
            "mcp_client_disabled"
            if mcp_client_disabled
            else "business_actions_disabled"
            if business_action_disabled
            else "graph_disabled"
        )
        log_audit_event(
            "agent_mcp_tool_disabled"
            if mcp_client_disabled
            else "agent_business_action_disabled"
            if business_action_disabled
            else "agent_graph_tool_disabled",
            tool_name=decision.tool_name,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        state.tool_call_history.append(
            ToolCallRecord(
                tool_name=decision.tool_name,
                args=args.model_dump(),
                result_count=0,
                latency_ms=latency_ms,
                success=False,
                error=error,
            )
        )
        state.tool_call_count += 1
        observability_metrics.observe_tool_call(decision.tool_name, False, latency_ms / 1000)
        _log_tool_call_completed(
            decision.tool_name,
            success=False,
            result_count=0,
            latency_ms=latency_ms,
            is_remote=is_remote_tool,
            error_type=error,
        )
        return state

    # Fetch versions once for both `resolve_auth` calls. Skipped when
    # `resolve_auth` would make no query for this caller.
    versions: list[DocumentVersionInfo] | None = None
    if (
        not is_remote_tool
        and decision.tool_name in DIRECT_FETCH_TOOL_NAMES
        and dataset_id
        and pipeline.resolves_freshness(state.authorization_context)
    ):
        versions = vectorstore.list_document_versions(dataset_id)

    _emit_event(on_event, "tool_started", state, tool_name=decision.tool_name)
    try:
        with tracing.start_span(
            decision.tool_name, attributes={"tool_name": decision.tool_name}
        ) as span:
            if is_remote_tool:
                results = _dispatch_mcp_tool(
                    decision.tool_name, args, state=state, config=config, mcp_app=mcp_app
                )
            else:
                results = _dispatch_tool(
                    decision.tool_name,
                    args,
                    state=state,
                    pipeline=pipeline,
                    vectorstore=vectorstore,
                    embedder=embedder,
                    dataset_id=dataset_id,
                    agent_cfg=agent_cfg,
                    versions=versions,
                    graph_retriever=graph_retriever,
                )
            tracing.set_attributes(span, {"tool_success": True, "result_count": len(results)})
    except Exception as exc:  # tool failure must never crash the request
        latency_ms = (time.perf_counter() - t0) * 1000
        state.tool_call_history.append(
            ToolCallRecord(
                tool_name=decision.tool_name,
                args=args.model_dump(),
                result_count=0,
                latency_ms=latency_ms,
                success=False,
                error=str(exc)[:200],
                chunk_id_shown_in_evidence=chunk_id_shown,
            )
        )
        state.tool_call_count += 1
        observability_metrics.observe_tool_call(decision.tool_name, False, latency_ms / 1000)
        observability_metrics.observe_error("tool")
        _log_tool_call_completed(
            decision.tool_name,
            success=False,
            result_count=0,
            latency_ms=latency_ms,
            is_remote=is_remote_tool,
            error_type=type(exc).__name__,
        )
        _emit_event(on_event, "tool_completed", state, tool_name=decision.tool_name, result_count=0)
        return state

    effective_auth = pipeline.resolve_auth(
        state.authorization_context,
        {"dataset_id": dataset_id} if dataset_id else None,
        versions=versions,
    )
    sanitized = pipeline.sanitize_evidence(results, effective_auth)
    state.retrieved_evidence.extend(sanitized)
    if decision.tool_name == "search_knowledge_base":
        state.retrieval_attempts += 1
    state.tool_call_count += 1
    latency_ms = (time.perf_counter() - t0) * 1000
    state.tool_call_history.append(
        ToolCallRecord(
            tool_name=decision.tool_name,
            args=args.model_dump(),
            result_count=len(sanitized),
            latency_ms=latency_ms,
            success=True,
            chunk_id_shown_in_evidence=chunk_id_shown,
        )
    )
    observability_metrics.observe_tool_call(decision.tool_name, True, latency_ms / 1000)
    _log_tool_call_completed(
        decision.tool_name,
        success=True,
        result_count=len(sanitized),
        latency_ms=latency_ms,
        is_remote=is_remote_tool,
    )
    _emit_event(
        on_event, "tool_completed", state, tool_name=decision.tool_name, result_count=len(sanitized)
    )
    return state


def _evaluate_evidence(
    state: AgentState,
    llm: LLM,
    template: PromptTemplate,
    max_retries: int,
    max_summary_chars: int = 6000,
) -> AgentState:
    """`evaluate_evidence` node: decide if gathered evidence suffices, or reformulate."""
    decision = run_decision(
        llm,
        template,
        EvidenceSufficiencyDecision,
        max_retries,
        query=state.original_query,
        evidence_summary=_summarize_evidence(state.retrieved_evidence, max_summary_chars),
    )
    _accumulate_tokens(state, llm, "evidence_sufficiency")
    if decision is None:
        # Safe default on a parsing failure: proceed with whatever's gathered
        # rather than looping or crashing.
        state.evidence_sufficient = bool(state.retrieved_evidence)
        return state
    state.evidence_sufficient = decision.sufficient
    if not decision.sufficient and decision.reformulated_query:
        state.current_query = decision.reformulated_query
    return state


def _order_evidence_for_synthesis(evidence: list[SearchResult]) -> list[SearchResult]:
    """Stable-sort evidence so authoritative/untagged sources precede untrusted ones.

    Synthesis-only reordering: `state.retrieved_evidence` itself (read by
    every earlier decision prompt) is left untouched. Without this, an
    untrusted source gathered first could outrank an authoritative source
    on the same fact purely due to retrieval order. The sort is stable
    and never drops or adds a source, only its `[Source N]` numbering.
    """
    return sorted(
        evidence, key=lambda r: (r.chunk.metadata.trust_level or "").lower() == "untrusted"
    )


def _citations_from_evidence(evidence: list[SearchResult]) -> list[Citation]:
    """Build one `Citation` per `SearchResult`, in the given order."""
    return [
        Citation(
            chunk_id=r.chunk.metadata.chunk_id,
            document_id=r.chunk.metadata.document_id,
            source=r.chunk.metadata.source,
            category=r.chunk.metadata.category,
            score=r.score,
            content_type=r.chunk.metadata.content_type,
            section_path=r.chunk.metadata.section_path,
            page=r.chunk.metadata.page,
            attachment_name=r.chunk.metadata.attachment_name,
            source_anchor=r.chunk.metadata.source_anchor,
            vision_generated=r.chunk.metadata.vision_generated,
            origin=r.origin,
        )
        for r in evidence
    ]


def _synthesize(
    state: AgentState, llm: LLM, template: PromptTemplate, pipeline: RetrievalPipeline
) -> AgentState:
    """Render accumulated evidence into a cited final answer.

    Evidence is reordered first (see `_order_evidence_for_synthesis`),
    then rendered via `RetrievalPipeline.build_context_text` (the same
    Context Engineering seam `answer()` and `GraphRAGPipeline` share),
    so the agent's gathered tool/graph/MCP evidence gets the same
    token-budget-aware packing as classic RAG rather than a fourth,
    independent `build_context` call. The generated answer is passed
    through `sanitize_redaction_markers_in_answer` before being stored.
    """
    ordered_evidence = _order_evidence_for_synthesis(state.retrieved_evidence)
    tenant_id = state.authorization_context.tenant_id if state.authorization_context else None
    context, context_engineering_info, packed_evidence = pipeline.build_context_text(
        ordered_evidence,
        state.original_query,
        history_turns=state.conversation_history,
        tenant_id=tenant_id,
        # This node renders with `template` (agent_synthesize_v2.yaml),
        # never the pipeline's own classic-RAG `generation.prompt`
        # template, so the budget must measure *this* system prompt's
        # token cost, not the other one's (CTX-006).
        system_prompt_text=template.system_template,
    )
    state.context_engineering = context_engineering_info
    system, user = template.render(context=context, query=state.original_query)
    state.final_answer = sanitize_redaction_markers_in_answer(llm.generate(system, user))
    _accumulate_tokens(state, llm, "synthesize")
    # citations reflect what the prompt actually contained
    # (`packed_evidence`), never the pre-packing `ordered_evidence`
    # (EVAL-014): a context-engineering drop/compression decision must
    # never leave a citation crediting evidence the model wasn't shown.
    state.citations = _citations_from_evidence(packed_evidence)
    if state.termination_reason is None:
        state.termination_reason = "synthesized"
    return state


def _insufficient_evidence_response(state: AgentState) -> AgentState:
    """Terminal node when no usable evidence was ever gathered: no further LLM call."""
    state.final_answer = _INSUFFICIENT_EVIDENCE_ANSWER
    state.citations = []
    if state.termination_reason is None:
        state.termination_reason = "insufficient_evidence"
    return state


def _bound_reached_with_insufficient_evidence(state: AgentState) -> bool:
    """Return True when a step or retrieval bound stopped the run with insufficient evidence.

    Checks `termination_reason` as well as `evidence_sufficient`. Other stops
    can leave a stale `evidence_sufficient=False`, and those still get a full
    synthesis.
    """
    return state.evidence_sufficient is False and state.termination_reason in (
        "max_steps",
        "max_retrieval_attempts",
    )


def _low_confidence_evidence_response(state: AgentState) -> AgentState:
    """Terminal node for a bound hit with insufficient, non-empty evidence.

    Returns a fixed hedge answer, cites the gathered evidence, and makes no
    LLM call. The hedge is not left to the prompt, because a prompt rule
    cannot guarantee the behavior.
    """
    state.final_answer = _LOW_CONFIDENCE_EVIDENCE_ANSWER
    state.citations = _citations_from_evidence(state.retrieved_evidence)
    return state


def _finalize(
    state: AgentState, llm: LLM, synthesize_template: PromptTemplate, pipeline: RetrievalPipeline
) -> AgentState:
    """Route to the deterministic responses, or `synthesize`, based on what evidence exists.

    No evidence at all -> `_insufficient_evidence_response`. Evidence
    exists but the model's own last verdict said it was not enough, at a
    genuine step/attempt ceiling -> `_low_confidence_evidence_response`
    (see `_bound_reached_with_insufficient_evidence`). Otherwise -> a full
    `_synthesize` LLM call.
    """
    if not state.retrieved_evidence:
        return _insufficient_evidence_response(state)
    if _bound_reached_with_insufficient_evidence(state):
        return _low_confidence_evidence_response(state)
    return _synthesize(state, llm, synthesize_template, pipeline)


def _finalize_timed(
    state: AgentState,
    timed_llm: _TimingLLM,
    templates: dict[str, PromptTemplate],
    on_event: OnAgentEvent | None,
    t_start: float,
    pipeline: RetrievalPipeline,
) -> AgentState:
    """`run_agent`'s entrypoint into `_finalize`, timing the `synthesize` node when it runs."""
    if not state.retrieved_evidence:
        return _insufficient_evidence_response(state)
    if _bound_reached_with_insufficient_evidence(state):
        return _low_confidence_evidence_response(state)
    _emit_event(on_event, "synthesis_started", state, t_start=t_start)
    return _call_node(
        "synthesize",
        state,
        lambda: _synthesize(state, timed_llm, templates["synthesize"], pipeline),
        timed_llm=timed_llm,
    )


def _run_classic_rag(
    state: AgentState, pipeline: RetrievalPipeline
) -> tuple[AgentState, dict[str, Any]]:
    """`classic_rag` node: the unmodified `RetrievalPipeline.answer()` fast path."""
    result = pipeline.answer(
        state.original_query,
        filters=state.filters,
        auth=state.authorization_context,
        history_turns=state.conversation_history,
    )
    state.context_engineering = result.get("context_engineering")
    state.query_type = state.query_type or "simple"
    state.prompt_tokens += result.get("prompt_tokens") or 0
    state.completion_tokens += result.get("completion_tokens") or 0
    state.final_answer = result["answer"]
    state.citations = [
        Citation(
            chunk_id=s["chunk_id"],
            document_id=s["document_id"],
            source=s["source"],
            category=s.get("category"),
            score=s.get("score"),
            content_type=s.get("content_type"),
            section_path=s.get("section_path"),
            page=s.get("page"),
            attachment_name=s.get("attachment_name"),
            source_anchor=s.get("source_anchor"),
            vision_generated=bool(s.get("vision_generated", False)),
            origin=s.get("origin", "retrieved"),
        )
        for s in result["sources"]
    ]
    state.termination_reason = "synthesized"
    return state, result


def _classic_result(state: AgentState, pipeline: RetrievalPipeline) -> AgentRunResult:
    """Run classic RAG and wrap the result as an `AgentRunResult`."""
    state, result = _run_classic_rag(state, pipeline)
    return AgentRunResult(
        state=state,
        route="classic_rag",
        retrieval_ms=result["retrieval_ms"],
        generation_ms=result["generation_ms"],
        total_ms=result["total_ms"],
        classic_sources=result["sources"],
    )


def _agent_result(state: AgentState, t_start: float) -> AgentRunResult:
    """Build an `AgentRunResult` for a completed `"agent"`-route run."""
    total_ms = (time.perf_counter() - t_start) * 1000
    retrieval_ms = sum(record.latency_ms for record in state.tool_call_history)
    generation_ms = max(total_ms - retrieval_ms, 0.0)
    return AgentRunResult(
        state=state,
        route="agent",
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
    )


def run_agent(
    state: AgentState,
    *,
    pipeline: RetrievalPipeline,
    vectorstore: VectorStore,
    embedder: Embedder,
    llm: LLM,
    config: AppConfig,
    mcp_app: Any | None = None,
    on_event: OnAgentEvent | None = None,
    cancel_event: threading.Event | None = None,
    graph_retriever: GraphRetriever | None = None,
    graph_client: Neo4jClient | None = None,
) -> AgentRunResult:
    """Run one bounded RAG request.

    Simple queries use the classic-RAG path. Complex queries use
    decomposition, tool selection, bounded execution, evidence
    evaluation, and synthesis. `config.agent.enabled=False` always takes
    the classic-RAG path with no extra LLM calls.

    Parameters
    ----------
    state : AgentState
        Initial state; `original_query`/`authorization_context`/`filters`
        must already be set.
    pipeline, vectorstore, embedder, llm : injected singletons
        Reused from the existing DI wiring.
    config : AppConfig
        `config.agent` supplies every bound.
    graph_retriever, graph_client : GraphRetriever | None, Neo4jClient | None, optional
        Injected graph singletons, threaded through to the four graph
        tools; `None` (the default) when `config.graph.enabled=False`, in
        which case a graph-tool decision fails closed in `_execute_tool`
        exactly like a disabled MCP tool would.
    mcp_app : Any | None, optional
        The in-process MCP ASGI app, threaded through for the remote
        business tools; unused when `mcp.client.enabled=False`.
    on_event : OnAgentEvent | None, optional
        Called with a safe `AgentEvent` at each state transition, if set.
        Never raises out of `run_agent` even if the callback itself does.
    cancel_event : threading.Event | None, optional
        A cooperative cancellation signal, checked once per iteration of
        the bounded tool-call loop (between `tool_select`/`tool_execute`/
        `evidence_sufficiency` node executions). When set, the run stops
        as soon as the current iteration's checkpoint is reached, labels
        `termination_reason="cancelled"`, and skips the final synthesis
        LLM call entirely (unlike every other termination reason, which
        still makes a best-effort synthesis call). Intended for a caller
        (e.g. `POST /agent/query/stream`) that detects its client
        disconnected and no longer needs the answer. `None` (the default)
        never cancels. Does not interrupt a node call already in
        progress; cancellation is checked only between iterations.

    Returns
    -------
    AgentRunResult
        The final state plus route/timing summary fields.
    """
    t_start = time.perf_counter()
    agent_cfg = config.agent
    dataset_id = (state.filters or {}).get("dataset_id") if state.filters else None
    timed_llm = _TimingLLM(llm)

    root_span_cm = tracing.start_span("agent_query")
    root_span = root_span_cm.__enter__()

    def _finish(result: AgentRunResult) -> AgentRunResult:
        """Close the root span, record run-level metrics/events, and attach timing summaries."""
        tracing.set_attributes(
            root_span,
            {
                "route": result.route,
                "termination_reason": result.state.termination_reason,
                "agent_step_count": result.state.step_count,
                "tool_call_count": result.state.tool_call_count,
            },
        )
        # Log before the span closes so the log line carries its trace id. Only counters are logged.
        logger.info(
            "agent_request_completed",
            extra={
                "route": result.route,
                "termination_reason": result.state.termination_reason,
                "step_count": result.state.step_count,
                "tool_call_count": result.state.tool_call_count,
                "retrieval_attempts": result.state.retrieval_attempts,
                "evidence_sufficient": result.state.evidence_sufficient,
                "duration_ms": round(result.total_ms, 2),
                "success": result.state.termination_reason == "synthesized",
            },
        )
        try:
            root_span_cm.__exit__(None, None, None)
        except Exception:
            logger.warning("Failed to close agent_query span", exc_info=True)

        observability_metrics.observe_agent_request(
            result.route, result.total_ms / 1000, result.state.step_count
        )
        if result.state.termination_reason is not None:
            observability_metrics.observe_termination_reason(result.state.termination_reason)
        if result.state.evidence_sufficient is not None:
            observability_metrics.observe_evidence_sufficiency(result.state.evidence_sufficient)

        _emit_event(
            on_event,
            "completed" if result.state.termination_reason == "synthesized" else "terminated",
            result.state,
            t_start=t_start,
            route=result.route,
        )
        return result.model_copy(
            update={
                "node_timings_ms": _aggregate_node_timings(result.state.node_timings_ms),
                "node_token_usage": result.state.node_token_usage,
                "llm_call_count": timed_llm.call_count if result.route == "agent" else 1,
            }
        )

    _emit_event(on_event, "query_received", state, t_start=t_start)

    if not agent_cfg.enabled:
        _emit_event(on_event, "route_selected", state, t_start=t_start, route="classic_rag")
        return _finish(_classic_result(state, pipeline))

    templates = _load_templates(config)

    state = _call_node(
        "classify",
        state,
        lambda: _classify_query(
            state, timed_llm, templates["classify"], agent_cfg.max_json_parse_retries
        ),
        timed_llm=timed_llm,
    )
    if _step_or_stop(state, agent_cfg):
        state = _finalize_timed(state, timed_llm, templates, on_event, t_start, pipeline)
        return _finish(_agent_result(state, t_start))

    if state.query_type != "complex":
        _emit_event(on_event, "route_selected", state, t_start=t_start, route="classic_rag")
        return _finish(_classic_result(state, pipeline))

    _emit_event(on_event, "route_selected", state, t_start=t_start, route="agent")
    _emit_event(on_event, "decomposition_started", state, t_start=t_start)
    state = _call_node(
        "decompose",
        state,
        lambda: _decompose(
            state, timed_llm, templates["decompose"], agent_cfg.max_json_parse_retries
        ),
        timed_llm=timed_llm,
    )
    _emit_event(on_event, "decomposition_completed", state, t_start=t_start)
    if _step_or_stop(state, agent_cfg):
        state = _finalize_timed(state, timed_llm, templates, on_event, t_start, pipeline)
        return _finish(_agent_result(state, t_start))

    while True:
        if cancel_event is not None and cancel_event.is_set():
            # Checked between nodes only. A node already running is not interrupted.
            state.termination_reason = "cancelled"
            break

        if state.tool_call_count >= agent_cfg.max_tool_calls:
            state.termination_reason = "max_tool_calls"
            log_audit_event("agent_max_tool_calls_reached", tool_calls=state.tool_call_count)
            break

        decision = _call_node(
            "tool_select",
            state,
            partial(
                _select_tool,
                state,
                timed_llm,
                templates["tool_select"],
                agent_cfg.max_json_parse_retries,
                agent_cfg.max_evidence_summary_chars,
            ),
            timed_llm=timed_llm,
        )
        _accumulate_tokens(state, timed_llm, "tool_select")
        if _step_or_stop(state, agent_cfg):
            break
        if decision is None:
            state.tool_selection_parse_failures += 1
            break
        # An identical call cannot return new evidence, so it is never dispatched twice. A
        # local tool gets one corrected proposal; a remote case read cannot answer differently.
        # Templates without tool history predate this rule and keep their recorded behavior.
        if "tool_history" in templates["tool_select"].required_variables and _repeats_earlier_call(
            decision, state.tool_call_history
        ):
            state.repeated_tool_proposals += 1
            if decision.tool_name in REMOTE_MCP_TOOL_NAMES:
                break
            decision = _call_node(
                "tool_select",
                state,
                partial(
                    _select_tool,
                    state,
                    timed_llm,
                    templates["tool_select"],
                    agent_cfg.max_json_parse_retries,
                    agent_cfg.max_evidence_summary_chars,
                    repeat_rejected=True,
                ),
                timed_llm=timed_llm,
            )
            _accumulate_tokens(state, timed_llm, "tool_select")
            if _step_or_stop(state, agent_cfg):
                break
            if decision is None:
                state.tool_selection_parse_failures += 1
                break
            if _repeats_earlier_call(decision, state.tool_call_history):
                state.repeated_tool_proposals += 1
                break
        if cancel_event is not None and cancel_event.is_set():
            # A tool can have side effects, so a selection that outlived the caller is not run.
            state.termination_reason = "cancelled"
            break
        _emit_event(on_event, "tool_selected", state, t_start=t_start, tool_name=decision.tool_name)

        state = _call_node(
            "tool_execute",
            state,
            partial(
                _execute_tool,
                state,
                decision,
                pipeline=pipeline,
                vectorstore=vectorstore,
                embedder=embedder,
                dataset_id=dataset_id,
                agent_cfg=agent_cfg,
                config=config,
                mcp_app=mcp_app,
                on_event=on_event,
                graph_retriever=graph_retriever,
                graph_client=graph_client,
            ),
        )
        if _step_or_stop(state, agent_cfg):
            break
        if decision.tool_name in WRITE_ACTION_TOOL_NAMES:
            # A write-action attempt is always the run's last tool call, whatever
            # its outcome. Synthesis reports that outcome.
            break

        state = _call_node(
            "evidence_sufficiency",
            state,
            partial(
                _evaluate_evidence,
                state,
                timed_llm,
                templates["evidence"],
                agent_cfg.max_json_parse_retries,
                agent_cfg.max_evidence_summary_chars,
            ),
            timed_llm=timed_llm,
        )
        _emit_event(on_event, "evidence_evaluated", state, t_start=t_start)
        _increment_step(state)

        if state.evidence_sufficient:
            # Check sufficiency before the step bound, so a run that converges on
            # its last step is not labeled "max_steps".
            break
        if _check_step_bound(state, agent_cfg):
            break
        if state.retrieval_attempts >= agent_cfg.max_retrieval_attempts:
            state.termination_reason = "max_retrieval_attempts"
            log_audit_event(
                "agent_max_retrieval_attempts_reached", attempts=state.retrieval_attempts
            )
            break
        _emit_event(on_event, "retry_started", state, t_start=t_start)

    if state.termination_reason == "cancelled":
        # No synthesis call: the caller has disconnected.
        state.final_answer = None
        state.citations = []
    else:
        state = _finalize_timed(state, timed_llm, templates, on_event, t_start, pipeline)
    return _finish(_agent_result(state, t_start))
