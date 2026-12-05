"""`POST /agent/query/stream`: Server-Sent Events for live agent progress.

Additional to, not a replacement for, `POST /agent/query` (`agent_query.py`);
both share the same JWT-precedence/DoS-limit logic and DI singletons.

POST, not GET, to match `/agent/query`'s JSON body shape. This means the
browser's native `EventSource` (GET-only) cannot consume it directly;
callers hand-parse the `text/event-stream` frames off a streamed `fetch`
response instead.

`run_agent` is synchronous and runs in Starlette's worker threadpool so the
event loop stays free to stream events as they arrive. A client disconnect
sets a cooperative `threading.Event` that `run_agent`'s bounded tool-call
loop checks once per iteration (see `rag.agent.graph.run_agent`'s
`cancel_event` parameter), so an abandoned stream stops making further
LLM/DB/retrieval calls once the current iteration's checkpoint is reached,
rather than always running to completion. It does not interrupt a node
call already in progress.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from rag.agent.events import AgentEvent
from rag.agent.graph import AgentRunResult, run_agent
from rag.agent.state import AgentState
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
from rag.api.routers.agent_query import AgentQueryRequest, AgentQueryResponse, _tool_call_details
from rag.api.routers.query import SourceItem
from rag.config import AppConfig
from rag.embedders.base import Embedder
from rag.generation.base import LLM
from rag.graph.client import Neo4jClient
from rag.graph.retrieval import GraphRetriever
from rag.logging_config import get_request_id
from rag.retrieval.pipeline import RetrievalPipeline
from rag.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter()
_limiter = get_rate_limiter()

_QUEUE_DONE = object()

#: How often the SSE consumer loop polls `request.is_disconnected()` while
#: waiting for the next queue item (see DIST-005 in KNOWN_ISSUES.md). A
#: lower value notices a disconnect sooner at the cost of more frequent
#: `is_disconnected()` checks; this value is only ever reached while no
#: new AgentEvent/result is available, never on the hot path.
_DISCONNECT_POLL_SECONDS = 1.0


def _agent_rate_limit_string() -> str:
    """Return the current `requests_per_minute` config value as a slowapi limit string.

    Same shared budget as `/agent/query`.
    """
    return f"{get_config().security.rate_limit.requests_per_minute}/minute"


def _sse_message(event_type: str, payload: str) -> str:
    """Render one `text/event-stream` message."""
    return f"event: {event_type}\ndata: {payload}\n\n"


def _run_agent_in_thread(
    state: AgentState,
    *,
    pipeline: RetrievalPipeline,
    vectorstore: VectorStore,
    embedder: Embedder,
    llm: LLM,
    config: AppConfig,
    mcp_app: Starlette | None,
    queue: asyncio.Queue[Any],
    loop: asyncio.AbstractEventLoop,
    cancel_event: threading.Event,
    graph_retriever: GraphRetriever | None,
    graph_client: Neo4jClient | None,
) -> None:
    """Run `run_agent` synchronously, pushing events and the final result onto `queue`.

    Executed in a worker thread (via `run_in_threadpool`); `queue` belongs
    to the event loop thread, so every push is scheduled back onto the
    loop with `call_soon_threadsafe` rather than called directly.
    `cancel_event` is threaded straight through to `run_agent`, which
    checks it cooperatively between bounded tool-call loop iterations.
    """

    def _on_event(event: AgentEvent) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    try:
        result = run_agent(
            state,
            pipeline=pipeline,
            vectorstore=vectorstore,
            embedder=embedder,
            llm=llm,
            config=config,
            mcp_app=mcp_app,
            on_event=_on_event,
            cancel_event=cancel_event,
            graph_retriever=graph_retriever,
            graph_client=graph_client,
        )
        loop.call_soon_threadsafe(queue.put_nowait, result)
    except Exception as exc:  # never let a worker-thread exception hang the stream
        logger.warning(
            "agent_stream_failed",
            extra={"component": "agent_stream", "error_type": type(exc).__name__},
            exc_info=True,
        )
        loop.call_soon_threadsafe(queue.put_nowait, exc)
    finally:
        loop.call_soon_threadsafe(queue.put_nowait, _QUEUE_DONE)


def _final_response(result: AgentRunResult, request_id: str | None) -> AgentQueryResponse:
    """Build the same response shape `/agent/query` returns, for the final SSE event.

    `request_id` is threaded in explicitly rather than read from
    `rag.logging_config.get_request_id()` at this point: this function
    runs deep inside an async generator driven by Starlette's own
    response-streaming machinery, well after `RequestIDMiddleware`'s
    `dispatch()` may already have reset the contextvar in its `finally`
    block. Capturing the value once, synchronously, in
    `agent_query_stream` itself (before the `StreamingResponse`/generator
    exist at all) sidesteps that race entirely.
    """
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
        request_id=request_id,
        context_engineering=final_state.context_engineering,
    )


async def _stream_agent_query(
    request: Request,
    state: AgentState,
    pipeline: RetrievalPipeline,
    vectorstore: VectorStore,
    embedder: Embedder,
    llm: LLM,
    config: AppConfig,
    mcp_app: Starlette | None,
    request_id: str | None,
    graph_retriever: GraphRetriever | None,
    graph_client: Neo4jClient | None,
) -> AsyncIterator[str]:
    """Yield `text/event-stream` messages for one agent run, ending in `completed`/`terminated`.

    `state` must already be fully built and validated by
    `_build_validated_agent_state` before this generator starts: an async
    generator's body doesn't run until its first `__anext__()`, which
    Starlette calls only after already sending the `StreamingResponse`'s
    200 status. Validating inside this function would mean an invalid
    request gets a committed 200 before the rejection is raised, instead
    of a clean 4xx.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancel_event = threading.Event()
    task = asyncio.ensure_future(
        run_in_threadpool(
            _run_agent_in_thread,
            state,
            pipeline=pipeline,
            vectorstore=vectorstore,
            embedder=embedder,
            llm=llm,
            config=config,
            mcp_app=mcp_app,
            queue=queue,
            loop=loop,
            cancel_event=cancel_event,
            graph_retriever=graph_retriever,
            graph_client=graph_client,
        )
    )

    try:
        while True:
            # A long-running node (in practice, an LLM call that emits no
            # intermediate AgentEvent) can leave the queue empty for tens
            # of seconds. A bare `await queue.get()` would block for that
            # whole time with no chance to notice a client disconnect, so
            # cancellation was only ever checked *between* queue items,
            # never while waiting for one. Poll with a bounded timeout
            # instead, checking `is_disconnected()` on every timeout, so a
            # disconnect is noticed within one poll interval regardless of
            # how long the current node takes.
            try:
                item = await asyncio.wait_for(queue.get(), timeout=_DISCONNECT_POLL_SECONDS)
            except TimeoutError:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                continue
            if item is _QUEUE_DONE:
                break
            if await request.is_disconnected():
                # Signal the worker thread's run_agent() to stop at its next
                # cooperative checkpoint instead of running to completion for a
                # client that's no longer listening. The `finally: await task`
                # below still waits for that checkpoint to actually be reached
                # (a node call already in progress is never interrupted mid-flight).
                cancel_event.set()
                break
            if isinstance(item, AgentEvent):
                if item.event_type in ("completed", "terminated"):
                    # Superseded by the richer AgentRunResult-based terminal event
                    # below (same event_type, but the full /agent/query response
                    # shape). Never emit both.
                    continue
                yield _sse_message(item.event_type, item.model_dump_json())
            elif isinstance(item, Exception):
                yield _sse_message(
                    "terminated", '{"event_type": "terminated", "termination_reason": "error"}'
                )
            elif isinstance(item, AgentRunResult):
                response = _final_response(item, request_id)
                event_type = (
                    "completed" if item.state.termination_reason == "synthesized" else "terminated"
                )
                yield _sse_message(event_type, response.model_dump_json())
    finally:
        # Covers every exit path this `try` didn't already set it on,
        # including the generator itself being torn down (GeneratorExit)
        # by the ASGI server rather than exiting its own loop normally.
        # Idempotent: `threading.Event.set()` on an already-set event is a
        # safe no-op, so this never conflicts with the explicit `set()`
        # calls above.
        cancel_event.set()
        await task


def _build_validated_agent_state(
    body: AgentQueryRequest,
    identity: VerifiedIdentity | None = Depends(get_current_identity),
    config: AppConfig = Depends(get_config),
) -> AgentState:
    """Validate the request and build its `AgentState`, before any heavy DI resolves.

    Declared as its own dependency, listed *before* `pipeline`/
    `vectorstore`/`embedder`/`llm` in `agent_query_stream`'s signature:
    FastAPI resolves `Depends()` parameters in signature order and stops
    at the first one that raises, so a rejected request never resolves
    the singleton getters in `api/deps.py` (each expensive to build cold:
    model load, DB pool open).

    Parameters
    ----------
    body : AgentQueryRequest
        The request body.
    identity : VerifiedIdentity | None
        The verified caller identity, or `None` when JWT auth is disabled
        (see `get_current_identity`; also resolved ahead of the heavy
        singletons as a side effect of being this dependency's own
        sub-dependency).
    config : AppConfig
        Application configuration.

    Returns
    -------
    AgentState
        The initial agent state for `run_agent`.

    Raises
    ------
    HTTPException
        404 when `config.observability.live_events.enabled` is `False`;
        422 when `body.query`/`body.filters` violate `security.dos_limits`.
    """
    if not config.observability.live_events.enabled:
        raise HTTPException(status_code=404, detail="Live agent events are disabled")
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
    return AgentState(
        original_query=body.query,
        authorization_context=auth,
        filters=filters,
        case_approvals=case_approvals,
        authorized_case_actions=resolve_authorized_case_actions(
            identity, body.authorized_case_actions
        ),
        conversation_history=body.conversation_history or [],
    )


@router.post("/agent/query/stream")
@_limiter.limit(_agent_rate_limit_string)
def agent_query_stream(
    request: Request,
    state: AgentState = Depends(_build_validated_agent_state),
    pipeline: RetrievalPipeline = Depends(get_retrieval_pipeline),
    vectorstore: VectorStore = Depends(get_vectorstore),
    embedder: Embedder = Depends(get_embedder),
    llm: LLM = Depends(get_llm),
    config: AppConfig = Depends(get_config),
    mcp_app: Starlette | None = Depends(get_mcp_asgi_app),
    graph_retriever: GraphRetriever | None = Depends(get_graph_retriever),
    graph_client: Neo4jClient | None = Depends(get_graph_client),
) -> StreamingResponse:
    """Stream live progress for the query in `state` through the bounded agent graph.

    Parameters
    ----------
    request : Request
        The raw HTTP request; required by `slowapi`'s rate-limit
        decorator and disconnect detection.
    state : AgentState
        The validated initial agent state, built by
        `_build_validated_agent_state` (request-body parsing,
        DoS-limit enforcement, and authorization-context construction all
        happen there, ahead of the dependencies below).
    pipeline, vectorstore, embedder, llm, config, mcp_app, graph_retriever, graph_client
        Same injected singletons `/agent/query` uses. Declared *after*
        `state` so a rejected request never resolves them; see
        `_build_validated_agent_state`'s docstring.

    Returns
    -------
    StreamingResponse
        `text/event-stream`: a safe operational event per state-machine
        transition (see `rag.agent.events.AgentEvent`), ending in one
        `completed` or `terminated` event carrying the same payload shape
        as `/agent/query`'s JSON response.
    """
    request_id = get_request_id()
    return StreamingResponse(
        _stream_agent_query(
            request,
            state,
            pipeline,
            vectorstore,
            embedder,
            llm,
            config,
            mcp_app,
            request_id,
            graph_retriever,
            graph_client,
        ),
        media_type="text/event-stream",
    )
