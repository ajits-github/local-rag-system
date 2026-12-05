"""Shared request-boundary security checks used by every query-shaped router.

Extracted from `routers/query.py` so `agent_query.py`/`agent_stream.py`
reuse the exact same, already-tested JWT-precedence and DoS-limit logic
rather than re-implementing it.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from fastapi import HTTPException

from rag.api.auth import VerifiedIdentity
from rag.audit import log_audit_event, pseudonymous_subject
from rag.config import AppConfig
from rag.context.types import ConversationTurn
from rag.mcp.business.schemas import CaseApproval
from rag.retrieval.authorization import AuthorizationContext
from rag.retrieval.scope import DatasetScopeError, scope_filters
from rag.vectorstore.base import ALLOWED_FILTER_FIELDS


def build_authorization_context(
    identity: VerifiedIdentity | None,
    tenant_id: str | None,
    roles: list[str] | None,
    as_of: date | None,
    require_trust_level: str | None,
    version_scope: Literal["current", "history"] = "current",
) -> AuthorizationContext | None:
    """Build the `AuthorizationContext` for one request.

    When `identity` is present, tenant and role claims come strictly from
    the verified JWT identity. If the caller's own `tenant_id`/`roles`
    disagree, this logs a `forged_claim_attempt` event but does not use
    those values for authorization.

    When no verified identity is present, falls back to the caller-
    supplied `tenant_id`/`roles`/`as_of`/`require_trust_level`. That path
    is used when JWT auth is disabled, or when insecure development mode
    allows a request without a token.

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    tenant_id, roles : str | None, list[str] | None
        Caller-supplied identity claims (only trusted when `identity` is
        `None`. See above).
    as_of : date | None
        Freshness resolution date; always honored (a query parameter,
        not an identity claim).
    require_trust_level : str | None
        Required trust level; always honored, same reasoning as `as_of`.
    version_scope : {"current", "history"}, optional
        Version selection; always honored, same reasoning as `as_of`. It
        never relaxes tenant, role, or trust enforcement.

    Returns
    -------
    AuthorizationContext | None
        `None` means fully unrestricted retrieval.
    """
    if identity is not None:
        body_tenant_differs = tenant_id is not None and tenant_id != identity.tenant_id
        body_roles_differ = bool(roles) and set(roles or []) != set(identity.roles)
        if body_tenant_differs or body_roles_differ:
            log_audit_event(
                "forged_claim_attempt",
                subject=pseudonymous_subject(identity.subject),
                verified_tenant_id=identity.tenant_id,
                body_tenant_id=tenant_id,
            )
        return AuthorizationContext(
            tenant_id=identity.tenant_id,
            roles=identity.roles,
            as_of=as_of,
            require_trust_level=require_trust_level,
            version_scope=version_scope,
        )

    has_auth_fields = (
        tenant_id is not None
        or roles
        or as_of is not None
        or require_trust_level is not None
        or version_scope != "current"
    )
    return (
        AuthorizationContext(
            tenant_id=tenant_id,
            roles=roles or [],
            as_of=as_of,
            require_trust_level=require_trust_level,
            version_scope=version_scope,
        )
        if has_auth_fields
        else None
    )


def resolve_trusted_tenant_id(
    identity: VerifiedIdentity | None, tenant_id: str | None
) -> str | None:
    """Resolve a trusted `tenant_id`, using `build_authorization_context`'s own precedence rule.

    For callers (e.g. `POST /feedback`) that need only a trusted
    `tenant_id`, not a full `AuthorizationContext`. A verified identity's
    `tenant_id` always wins; a disagreeing caller-supplied `tenant_id` is
    logged as `forged_claim_attempt` but never used, exactly like
    `build_authorization_context`.

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    tenant_id : str | None
        Caller-supplied `tenant_id` (only trusted when `identity` is
        `None`).

    Returns
    -------
    str | None
        The trusted tenant id, or `None` when no tenant was asserted.
    """
    if identity is not None:
        if tenant_id is not None and tenant_id != identity.tenant_id:
            log_audit_event(
                "forged_claim_attempt",
                subject=pseudonymous_subject(identity.subject),
                verified_tenant_id=identity.tenant_id,
                body_tenant_id=tenant_id,
            )
        return identity.tenant_id
    return tenant_id


def enforce_dos_limits(
    query: str, top_k: int | None, filters: dict[str, Any] | None, config: AppConfig
) -> None:
    """Reject oversized requests with a 422, per `security.dos_limits`.

    Parameters
    ----------
    query : str
        The request's query text.
    top_k : int | None
        The request's `top_k`, if supplied.
    filters : dict[str, Any] | None
        The request's `filters`, if supplied.
    config : AppConfig
        Application configuration.

    Raises
    ------
    HTTPException
        422, when `query`/`top_k`/`filters` exceed their configured bound,
        when `top_k` is less than 1, or when `filters` names a key outside
        `rag.vectorstore.base.ALLOWED_FILTER_FIELDS`.
    """
    limits = config.security.dos_limits
    if len(query) > limits.max_query_length:
        log_audit_event("oversized_request_rejected", field="query", limit=limits.max_query_length)
        raise HTTPException(
            status_code=422,
            detail=f"query exceeds maximum length of {limits.max_query_length} characters",
        )
    if top_k is not None and top_k < 1:
        log_audit_event("oversized_request_rejected", field="top_k", reason="below_minimum")
        raise HTTPException(status_code=422, detail="top_k must be >= 1")
    if top_k is not None and top_k > limits.max_top_k:
        log_audit_event("oversized_request_rejected", field="top_k", limit=limits.max_top_k)
        raise HTTPException(status_code=422, detail=f"top_k exceeds maximum of {limits.max_top_k}")
    if filters is not None:
        filters_bytes = len(json.dumps(filters).encode("utf-8"))
        if filters_bytes > limits.max_filters_bytes:
            log_audit_event(
                "oversized_request_rejected", field="filters", limit=limits.max_filters_bytes
            )
            raise HTTPException(
                status_code=422,
                detail=f"filters exceeds maximum size of {limits.max_filters_bytes} bytes",
            )
        # Validated here, at the request boundary, rather than left to surface
        # from PgVectorStore._build_where_clause's bare ValueError: an unknown
        # filter key must be a clean 422, never an unhandled 500 with an
        # internal exception message in the response body. Reuses the exact
        # same whitelist the vectorstore itself enforces, so this can never
        # drift into rejecting (or silently allowing) a different set of keys.
        unknown_keys = sorted(set(filters) - ALLOWED_FILTER_FIELDS)
        if unknown_keys:
            log_audit_event(
                "invalid_filter_field_rejected", field="filters", unknown_keys=unknown_keys
            )
            raise HTTPException(
                status_code=422,
                detail=f"Unknown filter field(s): {', '.join(unknown_keys)}",
            )


def enforce_dataset_scope(
    filters: dict[str, Any] | None, config: AppConfig
) -> dict[str, Any] | None:
    """Return `filters` scoped per `retrieval.dataset_scope`, or reject with a 422.

    Parameters
    ----------
    filters : dict[str, Any] | None
        The request's `filters`, already checked by `enforce_dos_limits`.
    config : AppConfig
        Application configuration.

    Returns
    -------
    dict[str, Any] | None
        `filters` with the configured default `dataset_id` filled in when
        the request named none; unchanged otherwise.

    Raises
    ------
    HTTPException
        422, when no `dataset_id` is named or configured and
        `missing_dataset_policy` is `reject`.
    """
    try:
        return scope_filters(filters, config)
    except DatasetScopeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def enforce_history_limits(
    conversation_history: list[ConversationTurn] | None, config: AppConfig
) -> None:
    """Reject a request whose `conversation_history` exceeds its configured bounds.

    This system has no server-side session store (see
    `rag.context.history`'s module docstring): a multi-turn caller
    re-sends prior turns on every request, so this is the request-size
    boundary check for that field, the same role `enforce_dos_limits`
    plays for `query`/`top_k`/`filters`.

    Parameters
    ----------
    conversation_history : list[ConversationTurn] | None
        The request's `conversation_history` field, if supplied.
    config : AppConfig
        Application configuration; reads
        `security.dos_limits.max_history_turns`/`max_history_turn_chars`.

    Raises
    ------
    HTTPException
        422, when the list is too long or any one turn's `content` is
        too long.
    """
    if not conversation_history:
        return
    limits = config.security.dos_limits
    if len(conversation_history) > limits.max_history_turns:
        log_audit_event(
            "oversized_request_rejected",
            field="conversation_history",
            limit=limits.max_history_turns,
        )
        raise HTTPException(
            status_code=422,
            detail=f"conversation_history exceeds maximum of {limits.max_history_turns} turns",
        )
    for turn in conversation_history:
        if len(turn.content) > limits.max_history_turn_chars:
            log_audit_event(
                "oversized_request_rejected",
                field="conversation_history_turn",
                limit=limits.max_history_turn_chars,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    "a conversation_history turn exceeds maximum length of "
                    f"{limits.max_history_turn_chars} characters"
                ),
            )


def enforce_case_approval_limits(
    case_approvals: list[CaseApproval] | None,
    config: AppConfig,
    field: str = "case_approvals",
) -> None:
    """Reject a request carrying more `case_approvals` than the configured maximum.

    A runtime-config-driven check (not a Pydantic field constraint),
    matching `enforce_dos_limits`'s own reasoning: the bound must read
    from `config`, not a value baked into the request model at
    class-definition time. Bounds the number of approvals that can reach
    `mint_internal_token`'s `case_approvals` claim.

    Parameters
    ----------
    case_approvals : list[CaseApproval] | None
        The request's `case_approvals` field, if supplied.
    config : AppConfig
        Application configuration; reads
        `mcp.business_actions.max_case_approvals_per_request`.
    field : str
        The request field being checked, named in the error and audit event.
        The same limit bounds `authorized_case_actions`.

    Raises
    ------
    HTTPException
        422, when the list exceeds the configured maximum.
    """
    if not case_approvals:
        return
    limit = config.mcp.business_actions.max_case_approvals_per_request
    if len(case_approvals) > limit:
        log_audit_event("oversized_request_rejected", field=field, limit=limit)
        raise HTTPException(status_code=422, detail=f"{field} exceeds maximum of {limit} entries")


def resolve_case_approvals(
    identity: VerifiedIdentity | None,
    case_approvals: list[CaseApproval] | None,
    config: AppConfig,
) -> list[CaseApproval]:
    """Return `case_approvals` only when the verified caller holds an approval role.

    Never trusts an unauthenticated caller or one lacking a configured
    approval role. A rejected attempt is audit-logged (reusing
    `authorization_denied`, the same event other elevated-capability
    denials use); the request still proceeds, simply without the
    requested approval attached.

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    case_approvals : list[CaseApproval] | None
        The request's `case_approvals` field, if supplied.
    config : AppConfig
        Application configuration; reads
        `mcp.business_actions.approval_roles`.

    Returns
    -------
    list[CaseApproval]
        `case_approvals` unchanged if the caller is authorized to grant
        it, otherwise an empty list.
    """
    if not case_approvals:
        return []
    if identity is None:
        log_audit_event(
            "authorization_denied", action="case_status_approval", reason="unauthenticated"
        )
        return []
    approval_roles = set(config.mcp.business_actions.approval_roles)
    if not set(identity.roles) & approval_roles:
        log_audit_event(
            "authorization_denied",
            action="case_status_approval",
            subject=pseudonymous_subject(identity.subject),
            reason="missing_approval_role",
        )
        return []
    return case_approvals


def resolve_authorized_case_actions(
    identity: VerifiedIdentity | None,
    authorized_case_actions: list[CaseApproval] | None,
) -> list[CaseApproval]:
    """Return the case changes the request authorizes, only for a verified caller.

    Any verified caller may authorize changes for themselves; whether the
    change is allowed is still decided by the business backend (case
    access, valid transition, and approval for a sensitive one). Without
    a verified identity the field is dropped and audit-logged.

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    authorized_case_actions : list[CaseApproval] | None
        The request's `authorized_case_actions` field, if supplied.

    Returns
    -------
    list[CaseApproval]
        The supplied list for a verified caller, otherwise an empty list.
    """
    if not authorized_case_actions:
        return []
    if identity is None:
        log_audit_event(
            "authorization_denied", action="case_action_authorization", reason="unauthenticated"
        )
        return []
    return authorized_case_actions
