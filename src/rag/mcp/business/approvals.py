"""Resolves pre-authorized case-status approvals from an MCP call's transport.

Independent of `rag.mcp.identity`: identity resolution establishes *who*
is calling, this resolves one additional, optional claim minted only by
`rag.agent.mcp_client.mint_internal_token` (`case_approvals`), so the
general identity model never carries a business-specific concept. Never
reads a tool argument; a malformed or unverifiable token yields no
approvals rather than raising, since identity resolution on the same
call already fails the request closed for a genuinely invalid token.

A verifiable JWT alone is not enough to grant an approval: this deployment's
tokens are minted and verified in the same trust domain (see `JWTConfig`'s
docstring), so any caller able to mint themselves an ordinary token could
otherwise attach a `case_approvals` claim to it directly and bypass
`rag.api.request_auth.resolve_case_approvals`'s role gate entirely by
calling the MCP server directly instead of `POST /agent/query`. `case_
approvals` is honored only on a token that is unambiguously an internal
service token (`sub`/`token_use` match `mint_internal_token`'s fixed
markers), and only when that same token's own `roles` claim -- the
original caller's already-role-gated roles, embedded by `mint_internal_
token` -- still intersects `mcp.business_actions.approval_roles`.

`authorized_case_actions` is read from the same internal token: the exact
changes the end user's agent request named. An agent write outside that
list is refused, so the model can propose a change but never authorize one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jwt
from pydantic import ValidationError

from rag.config import AppConfig
from rag.mcp.business.schemas import MAX_CASE_APPROVALS, CaseApproval


def _internal_service_claims(
    headers: Mapping[str, str] | None, config: AppConfig
) -> dict[str, Any] | None:
    """Return the verified claims of an internal service token, or `None` for any other call."""
    if not config.security.auth.enabled:
        return None

    header = None
    if headers is not None:
        header = headers.get("authorization") or headers.get("Authorization")
    if header is None:
        return None

    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None

    jwt_config = config.security.auth.jwt
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            config.jwt_signing_key(),
            algorithms=[jwt_config.algorithm],
            issuer=jwt_config.issuer,
            audience=jwt_config.audience,
            leeway=jwt_config.leeway_seconds,
            options={"require": []},
        )
    except jwt.InvalidTokenError:
        return None

    if claims.get("sub") != config.mcp.client.internal_token_subject:
        return None
    if claims.get("token_use") != "mcp_internal_service":
        return None
    return claims


def _parse_case_actions(raw: object) -> list[CaseApproval]:
    """Validate a claim's list of `(case_id, new_status)` pairs, dropping malformed entries."""
    if not isinstance(raw, list):
        return []
    parsed: list[CaseApproval] = []
    for item in raw[:MAX_CASE_APPROVALS]:
        try:
            parsed.append(CaseApproval.model_validate(item))
        except ValidationError:
            continue
    return parsed


def resolve_case_action_approvals(
    headers: Mapping[str, str] | None, config: AppConfig
) -> list[CaseApproval]:
    """Extract this call's `case_approvals` claim from its bearer token, if any.

    Parameters
    ----------
    headers : Mapping[str, str] | None
        The current MCP request's transport headers.
    config : AppConfig
        Application configuration; reads `security.auth.jwt` for the
        same signing key/algorithm/issuer/audience `verify_jwt` uses.

    Returns
    -------
    list[CaseApproval]
        The approved `(case_id, new_status)` pairs, or an empty list
        when auth is disabled, no token is present, the token doesn't
        verify, the token is not recognized as an internal service
        token, that token's own `roles` claim holds no approval role,
        or the claim is missing or malformed.
    """
    claims = _internal_service_claims(headers, config)
    if claims is None:
        return []
    approval_roles = set(config.mcp.business_actions.approval_roles)
    token_roles = set(claims.get("roles") or [])
    if not token_roles & approval_roles:
        return []
    return _parse_case_actions(claims.get("case_approvals") or [])


def resolve_authorized_case_actions(
    headers: Mapping[str, str] | None, config: AppConfig
) -> list[CaseApproval] | None:
    """Extract the case changes the end user's agent request explicitly authorized.

    Parameters
    ----------
    headers : Mapping[str, str] | None
        The current MCP request's transport headers.
    config : AppConfig
        Application configuration.

    Returns
    -------
    list[CaseApproval] | None
        `None` when the call does not carry an internal service token, so
        the caller is acting directly rather than through the agent.
        Otherwise the token's `authorized_case_actions` pairs, empty when
        the claim is missing or malformed, so an agent write is refused
        unless the request named that exact change.
    """
    claims = _internal_service_claims(headers, config)
    if claims is None:
        return None
    return _parse_case_actions(claims.get("authorized_case_actions") or [])
