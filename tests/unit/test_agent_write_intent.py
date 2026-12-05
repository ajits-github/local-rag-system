"""Regression tests for binding agent business writes to the user's request (AUDIT-10).

The model may propose `update_case_status`, but the MCP backend applies it
only when the request's `authorized_case_actions` (or a role-gated
`case_approvals` entry) names that exact `(case_id, new_status)` change.
"""

from __future__ import annotations

import time

import jwt
import pytest

from rag.agent.mcp_client import _render_case_action_outcome, mint_internal_token
from rag.api.auth import VerifiedIdentity
from rag.api.request_auth import resolve_authorized_case_actions as resolve_request_actions
from rag.config import load_config
from rag.mcp.business import store as store_module
from rag.mcp.business.approvals import resolve_authorized_case_actions
from rag.mcp.business.schemas import CaseActionOutcome, CaseApproval
from rag.mcp.business.store import update_case_status
from rag.retrieval.authorization import AuthorizationContext

_SECRET = "agent-write-intent-unit-test-secret"
_ALICE = VerifiedIdentity(
    subject="alice", tenant_id="tenant_alpha", roles=["tenant_alpha_operator"]
)
_RESOLVE_1001 = CaseApproval(case_id="CASE-1001", new_status="resolved")


def _status_of(case_id: str) -> str:
    return store_module._SYNTHETIC_CASES[case_id].status


def _auth_config(monkeypatch: pytest.MonkeyPatch):
    """Config with HS256 auth enabled, keyed to this module's test secret."""
    monkeypatch.setenv("JWT_HS256_SECRET", _SECRET)
    config = load_config()
    jwt_config = config.security.auth.jwt.model_copy(update={"secret_env_var": "JWT_HS256_SECRET"})
    auth_config = config.security.auth.model_copy(update={"enabled": True, "jwt": jwt_config})
    security = config.security.model_copy(update={"auth": auth_config})
    return config.model_copy(update={"security": security})


# --- business store ---------------------------------------------------------------


def test_agent_write_outside_the_request_is_proposed_not_applied():
    """A valid, authorized transition the request never named does not mutate."""
    outcome = update_case_status("CASE-1001", "resolved", _ALICE, [], (), authorized_actions=[])

    assert outcome is not None and outcome.outcome == "action_proposed"
    assert outcome.previous_status == "in_progress"
    assert _status_of("CASE-1001") == "in_progress"


def test_agent_write_named_by_the_request_is_applied():
    """The exact `(case_id, new_status)` pair the request authorized executes."""
    outcome = update_case_status(
        "CASE-1001", "resolved", _ALICE, [], (), authorized_actions=[_RESOLVE_1001]
    )

    assert outcome is not None and outcome.outcome == "executed"
    assert _status_of("CASE-1001") == "resolved"


@pytest.mark.parametrize(
    "authorized",
    [
        CaseApproval(case_id="CASE-1002", new_status="resolved"),
        CaseApproval(case_id="CASE-1001", new_status="closed"),
    ],
)
def test_authorization_for_another_case_or_status_does_not_apply(authorized):
    """An authorization names one exact change; it never covers a different one."""
    outcome = update_case_status(
        "CASE-1001", "resolved", _ALICE, [], (), authorized_actions=[authorized]
    )

    assert outcome is not None and outcome.outcome == "action_proposed"
    assert _status_of("CASE-1001") == "in_progress"


def test_an_approval_also_counts_as_the_requests_authorization():
    """An approver's `case_approvals` entry is explicit consent for that exact change."""
    approver = VerifiedIdentity(
        subject="bob", tenant_id="tenant_beta", roles=["tenant_beta_operator"]
    )
    approval = CaseApproval(case_id="CASE-2001", new_status="closed")

    outcome = update_case_status("CASE-2001", "closed", approver, [], [approval], [])

    assert outcome is not None and outcome.outcome == "executed"


def test_authorization_does_not_skip_the_sensitive_transition_approval():
    """Authorizing resolved -> closed without an approval still returns `approval_required`."""
    operator = VerifiedIdentity(
        subject="bob", tenant_id="tenant_beta", roles=["tenant_beta_operator"]
    )
    close = CaseApproval(case_id="CASE-2001", new_status="closed")

    outcome = update_case_status("CASE-2001", "closed", operator, [], (), [close])

    assert outcome is not None and outcome.outcome == "approval_required"
    assert _status_of("CASE-2001") == "resolved"


def test_unauthorized_caller_still_gets_none_before_the_intent_check():
    """Case access is checked first, so `action_proposed` never confirms a hidden case."""
    other_tenant = VerifiedIdentity(
        subject="eve", tenant_id="tenant_beta", roles=["tenant_beta_operator"]
    )

    assert update_case_status("CASE-1001", "resolved", other_tenant, [], (), []) is None


def test_proposed_action_is_audit_logged(caplog):
    """A refused agent write leaves a `case_action_not_authorized_by_request` event."""
    with caplog.at_level("INFO", logger="rag.audit"):
        update_case_status("CASE-1001", "resolved", _ALICE, [], (), authorized_actions=[])

    messages = [r.getMessage() for r in caplog.records]
    assert "case_action_not_authorized_by_request" in messages
    assert "case_action_executed" not in messages


def test_proposed_outcome_renders_as_not_applied():
    """The evidence text the model sees states plainly that nothing changed."""
    outcome = CaseActionOutcome(
        outcome="action_proposed",
        case_id="CASE-1001",
        previous_status="in_progress",
        new_status="resolved",
        updated_at=store_module._SYNTHETIC_CASES["CASE-1001"].updated_at,
    )

    text = _render_case_action_outcome(outcome)

    assert "not applied" in text and "No change has been made" in text


# --- signed channel ---------------------------------------------------------------


def test_internal_token_carries_the_requests_authorized_actions(monkeypatch):
    """`mint_internal_token` embeds the list and the server reads it back."""
    config = _auth_config(monkeypatch)
    auth = AuthorizationContext(tenant_id="tenant_alpha", roles=["tenant_alpha_operator"])

    token = mint_internal_token(auth, config, (), [_RESOLVE_1001])

    assert resolve_authorized_case_actions({"authorization": f"Bearer {token}"}, config) == [
        _RESOLVE_1001
    ]


def test_internal_token_without_the_claim_authorizes_nothing(monkeypatch):
    """An agent call with no authorized actions is enforced with an empty list, not skipped."""
    config = _auth_config(monkeypatch)
    auth = AuthorizationContext(tenant_id="tenant_alpha", roles=["tenant_alpha_operator"])

    token = mint_internal_token(auth, config)

    assert resolve_authorized_case_actions({"authorization": f"Bearer {token}"}, config) == []


def test_direct_caller_token_is_not_an_agent_call(monkeypatch):
    """A user's own token returns `None`: the caller is invoking the tool directly."""
    config = _auth_config(monkeypatch)
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": "alice",
            "tenant_id": "tenant_alpha",
            "roles": ["tenant_alpha_operator"],
            "iat": now,
            "exp": now + 60,
            "authorized_case_actions": [_RESOLVE_1001.model_dump()],
        },
        _SECRET,
        algorithm="HS256",
    )

    assert resolve_authorized_case_actions({"authorization": f"Bearer {token}"}, config) is None


def test_mint_rejects_authorized_actions_over_the_configured_maximum(monkeypatch):
    """The token-side bound matches the API boundary's limit."""
    config = _auth_config(monkeypatch)
    auth = AuthorizationContext(tenant_id="tenant_alpha", roles=["tenant_alpha_operator"])
    limit = config.mcp.business_actions.max_case_approvals_per_request
    too_many = [CaseApproval(case_id=f"CASE-{i}", new_status="resolved") for i in range(limit + 1)]

    with pytest.raises(RuntimeError, match="authorized_case_actions"):
        mint_internal_token(auth, config, (), too_many)


# --- API boundary -----------------------------------------------------------------


def test_request_authorization_is_dropped_for_an_unauthenticated_caller():
    """Without a verified identity the field never reaches the agent."""
    assert resolve_request_actions(None, [_RESOLVE_1001]) == []


def test_request_authorization_is_kept_for_a_verified_caller():
    """A verified caller may authorize changes for themselves."""
    assert resolve_request_actions(_ALICE, [_RESOLVE_1001]) == [_RESOLVE_1001]
