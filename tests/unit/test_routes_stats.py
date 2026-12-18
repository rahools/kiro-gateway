"""Route tests for GET /stats (kiro.routes_stats).

Uses the session-scoped ``test_client`` fixture, so the real ShimService and
routes run end-to-end with ACPClient patched. Counters are shared across the
session, so assertions compare before/after deltas.
"""
from __future__ import annotations

from typing import Any

import pytest

from kiro.acp_client import ACPClient
from kiro.session_store import SessionStore
from kiro.shim_service import ShimService


@pytest.fixture(autouse=True)
def real_shim(test_client):
    """Install a fresh real ShimService (other tests may leave a fake one)."""
    state = test_client.app.state
    original = getattr(state, "shim_service", None)
    state.shim_service = ShimService(state.acp_client)
    yield state.shim_service
    state.shim_service = original


@pytest.fixture
def fresh_usage_cache(test_client):
    """Drop the app's account usage cache so each test fetches again."""
    test_client.app.state.account_usage_cache = None
    yield
    test_client.app.state.account_usage_cache = None


def _stats(client, headers, **params: Any) -> dict:
    resp = client.get("/stats", headers=headers, params=params)
    assert resp.status_code == 200, resp.text
    return resp.json()


_OPENAI = {"model": "claude-sonnet-4.6", "messages": [{"role": "user", "content": "hi"}]}
_ANTHROPIC = {
    "model": "claude-sonnet-4.6", "max_tokens": 64,
    "messages": [{"role": "user", "content": "hi"}],
}


class TestStatsSuccess:
    def test_shape(self, test_client, openai_headers, fresh_usage_cache):
        body = _stats(test_client, openai_headers)

        assert set(body) == {
            "version", "uptime_seconds", "kiro_cli", "turns", "conversations",
            "credits", "last_context_usage_percentage", "account_usage",
        }
        assert body["kiro_cli"]["alive"] is True
        assert "uptime_seconds" in body["kiro_cli"]
        assert set(body["turns"]) == {"total", "done", "error", "aborted", "active"}
        assert set(body["credits"]) == {"since_start", "last_turn"}

    def test_turns_counted_for_both_shims_and_modes(
        self, test_client, openai_headers, anthropic_headers
    ):
        before = _stats(test_client, openai_headers, account_usage=False)["turns"]

        assert test_client.post("/v1/chat/completions", json=_OPENAI, headers=openai_headers).status_code == 200
        with test_client.stream(
            "POST", "/v1/chat/completions", json={**_OPENAI, "stream": True}, headers=openai_headers
        ) as resp:
            assert resp.status_code == 200
            resp.read()
        assert test_client.post("/v1/messages", json=_ANTHROPIC, headers=anthropic_headers).status_code == 200
        with test_client.stream(
            "POST", "/v1/messages", json={**_ANTHROPIC, "stream": True}, headers=anthropic_headers
        ) as resp:
            assert resp.status_code == 200
            resp.read()

        after = _stats(test_client, openai_headers, account_usage=False)["turns"]
        assert after["done"] - before["done"] == 4
        assert after["total"] - before["total"] == 4
        assert after["active"] == 0

    def test_credits_from_done_metadata_are_summed(
        self, test_client, openai_headers, monkeypatch
    ):
        async def prompt_with_credits(self, params) -> dict:
            return {
                "content": "ok", "tool_calls": [], "finish_reason": "stop", "usage": {},
                "metadata": {"credits": 0.75, "context_usage_percentage": 21.0},
            }

        async def stream_with_credits(self, params):
            yield {"type": "text", "content": "ok"}
            yield {"type": "done", "finish_reason": "stop", "usage": {},
                   "metadata": {"credits": 0.25}}

        monkeypatch.setattr(ACPClient, "prompt", prompt_with_credits)
        monkeypatch.setattr(ACPClient, "prompt_stream", stream_with_credits)
        before = _stats(test_client, openai_headers, account_usage=False)["credits"]["since_start"]

        test_client.post("/v1/chat/completions", json=_OPENAI, headers=openai_headers)
        with test_client.stream(
            "POST", "/v1/chat/completions", json={**_OPENAI, "stream": True}, headers=openai_headers
        ) as resp:
            resp.read()

        body = _stats(test_client, openai_headers, account_usage=False)
        assert body["credits"]["since_start"] - before == pytest.approx(1.0)
        assert body["credits"]["last_turn"] == 0.25
        assert body["last_context_usage_percentage"] == 21.0

    def test_account_usage_from_kiro_usage(self, test_client, openai_headers, fresh_usage_cache):
        usage = _stats(test_client, openai_headers)["account_usage"]

        assert usage["credits_used_percent"] == 47.74
        assert usage["plan_name"] == "KIRO POWER"
        assert usage["resets_on"] == "2027-01-01"
        assert usage["error"] is None
        assert isinstance(usage["fetched_at"], float)

    def test_account_usage_is_cached_between_calls(
        self, test_client, openai_headers, fresh_usage_cache, monkeypatch
    ):
        calls = 0

        async def counting_fetch(self, timeout: float = 30.0) -> dict:
            nonlocal calls
            calls += 1
            return {"success": True, "message": "Credits (1 of 10 covered in plan), 10%"}

        monkeypatch.setattr(ACPClient, "fetch_account_usage", counting_fetch)
        _stats(test_client, openai_headers)
        second = _stats(test_client, openai_headers)

        assert calls == 1
        assert second["account_usage"]["credits_used_percent"] == 10.0

    def test_account_usage_can_be_skipped(
        self, test_client, openai_headers, fresh_usage_cache, monkeypatch
    ):
        async def must_not_run(self, timeout: float = 30.0) -> dict:
            raise AssertionError("fetch_account_usage called")

        monkeypatch.setattr(ACPClient, "fetch_account_usage", must_not_run)
        assert _stats(test_client, openai_headers, account_usage=False)["account_usage"] is None


class TestStatsErrors:
    def test_missing_key_is_401(self, test_client):
        assert test_client.get("/stats").status_code == 401

    def test_wrong_key_is_401(self, test_client):
        resp = test_client.get("/stats", headers={"Authorization": "Bearer wrong"})
        assert resp.status_code == 401

    def test_usage_failure_is_reported_not_raised(
        self, test_client, openai_headers, fresh_usage_cache, monkeypatch
    ):
        async def failing_fetch(self, timeout: float = 30.0) -> dict:
            return {"success": False, "message": "Not logged in"}

        monkeypatch.setattr(ACPClient, "fetch_account_usage", failing_fetch)
        usage = _stats(test_client, openai_headers)["account_usage"]

        assert usage["credits_used_percent"] is None
        assert usage["error"] == "Not logged in"


class TestStatsEdgeCases:
    def test_conversations_null_when_reuse_off(self, test_client, openai_headers):
        state = test_client.app.state
        state.shim_service = ShimService(state.acp_client, session_store=None)
        body = _stats(test_client, openai_headers, account_usage=False)
        assert body["conversations"] is None

    def test_conversations_reported_when_reuse_on(self, test_client, openai_headers):
        state = test_client.app.state
        state.shim_service = ShimService(state.acp_client, session_store=SessionStore())
        body = _stats(test_client, openai_headers, account_usage=False)
        assert body["conversations"] == {"remembered": 0, "responses": 0}

    def test_non_service_shim_does_not_break_stats(self, test_client, openai_headers):
        from unittest.mock import MagicMock

        test_client.app.state.shim_service = MagicMock()
        body = _stats(test_client, openai_headers, account_usage=False)
        assert body["turns"] is None
        assert body["conversations"] is None
