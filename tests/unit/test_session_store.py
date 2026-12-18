"""Tests for conversation session reuse (``ACP_SESSION_REUSE``).

Covers the pure matching helpers and :class:`SessionStore` in
``kiro/session_store.py``, the reuse paths in :class:`ShimService`, and
Responses API ``previous_response_id`` chaining through the real routes. No
kiro-cli is spawned: ShimService runs against :class:`ReuseACP`, and the route
tests use the conftest ``test_client`` (patched ACPClient).
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from kiro.acp_client import ACPError
from kiro.acp_models import FilesystemRoot, PromptMessage
from kiro.error_mapping import GATEWAY_TIMEOUT_CODE
from kiro.session_store import (
    ConversationEntry,
    SessionStore,
    assistant_matches,
    assistant_prefix,
    conversation_key,
    last_assistant_run,
    mcp_signature,
    message_fingerprint,
    split_conversation,
    system_hash,
)
from kiro.shim_service import ShimService, UnknownPreviousResponseError


def _m(role: str, content: Any) -> PromptMessage:
    return PromptMessage(role=role, content=content)


def _key(history: list, cwd: str = "/w", system: str = "sys", mcp: Any = None) -> str:
    return conversation_key(cwd, system_hash(system), mcp_signature(mcp), history)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

class TestFingerprints:
    def test_key_is_stable(self):
        history = [_m("user", "hi"), _m("assistant", "hello")]
        assert _key(history) == _key([_m("user", "hi"), _m("assistant", "hello")])

    def test_dict_and_model_messages_agree(self):
        assert message_fingerprint(_m("user", "hi")) == message_fingerprint(
            {"role": "user", "content": "hi"}
        )

    def test_assistant_text_does_not_change_the_key(self):
        a = [_m("user", "hi"), _m("assistant", "hello")]
        b = [_m("user", "hi"), _m("assistant", "completely different, reformatted")]
        assert _key(a) == _key(b)

    def test_split_assistant_run_counts_once(self):
        """A reply echoed as several items (reasoning + message) still matches."""
        a = [_m("user", "hi"), _m("assistant", "x")]
        b = [_m("user", "hi"), _m("assistant", "[reasoning]\n..."), _m("assistant", "x")]
        assert _key(a) == _key(b)

    def test_editing_an_earlier_user_message_changes_the_key(self):
        a = [_m("user", "hi"), _m("assistant", "x"), _m("user", "more"), _m("assistant", "y")]
        b = [_m("user", "HI"), _m("assistant", "x"), _m("user", "more"), _m("assistant", "y")]
        assert _key(a) != _key(b)

    def test_turn_structure_changes_the_key(self):
        a = [_m("user", "a"), _m("assistant", "x"), _m("user", "b"), _m("assistant", "y")]
        b = [_m("user", "a"), _m("user", "b"), _m("assistant", "y")]
        assert _key(a) != _key(b)

    def test_system_cwd_and_mcp_change_the_key(self):
        history = [_m("user", "hi"), _m("assistant", "x")]
        base = _key(history)
        assert _key(history, system="other") != base
        assert _key(history, cwd="/elsewhere") != base
        assert _key(history, mcp=[]) != base
        assert _key(history, mcp=[{"name": "m"}]) != _key(history, mcp=[])

    def test_mcp_signature(self):
        assert mcp_signature(None) == "default"
        assert mcp_signature([]) != "default"
        assert mcp_signature([{"a": 1, "b": 2}]) == mcp_signature([{"b": 2, "a": 1}])

    def test_image_content_is_fingerprinted_by_data(self):
        def img(data: str) -> PromptMessage:
            return _m("user", [{"type": "text", "text": "look"},
                               {"type": "image", "mimeType": "image/png", "data": data}])

        assert message_fingerprint(img("AAAA")) == message_fingerprint(img("AAAA"))
        assert message_fingerprint(img("AAAA")) != message_fingerprint(img("BBBB"))
        assert message_fingerprint(img("AAAA")) != message_fingerprint(_m("user", "look"))

    def test_role_is_part_of_the_fingerprint(self):
        assert message_fingerprint(_m("user", "x")) != message_fingerprint(_m("system", "x"))


class TestSplitConversation:
    def test_no_assistant(self):
        msgs = [_m("system", "S"), _m("developer", "D"), _m("user", "hi")]
        system, history, new_turn = split_conversation(msgs)
        assert system == "S\n\nD"
        assert history == []
        assert [m.content for m in new_turn] == ["hi"]

    def test_splits_at_last_assistant(self):
        msgs = [_m("system", "S"), _m("user", "a"), _m("assistant", "x"),
                _m("user", "b"), _m("assistant", "y"), _m("user", "c")]
        system, history, new_turn = split_conversation(msgs)
        assert system == "S"
        assert [m.content for m in history] == ["a", "x", "b", "y"]
        assert [m.content for m in new_turn] == ["c"]

    def test_trailing_tool_results_are_the_new_turn(self):
        msgs = [_m("user", "a"), _m("assistant", "[tool_use id=1 name=read]\n{}"),
                _m("user", "[tool_result id=1]\nok"), _m("user", "go on")]
        _, history, new_turn = split_conversation(msgs)
        assert len(history) == 2
        assert [m.content for m in new_turn] == ["[tool_result id=1]\nok", "go on"]

    def test_mid_conversation_system_reminder_goes_into_new_turn(self):
        msgs = [_m("system", "S"), _m("user", "a"), _m("assistant", "x"),
                _m("system", "reminder"), _m("user", "b")]
        system, history, new_turn = split_conversation(msgs)
        assert system == "S"
        assert [(m.role, m.content) for m in new_turn] == [
            ("system", "reminder"), ("user", "b"),
        ]

    def test_ends_with_assistant(self):
        msgs = [_m("user", "a"), _m("assistant", "prefill")]
        _, history, new_turn = split_conversation(msgs)
        assert len(history) == 2 and new_turn == []

    def test_last_assistant_run(self):
        msgs = [_m("user", "a"), _m("assistant", "r"), _m("assistant", "t")]
        assert [m.content for m in last_assistant_run(msgs)] == ["r", "t"]
        assert last_assistant_run([_m("user", "a")]) == []


class TestAssistantMatches:
    def test_empty_prefix_matches_only_empty_echo(self):
        assert assistant_matches("", "")
        assert assistant_matches("   ", None)
        assert assistant_matches("", [{"type": "text", "text": "  "}])
        assert not assistant_matches("", "whatever")

    def test_run_matching(self):
        from kiro.session_store import assistant_run_matches

        run = [_m("assistant", "[reasoning]\nthought"), _m("assistant", "Hello there")]
        assert assistant_run_matches("Hello there", run)
        assert not assistant_run_matches("Goodbye", run)
        # An empty reply only matches an echo whose whole run is empty.
        assert not assistant_run_matches("", run)
        assert assistant_run_matches("", [_m("assistant", ""), _m("assistant", " ")])
        assert not assistant_run_matches("x", [])

    def test_whitespace_is_normalised(self):
        prefix = assistant_prefix("Hello\n\n  world,   how are you")
        assert assistant_matches(prefix, "Hello world, how are you today?")

    def test_prefix_inside_window(self):
        assert assistant_matches("answer", "[reasoning] some thought\n\nanswer is 4")

    def test_prefix_outside_window_does_not_match(self):
        assert not assistant_matches("answer", "x" * 5000 + " answer")

    def test_mismatch(self):
        assert not assistant_matches("ZEBRA-42", "Hello there")

    def test_block_content(self):
        content = [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]
        assert assistant_matches("Hello world", content)

    def test_prefix_is_truncated(self):
        assert len(assistant_prefix("a" * 1000)) == 200


# ---------------------------------------------------------------------------
# SessionStore
# ---------------------------------------------------------------------------

class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _entry(session_id: str = "s1") -> ConversationEntry:
    return ConversationEntry(
        session_id=session_id, generation=1, cwd="/w", model=None,
        system_hash="h", mcp_signature="default",
    )


class TestSessionStore:
    def test_take_removes_the_entry(self):
        store = SessionStore()
        store.put("k", _entry())
        assert len(store) == 1
        assert store.take("k").session_id == "s1"
        assert store.take("k") is None
        assert len(store) == 0

    def test_lru_eviction(self):
        store = SessionStore(max_entries=2)
        store.put("a", _entry("s1"))
        store.put("b", _entry("s2"))
        store.put("c", _entry("s3"))
        assert len(store) == 2
        assert store.take("a") is None
        assert store.take("b").session_id == "s2"
        assert store.take("c").session_id == "s3"

    def test_ttl_expiry(self):
        clock = _Clock()
        store = SessionStore(ttl_seconds=10, clock=clock)
        store.put("a", _entry("s1"))
        store.put("b", _entry("s2"))
        clock.now += 5
        assert store.take("a").session_id == "s1"
        clock.now += 6
        assert store.take("b") is None
        assert len(store) == 0

    def test_ttl_disabled(self):
        clock = _Clock()
        store = SessionStore(ttl_seconds=0, clock=clock)
        store.put("a", _entry())
        clock.now += 10**9
        assert store.take("a") is not None

    def test_max_zero_keeps_nothing(self):
        store = SessionStore(max_entries=0)
        store.put("a", _entry())
        assert store.take("a") is None

    def test_response_namespace_is_separate(self):
        store = SessionStore()
        store.put_response("resp_1", _entry("s1"))
        assert store.take("resp_1") is None
        assert store.has_response("resp_1")
        assert store.response_count() == 1
        assert store.take_response("resp_1").session_id == "s1"
        assert not store.has_response("resp_1")

    def test_taking_one_alias_drops_the_other(self):
        """A session moves on when continued: older positions are invalid."""
        store = SessionStore()
        entry = _entry("s1")
        store.put("k", entry)
        store.put_response("resp_1", entry)
        assert store.take("k") is not None
        assert store.take_response("resp_1") is None

        store.put("k", entry)
        store.put_response("resp_1", entry)
        assert store.take_response("resp_1") is not None
        assert store.take("k") is None

    def test_rename_response(self):
        store = SessionStore()
        store.put_response("resp_1", _entry())
        assert store.rename_response("resp_1", "resp_2")
        assert not store.has_response("resp_1")
        assert store.has_response("resp_2")
        assert not store.rename_response("nope", "x")

    def test_clear(self):
        store = SessionStore()
        store.put("k", _entry())
        store.put_response("r", _entry("s2"))
        store.clear()
        assert len(store) == 0 and store.response_count() == 0


# ---------------------------------------------------------------------------
# ShimService reuse
# ---------------------------------------------------------------------------

def _done() -> dict:
    return {"type": "done", "finish_reason": "stop", "usage": {}}


class ReuseACP:
    """ACP client double with generations, session/load and recorded prompts.

    ``script`` holds per-turn event lists (consumed in order); without one each
    turn replies ``reply`` + done.
    """

    def __init__(self, reply: str = "Hello there") -> None:
        self.generation = 1
        self.reply = reply
        self.script: list[list[dict]] = []
        self.new_sessions: list[dict] = []
        self.loads: list[dict] = []
        self.set_models: list[tuple[str, str]] = []
        self.prompts: list[tuple[str, list[tuple[str, Any]]]] = []
        self.listeners: list = []
        self.load_error: Exception | None = None
        self.available_models: list[dict] = []
        self.gate: asyncio.Event | None = None
        self.ready = True
        # Raised by the next prompt/prompt_stream call (then cleared).
        self.prompt_raises: Exception | None = None
        # When True, sessions opened with a system prompt report it as an
        # installed agent prompt (kiro-cli <= 3.11); False = inline fallback.
        self.agent_prompts = True
        self.agent_sessions: set[str] = set()
        self._count = 0

    def has_agent_prompt(self, session_id: str) -> bool:
        return session_id in self.agent_sessions

    def add_restart_listener(self, callback) -> None:
        self.listeners.append(callback)

    async def new_session(self, capabilities=None, cwd=None, model=None,
                          mcp_servers=None, **kwargs) -> str:
        self._count += 1
        session_id = f"s{self._count}"
        self.new_sessions.append({"id": session_id, "model": model,
                                  "mcp_servers": mcp_servers, **kwargs})
        if self.agent_prompts and kwargs.get("system_prompt"):
            self.agent_sessions.add(session_id)
        return session_id

    async def load_session(self, session_id, cwd, mcp_servers=None, *,
                           model=None, system_prompt=None) -> None:
        self.loads.append({"session_id": session_id, "cwd": cwd,
                           "mcp_servers": mcp_servers, "model": model,
                           "system_prompt": system_prompt})
        if self.load_error is not None:
            raise self.load_error

    async def set_model(self, session_id: str, model_id: str) -> None:
        self.set_models.append((session_id, model_id))

    def _events(self) -> list[dict]:
        if self.script:
            return self.script.pop(0)
        return [{"type": "text", "content": self.reply}, _done()]

    def _maybe_raise(self) -> None:
        if self.prompt_raises is not None:
            exc, self.prompt_raises = self.prompt_raises, None
            raise exc

    async def prompt_stream(self, params):
        self.prompts.append(
            (params.session_id, [(m.role, m.content) for m in params.messages])
        )
        self._maybe_raise()
        if self.gate is not None:
            await self.gate.wait()
        for event in self._events():
            yield event

    async def prompt(self, params) -> dict:
        self.prompts.append(
            (params.session_id, [(m.role, m.content) for m in params.messages])
        )
        # Mirrors ACPClient.prompt(): a raised ACPError carries the number of
        # events seen before the failure.
        try:
            self._maybe_raise()
        except ACPError as exc:
            exc.events_seen = 0  # type: ignore[attr-defined]
            raise
        text: list[str] = []
        result: dict[str, Any] = {"finish_reason": "stop", "tool_calls": [], "usage": {}}
        for seen, event in enumerate(self._events()):
            if event["type"] == "text":
                text.append(event["content"])
            elif event["type"] == "error":
                error = ACPError(event.get("code", -32000), event["message"])
                error.events_seen = seen  # type: ignore[attr-defined]
                raise error
            elif event["type"] == "done" and event.get("truncated_by_gateway"):
                result["truncated_by_gateway"] = True
        result["content"] = "".join(text)
        return result


SYSTEM = _m("system", "You are a helpful assistant.")
TURN1 = [SYSTEM, _m("user", "remember ZEBRA-42")]


def _turn2(reply: str = "Hello there", new: str = "what word?") -> list[PromptMessage]:
    return TURN1 + [_m("assistant", reply), _m("user", new)]


async def _run(shim: ShimService, messages: list, stream: bool, **kwargs) -> Any:
    if stream:
        return [e async for e in shim.stream_tokens(messages=messages, **kwargs)]
    return await shim.complete(messages=messages, **kwargs)


def _shim(acp: ReuseACP, **store_kwargs: Any) -> ShimService:
    return ShimService(acp, session_store=SessionStore(**store_kwargs))


@pytest.mark.parametrize("stream", [True, False])
class TestShimReuse:
    @pytest.mark.asyncio
    async def test_second_turn_reuses_session_and_sends_only_delta(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, model="m1")
        assert len(shim.session_store) == 1
        await _run(shim, _turn2(), stream, model="m1")

        assert [s["id"] for s in acp.new_sessions] == ["s1"]
        assert acp.prompts[0] == ("s1", [("system", SYSTEM.content),
                                         ("user", "remember ZEBRA-42")])
        assert acp.prompts[1] == ("s1", [("user", "what word?")])
        assert acp.set_models == []
        # The conversation stays reusable from turn to turn.
        await _run(shim, _turn2() + [_m("assistant", "Hello there"),
                                     _m("user", "third")], stream, model="m1")
        assert acp.prompts[2] == ("s1", [("user", "third")])
        assert len(acp.new_sessions) == 1

    @pytest.mark.asyncio
    async def test_assistant_echo_mismatch_is_a_miss(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        await _run(shim, _turn2(reply="I never said this"), stream)
        assert [s["id"] for s in acp.new_sessions] == ["s1", "s2"]
        assert acp.prompts[1][0] == "s2"
        assert len(acp.prompts[1][1]) == 4  # full conversation replayed

    @pytest.mark.asyncio
    async def test_reformatted_assistant_echo_still_hits(self, stream):
        acp = ReuseACP(reply="Hello   there,\n\nfriend")
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        msgs = TURN1 + [_m("assistant", "[reasoning]\nthought"),
                        _m("assistant", "Hello there, friend"), _m("user", "next")]
        await _run(shim, msgs, stream)
        assert acp.prompts[1] == ("s1", [("user", "next")])

    @pytest.mark.asyncio
    async def test_edited_history_is_a_miss(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        edited = [SYSTEM, _m("user", "remember ZEBRA-43"),
                  _m("assistant", "Hello there"), _m("user", "what word?")]
        await _run(shim, edited, stream)
        assert len(acp.new_sessions) == 2

    @pytest.mark.asyncio
    async def test_retry_of_same_request_gets_fresh_session(self, stream):
        """A regenerate must not continue the already-advanced session."""
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        await _run(shim, _turn2(), stream)
        await _run(shim, _turn2(), stream)
        assert [p[0] for p in acp.prompts] == ["s1", "s1", "s2"]

    @pytest.mark.asyncio
    async def test_model_change_on_hit_sets_model(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, model="m1")
        await _run(shim, _turn2(), stream, model="m2")
        assert acp.set_models == [("s1", "m2")]
        assert acp.prompts[1][0] == "s1"

    @pytest.mark.asyncio
    async def test_error_turn_is_not_stored(self, stream):
        acp = ReuseACP()
        acp.script = [[{"type": "text", "content": "Hello there"},
                       {"type": "error", "message": "boom", "code": -32603}]]
        shim = _shim(acp)
        if stream:
            await _run(shim, TURN1, stream)
        else:
            with pytest.raises(ACPError):
                await _run(shim, TURN1, stream)
        assert len(shim.session_store) == 0
        await _run(shim, _turn2(), stream)
        assert len(acp.new_sessions) == 2

    @pytest.mark.asyncio
    async def test_stop_sequences_disable_reuse(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, stop=["END"])
        assert len(shim.session_store) == 0
        await _run(shim, TURN1, stream)
        await _run(shim, _turn2(), stream, stop=["END"])
        assert len(acp.new_sessions) == 3
        assert len(acp.prompts[2][1]) == 4

    @pytest.mark.asyncio
    async def test_enforce_max_tokens_disables_reuse(self, stream, monkeypatch):
        monkeypatch.setattr("kiro.shim_service.settings.ENFORCE_MAX_TOKENS", True)
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        await _run(shim, _turn2(), stream)
        assert len(acp.new_sessions) == 2

    @pytest.mark.asyncio
    async def test_generation_bump_loads_then_sends_delta(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        roots = [FilesystemRoot(path="/nonexistent-for-test")]
        await _run(shim, TURN1, stream, model="m1", mcp_servers=[])
        acp.generation = 2
        for callback in acp.listeners:
            callback(2)
        await _run(shim, _turn2(), stream, model="m1", mcp_servers=[],
                   filesystem_roots=roots)
        assert len(acp.loads) == 1
        load = acp.loads[0]
        assert load["session_id"] == "s1"
        assert load["mcp_servers"] == []
        assert load["model"] == "m1"
        assert load["system_prompt"] == SYSTEM.content
        assert acp.prompts[1] == ("s1", [("user", "what word?")])
        assert len(acp.new_sessions) == 1
        # Stored under the new generation: the next turn is a plain hit.
        await _run(shim, _turn2() + [_m("assistant", "Hello there"),
                                     _m("user", "again")], stream, mcp_servers=[])
        assert len(acp.loads) == 1
        assert acp.prompts[2] == ("s1", [("user", "again")])

    @pytest.mark.asyncio
    async def test_load_skips_agent_reinstall_for_inline_system_prompt(self, stream):
        """kiro-cli 3.12.1 rejects agent modes, so the prompt went inline: the
        loaded history already holds it and nothing must be re-installed."""
        acp = ReuseACP()
        acp.agent_prompts = False
        shim = _shim(acp)
        await _run(shim, TURN1, stream, mcp_servers=[])
        acp.generation = 2
        await _run(shim, _turn2(), stream, mcp_servers=[])
        assert len(acp.loads) == 1
        assert acp.loads[0]["system_prompt"] is None
        assert acp.prompts[1] == ("s1", [("user", "what word?")])
        assert len(acp.new_sessions) == 1

    @pytest.mark.asyncio
    async def test_load_failure_falls_back_to_full_replay(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        acp.generation = 2
        acp.load_error = ACPError(-32603, "Session not found")
        await _run(shim, _turn2(), stream)
        assert len(acp.loads) == 1
        assert [s["id"] for s in acp.new_sessions] == ["s1", "s2"]
        assert acp.prompts[1][0] == "s2"
        assert len(acp.prompts[1][1]) == 4

    @pytest.mark.asyncio
    async def test_reused_session_error_retries_fresh(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        acp.script = [[{"type": "error", "message": "unknown session", "code": -32603}]]
        result = await _run(shim, _turn2(), stream)
        assert [p[0] for p in acp.prompts] == ["s1", "s1", "s2"]
        assert len(acp.prompts[2][1]) == 4
        if stream:
            assert [e["type"] for e in result] == ["text", "done"]
        else:
            assert result["content"] == "Hello there"
        # The fallback session is reusable for the next turn.
        await _run(shim, _turn2() + [_m("assistant", "Hello there"),
                                     _m("user", "x")], stream)
        assert acp.prompts[3] == ("s2", [("user", "x")])

    @pytest.mark.asyncio
    async def test_reused_session_raise_retries_fresh(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        acp.prompt_raises = ACPError(-32000, "kiro-cli is not running")
        await _run(shim, _turn2(), stream)
        assert [p[0] for p in acp.prompts] == ["s1", "s1", "s2"]
        assert len(acp.prompts[2][1]) == 4

    @pytest.mark.asyncio
    async def test_fresh_session_raise_is_not_retried(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        acp.prompt_raises = ACPError(-32603, "boom")
        with pytest.raises(ACPError):
            await _run(shim, TURN1, stream)
        assert len(acp.prompts) == 1

    @pytest.mark.asyncio
    async def test_pending_recycle_resumes_with_load(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        acp.ready = False
        await _run(shim, _turn2(), stream)
        assert len(acp.loads) == 1
        assert acp.prompts[1] == ("s1", [("user", "what word?")])

    @pytest.mark.asyncio
    async def test_reused_session_timeout_is_not_retried(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        acp.script = [[{"type": "error", "message": "timed out",
                        "code": GATEWAY_TIMEOUT_CODE}]]
        if stream:
            events = await _run(shim, _turn2(), stream)
            assert events[-1]["type"] == "error"
        else:
            with pytest.raises(ACPError):
                await _run(shim, _turn2(), stream)
        assert len(acp.prompts) == 2
        assert len(acp.new_sessions) == 1

    @pytest.mark.asyncio
    async def test_reuse_disabled_matches_stateless_behaviour(self, stream):
        acp = ReuseACP()
        shim = ShimService(acp, session_store=None)
        assert not shim.session_reuse_enabled
        await _run(shim, TURN1, stream)
        await _run(shim, _turn2(), stream)
        await _run(shim, _turn2(), stream)
        assert len(acp.new_sessions) == 3
        assert [len(p[1]) for p in acp.prompts] == [2, 4, 4]
        assert acp.listeners == []

    @pytest.mark.asyncio
    async def test_mid_conversation_system_reminder_is_sent_in_delta(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        msgs = TURN1 + [_m("assistant", "Hello there"), _m("system", "reminder"),
                        _m("user", "next")]
        await _run(shim, msgs, stream)
        assert acp.prompts[1] == ("s1", [("system", "reminder"), ("user", "next")])

    @pytest.mark.asyncio
    async def test_prefill_request_is_not_stored(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1 + [_m("assistant", "Sure,")], stream)
        assert len(shim.session_store) == 0

    @pytest.mark.asyncio
    async def test_responses_chain(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, response_id="resp_1")
        await _run(shim, [SYSTEM, _m("user", "what word?")], stream,
                   previous_response_id="resp_1", response_id="resp_2")
        assert acp.prompts[1] == ("s1", [("user", "what word?")])
        assert len(acp.new_sessions) == 1
        # resp_1 was continued: it cannot be chained again (the session moved
        # on), but resp_2 can.
        with pytest.raises(UnknownPreviousResponseError):
            await _run(shim, [SYSTEM, _m("user", "fork")], stream,
                       previous_response_id="resp_1")
        await _run(shim, [SYSTEM, _m("user", "third")], stream,
                   previous_response_id="resp_2", response_id="resp_3")
        assert acp.prompts[2] == ("s1", [("user", "third")])

    @pytest.mark.asyncio
    async def test_responses_chain_rejects_changed_instructions_or_mcp(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, response_id="resp_1")
        with pytest.raises(UnknownPreviousResponseError, match="instructions"):
            await _run(shim, [_m("system", "Different."), _m("user", "x")], stream,
                       previous_response_id="resp_1")
        with pytest.raises(UnknownPreviousResponseError, match="MCP"):
            await _run(shim, [SYSTEM, _m("user", "x")], stream,
                       previous_response_id="resp_1",
                       mcp_servers=[{"name": "m", "command": "x"}])
        # Rejections sent nothing and keep the chain usable.
        assert len(acp.prompts) == 1
        await _run(shim, [SYSTEM, _m("user", "x")], stream,
                   previous_response_id="resp_1")
        assert acp.prompts[1] == ("s1", [("user", "x")])

    @pytest.mark.asyncio
    async def test_responses_chain_rejects_stop_and_enforce(self, stream, monkeypatch):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, response_id="resp_1")
        with pytest.raises(UnknownPreviousResponseError, match="stop sequences"):
            await _run(shim, [SYSTEM, _m("user", "x")], stream,
                       previous_response_id="resp_1", stop=["END"])
        monkeypatch.setattr("kiro.shim_service.settings.ENFORCE_MAX_TOKENS", True)
        with pytest.raises(UnknownPreviousResponseError, match="ENFORCE_MAX_TOKENS"):
            await _run(shim, [SYSTEM, _m("user", "x")], stream,
                       previous_response_id="resp_1")
        assert len(acp.prompts) == 1

    @pytest.mark.asyncio
    async def test_responses_chain_unknown_id(self, stream):
        shim = _shim(ReuseACP())
        with pytest.raises(UnknownPreviousResponseError):
            await _run(shim, [_m("user", "hi")], stream, previous_response_id="nope")

    @pytest.mark.asyncio
    async def test_responses_chain_load_failure_is_unknown(self, stream):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, stream, response_id="resp_1")
        acp.generation = 2
        acp.load_error = ACPError(-32603, "gone")
        with pytest.raises(UnknownPreviousResponseError):
            await _run(shim, [_m("user", "x")], stream, previous_response_id="resp_1")
        assert len(acp.new_sessions) == 1


class TestShimReuseStreamingOnly:
    @pytest.mark.asyncio
    async def test_concurrent_same_key_requests_only_one_hit(self):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, True)
        acp.gate = asyncio.Event()

        async def go() -> list[dict]:
            return await _run(shim, _turn2(), True)

        first = asyncio.create_task(go())
        second = asyncio.create_task(go())
        await asyncio.sleep(0.01)
        acp.gate.set()
        await asyncio.gather(first, second)
        sessions = sorted(p[0] for p in acp.prompts[1:])
        assert sessions == ["s1", "s2"]
        by_session = dict(acp.prompts[1:])
        assert by_session["s1"] == [("user", "what word?")]
        assert len(by_session["s2"]) == 4

    @pytest.mark.asyncio
    async def test_aborted_stream_is_not_stored(self):
        acp = ReuseACP()
        acp.script = [[{"type": "text", "content": "Hello"},
                       {"type": "text", "content": " there"}, _done()]]
        shim = _shim(acp)
        gen = shim.stream_tokens(messages=TURN1)
        await gen.__anext__()
        await gen.aclose()
        assert len(shim.session_store) == 0

    @pytest.mark.asyncio
    async def test_stored_when_consumer_stops_right_after_done(self):
        acp = ReuseACP()
        shim = _shim(acp)
        gen = shim.stream_tokens(messages=TURN1)
        async for event in gen:
            if event["type"] == "done":
                break
        await gen.aclose()
        assert len(shim.session_store) == 1

    @pytest.mark.asyncio
    async def test_timing_line_reports_reuse(self):
        from loguru import logger

        lines: list[str] = []
        sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO")
        try:
            acp = ReuseACP()
            shim = _shim(acp)
            await _run(shim, TURN1, True)
            await _run(shim, _turn2(), True)
            off = ShimService(acp, session_store=None)
            await _run(off, TURN1, True)
        finally:
            logger.remove(sink)
        timing = [ln for ln in lines if ln.startswith("request timing:")]
        assert "reuse=miss" in timing[0]
        assert "reuse=hit" in timing[1]
        assert "sent_chars=10" in timing[1]  # only "what word?"
        assert "reuse=off" in timing[2]

    def test_default_store_follows_settings(self, monkeypatch):
        monkeypatch.setattr("kiro.shim_service.settings.ACP_SESSION_REUSE", False)
        assert ShimService(ReuseACP()).session_store is None
        monkeypatch.setattr("kiro.shim_service.settings.ACP_SESSION_REUSE", True)
        acp = ReuseACP()
        shim = ShimService(acp)
        assert isinstance(shim.session_store, SessionStore)
        assert acp.listeners == [shim._on_acp_restart]


# ---------------------------------------------------------------------------
# Responses API previous_response_id via the real routes
# ---------------------------------------------------------------------------

@pytest.fixture
def reuse_on(test_client, monkeypatch):
    """Enable session reuse on the session-scoped app for one test."""
    from kiro.acp_client import ACPClient

    # A fresh real ShimService (other tests may leave a double installed on
    # the session-scoped app) backed by the app's patched ACPClient.
    shim = ShimService(test_client.app.state.acp_client, session_store=SessionStore())
    monkeypatch.setattr(test_client.app.state, "shim_service", shim)
    monkeypatch.setattr("kiro.routes_openai_shim.settings.ACP_SESSION_REUSE", True)
    sent: list[tuple[str, list[tuple[str, Any]]]] = []

    async def recording_prompt(self, params) -> dict:
        sent.append((params.session_id, [(m.role, m.content) for m in params.messages]))
        return {"content": "Hello, world!", "tool_calls": [],
                "finish_reason": "stop", "usage": {}}

    async def recording_stream(self, params):
        sent.append((params.session_id, [(m.role, m.content) for m in params.messages]))
        yield {"type": "text", "content": "Hello, world!"}
        yield _done()

    monkeypatch.setattr(ACPClient, "prompt", recording_prompt)
    monkeypatch.setattr(ACPClient, "prompt_stream", recording_stream)
    return sent


class TestResponsesChaining:
    @pytest.mark.parametrize("stream", [False, True])
    def test_chain_end_to_end(self, test_client, openai_headers, reuse_on, stream):
        first = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "remember ZEBRA-42",
                  "instructions": "Be brief."},
        )
        assert first.status_code == 200
        first_id = first.json()["id"]

        second = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "what word?",
                  "instructions": "Be brief.", "previous_response_id": first_id,
                  "stream": stream},
        )
        assert second.status_code == 200
        assert reuse_on[-1][1] == [("user", "what word?")]
        assert reuse_on[-1][0] == reuse_on[0][0]
        if stream:
            assert "response.completed" in second.text
            import json as _json
            completed = [
                _json.loads(line[len("data: "):])
                for line in second.text.splitlines()
                if line.startswith("data: ") and "response.completed" in line
            ]
            second_id = completed[0]["response"]["id"]
        else:
            second_id = second.json()["id"]
        assert second_id != first_id

        # The first id was continued: chaining from it again is rejected.
        again = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "fork",
                  "instructions": "Be brief.",
                  "previous_response_id": first_id, "stream": stream},
        )
        assert again.status_code == 400
        assert again.json()["error"]["param"] == "previous_response_id"

        third = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "third",
                  "instructions": "Be brief.",
                  "previous_response_id": second_id},
        )
        assert third.status_code == 200
        assert reuse_on[-1][1] == [("user", "third")]

    @pytest.mark.parametrize("stream", [False, True])
    def test_unknown_id_is_400(self, test_client, openai_headers, reuse_on, stream):
        resp = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "hi",
                  "previous_response_id": "resp_unknown", "stream": stream},
        )
        assert resp.status_code == 400
        err = resp.json()["error"]
        assert err["type"] == "invalid_request_error"
        assert err["param"] == "previous_response_id"
        assert "resp_unknown" in err["message"]
        assert "ACP_SESSION_REUSE" in err["message"]
        assert reuse_on == []

    def test_executed_tool_echo_keeps_the_chain(self, test_client, openai_headers, reuse_on):
        first = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "hi"},
        ).json()["id"]
        echo = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "previous_response_id": first,
                  "input": [{"type": "function_call_output",
                             "call_id": "kiro_tool1", "output": "ok"}]},
        )
        assert echo.status_code == 200
        assert len(reuse_on) == 1  # no ACP turn for the echo
        nxt = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "next",
                  "previous_response_id": echo.json()["id"]},
        )
        assert nxt.status_code == 200
        assert reuse_on[-1] == (reuse_on[0][0], [("user", "next")])

    def test_reuse_disabled_keeps_the_stateless_400(
        self, test_client, openai_headers, monkeypatch
    ):
        monkeypatch.setattr("kiro.routes_openai_shim.settings.ACP_SESSION_REUSE", False)
        resp = test_client.post(
            "/v1/responses", headers=openai_headers,
            json={"model": "claude-sonnet-4.6", "input": "hi",
                  "previous_response_id": "resp_abc"},
        )
        assert resp.status_code == 400
        assert "Stateful Responses chaining is not supported" in (
            resp.json()["error"]["message"]
        )


class TestShimRoutesWithReuse:
    """Chat Completions / Anthropic output is identical with reuse on or off."""

    @staticmethod
    def _normalise(text: str) -> list[str]:
        import re

        text = re.sub(r'"(id|created|created_at)": ?("[^"]*"|\d+)', r'"\1": X', text)
        return [line for line in text.splitlines() if line.strip()]

    def _conversation(self, path: str) -> tuple[dict, dict]:
        if path == "/v1/chat/completions":
            history = [{"role": "system", "content": "Be brief."},
                       {"role": "user", "content": "remember ZEBRA-42"}]
            follow = history + [{"role": "assistant", "content": "Hello, world!"},
                                {"role": "user", "content": "what word?"}]
            return ({"model": "claude-sonnet-4.6", "messages": history},
                    {"model": "claude-sonnet-4.6", "messages": follow})
        history = [{"role": "user", "content": "remember ZEBRA-42"}]
        follow = history + [{"role": "assistant", "content": "Hello, world!"},
                            {"role": "user", "content": "what word?"}]
        return ({"model": "claude-sonnet-4.6", "system": "Be brief.",
                 "max_tokens": 64, "messages": history},
                {"model": "claude-sonnet-4.6", "system": "Be brief.",
                 "max_tokens": 64, "messages": follow})

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
    @pytest.mark.parametrize("stream", [False, True])
    def test_same_output_and_delta_only(self, test_client, openai_headers,
                                        anthropic_headers, reuse_on, monkeypatch,
                                        path, stream):
        headers = openai_headers if path.startswith("/v1/chat") else anthropic_headers
        first, second = self._conversation(path)
        first = {**first, "stream": stream}
        second = {**second, "stream": stream}

        on_1 = test_client.post(path, headers=headers, json=first)
        on_2 = test_client.post(path, headers=headers, json=second)
        assert reuse_on[-1][1] == [("user", "what word?")]

        off_shim = ShimService(test_client.app.state.acp_client, session_store=None)
        monkeypatch.setattr(test_client.app.state, "shim_service", off_shim)
        off_2 = test_client.post(path, headers=headers, json=second)
        assert len(reuse_on[-1][1]) == 4  # full replay with reuse off

        assert on_1.status_code == on_2.status_code == off_2.status_code == 200
        assert self._normalise(on_2.text) == self._normalise(off_2.text)


# ---------------------------------------------------------------------------
# Follow-up review fixes
# ---------------------------------------------------------------------------

class TestKeyCollisions:
    """B1: two conversations sharing a key never resume each other's session."""

    def test_colliding_put_poisons_the_key(self):
        store = SessionStore()
        a, b = _entry("sA"), _entry("sB")
        store.put("K", a)
        store.put_response("resp_a", a)
        store.put("K", b)
        assert store.take("K") is None
        assert store.poisoned_count() == 1
        # The displaced session's other references are gone as well.
        assert store.take_response("resp_a") is None
        # A later put on the poisoned key is ignored.
        store.put("K", _entry("sC"))
        assert store.take("K") is None

    def test_same_session_put_replaces(self):
        store = SessionStore()
        store.put("K", _entry("sA"))
        store.put("K", _entry("sA"))
        assert store.take("K").session_id == "sA"
        assert store.poisoned_count() == 0

    def test_poison_expires_after_ttl(self):
        clock = _Clock()
        store = SessionStore(ttl_seconds=10, clock=clock)
        store.put("K", _entry("sA"))
        store.put("K", _entry("sB"))
        clock.now += 5
        store.put("K", _entry("sC"))  # still poisoned; refreshes the poison
        assert store.take("K") is None
        clock.now += 11
        assert store.poisoned_count() == 0
        store.put("K", _entry("sD"))
        assert store.take("K").session_id == "sD"

    def test_response_namespace_collision(self):
        store = SessionStore()
        store.put_response("r", _entry("sA"))
        store.put_response("r", _entry("sB"))
        assert not store.has_response("r")
        assert store.take_response("r") is None

    def test_clear_forgets_poison(self):
        store = SessionStore()
        store.put("K", _entry("sA"))
        store.put("K", _entry("sB"))
        store.clear()
        assert store.poisoned_count() == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", ["", "Same opening text " * 20])
    @pytest.mark.parametrize("stream", [True, False])
    async def test_conversations_with_same_start_never_cross(self, reply, stream):
        """Empty replies and replies sharing their first 200 chars."""
        acp = ReuseACP(reply=reply)
        shim = _shim(acp)
        await _run(shim, TURN1, stream)  # conversation A -> s1
        await _run(shim, TURN1, stream)  # conversation B -> s2 (same next key)
        a_turn2 = TURN1 + [_m("assistant", reply), _m("user", "A's question")]
        await _run(shim, a_turn2, stream)
        session, sent = acp.prompts[-1]
        assert session == "s3"  # neither s1 nor s2
        assert len(sent) == 4  # full replay


class TestEmptyReplyGuard:
    @pytest.mark.asyncio
    async def test_empty_reply_does_not_match_text_echo(self):
        acp = ReuseACP(reply="")
        shim = _shim(acp)
        await _run(shim, TURN1, True)
        await _run(shim, _turn2(reply="text the gateway never produced"), True)
        assert acp.prompts[-1][0] == "s2"

    @pytest.mark.asyncio
    async def test_empty_reply_matches_empty_echo(self):
        acp = ReuseACP(reply="")
        shim = _shim(acp)
        await _run(shim, TURN1, True)
        await _run(shim, _turn2(reply=""), True)
        assert acp.prompts[-1] == ("s1", [("user", "what word?")])


class TestNonStreamingRetryRule:
    """B2: complete() retries a reused session only if it failed first."""

    @pytest.mark.asyncio
    async def test_mid_turn_failure_is_not_retried(self):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, False)
        acp.script = [[{"type": "text", "content": "partial"},
                       {"type": "error", "message": "kiro-cli subprocess exited",
                        "code": -32000}]]
        with pytest.raises(ACPError, match="exited"):
            await _run(shim, _turn2(), False)
        assert [p[0] for p in acp.prompts] == ["s1", "s1"]
        assert len(acp.new_sessions) == 1

    @pytest.mark.asyncio
    async def test_first_event_failure_is_retried(self):
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, False)
        acp.script = [[{"type": "error", "message": "kiro-cli subprocess exited",
                        "code": -32000}]]
        result = await _run(shim, _turn2(), False)
        assert result["content"] == "Hello there"
        assert [p[0] for p in acp.prompts] == ["s1", "s1", "s2"]

    @pytest.mark.asyncio
    async def test_error_without_events_seen_is_not_retried(self):
        """An ACPError lacking the marker (unknown origin) is never retried."""
        acp = ReuseACP()
        shim = _shim(acp)
        await _run(shim, TURN1, False)

        async def raising_prompt(params):
            acp.prompts.append((params.session_id, []))
            raise ACPError(-32603, "boom")

        acp.prompt = raising_prompt  # type: ignore[method-assign]
        with pytest.raises(ACPError):
            await _run(shim, _turn2(), False)
        assert len(acp.prompts) == 2


class TestTruncatedTurnsAreNotStored:
    """S5: a gateway-truncated reply (stop / max_tokens) never becomes reusable."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    async def test_truncated_done_not_stored(self, stream):
        acp = ReuseACP()
        acp.script = [[{"type": "text", "content": "Hello"},
                       {"type": "done", "finish_reason": "length", "usage": {},
                        "truncated_by_gateway": True}]]
        shim = _shim(acp)
        await _run(shim, TURN1, stream)
        assert len(shim.session_store) == 0
