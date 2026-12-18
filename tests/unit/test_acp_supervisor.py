"""Tests for ACPClient turn watchdogs, crash supervision and process recycling.

No real kiro-cli is spawned: ``asyncio.create_subprocess_exec`` is replaced by
a factory returning :class:`FakeProc`, an in-memory stand-in that answers the
ACP handshake (``initialize`` / ``session/new``) and lets each test decide when
a ``session/prompt`` turn finishes or the process crashes.
"""
from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Callable
from typing import Any

import pytest

from kiro.acp_client import ACPClient, ACPError
from kiro.acp_models import PromptMessage, PromptParams
from kiro.error_mapping import (
    GATEWAY_TIMEOUT_CODE,
    classify_error,
    classify_event,
    classify_exception,
)

# The session-scoped ``test_client`` fixture patches these on the class for the
# rest of the test session; capture the genuine implementations at import time
# and restore them per test (see ``_real_acp_methods``).
_REAL_METHODS = {
    name: ACPClient.__dict__[name]
    for name in (
        "start", "stop", "initialize", "status",
        "new_session", "load_session", "prompt", "prompt_stream",
        "fetch_account_usage",
    )
}


@pytest.fixture(autouse=True)
def _real_acp_methods(monkeypatch):
    """Run every test here against the real ACPClient lifecycle/prompt path."""
    for name, impl in _REAL_METHODS.items():
        monkeypatch.setattr(ACPClient, name, impl)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeStream:
    """A stdout/stderr stand-in whose lines are fed by the test."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()

    def feed(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    async def readline(self) -> bytes:
        return await self._queue.get()


class _FakeStdin:
    """Parses each written JSON-RPC line and hands it to the fake process."""

    def __init__(self, proc: FakeProc) -> None:
        self._proc = proc
        self._closing = False

    def write(self, data: bytes) -> None:
        if self._proc.returncode is not None:
            raise BrokenPipeError("fake kiro-cli exited")
        for line in data.decode().splitlines():
            if line.strip():
                self._proc.handle(json.loads(line))

    async def drain(self) -> None:
        return None

    def is_closing(self) -> bool:
        return self._closing

    def close(self) -> None:
        # kiro-cli exits when its stdin reaches EOF.
        self._closing = True
        self._proc.exit(0)


class FakeProc:
    """In-memory ``kiro-cli acp`` process.

    Answers ``initialize`` / ``session/new`` / other requests immediately,
    records ``session/prompt`` requests (finished via :meth:`finish`), and
    finishes a session's prompts with ``cancelled`` on ``session/cancel``.
    """

    _pids = itertools.count(5000)

    def __init__(self) -> None:
        self.pid = next(self._pids)
        self.returncode: int | None = None
        self.stdout = _FakeStream()
        self.stderr = _FakeStream()
        self.stdin = _FakeStdin(self)
        self._exited = asyncio.Event()
        self.sessions = 0
        self.prompts: dict[str, str] = {}
        self.methods: list[str] = []
        # session/load support: recorded params, the session/update
        # notifications replayed before the response, and an optional error.
        self.loads: list[dict] = []
        self.load_replay: list[dict] = []
        self.load_error: dict | None = None
        # Optional {method: error} answers for other requests.
        self.errors: dict[str, dict] = {}
        # Optional {method: result} answers for other requests.
        self.results: dict[str, dict] = {}
        # Params of every request, by method.
        self.params: dict[str, list[dict]] = {}

    def handle(self, msg: dict) -> None:
        method = msg.get("method")
        msg_id = msg.get("id")
        self.methods.append(str(method))
        self.params.setdefault(str(method), []).append(msg.get("params") or {})
        if method == "initialize":
            self._reply(msg_id, {
                "protocolVersion": 1,
                "agentInfo": {"name": "fake-kiro", "version": "0"},
            })
        elif method == "session/new":
            self.sessions += 1
            self._reply(msg_id, {"sessionId": f"p{self.pid}-s{self.sessions}"})
        elif method in self.errors:
            self._reply_error(msg_id, self.errors[method])
        elif method in self.results:
            self._reply(msg_id, self.results[method])
        elif method == "session/load":
            params = msg["params"]
            self.loads.append(params)
            # Per the ACP spec the agent may stream the session history back
            # as session/update notifications before answering.
            for update in self.load_replay:
                self.notify(params["sessionId"], update)
            if self.load_error is not None:
                self._reply_error(msg_id, self.load_error)
            else:
                self._reply(msg_id, {})
        elif method == "session/prompt":
            self.prompts[str(msg_id)] = msg["params"]["sessionId"]
        elif method == "session/cancel":
            session_id = msg["params"]["sessionId"]
            for req_id, sid in list(self.prompts.items()):
                if sid == session_id:
                    self.finish(req_id, "cancelled")
        elif msg_id is not None:
            self._reply(msg_id, {})

    def _reply(self, msg_id: Any, result: dict) -> None:
        payload = {"jsonrpc": "2.0", "id": msg_id, "result": result}
        self.stdout.feed((json.dumps(payload) + "\n").encode())

    def _reply_error(self, msg_id: Any, error: dict) -> None:
        payload = {"jsonrpc": "2.0", "id": msg_id, "error": error}
        self.stdout.feed((json.dumps(payload) + "\n").encode())

    def notify(self, session_id: str, update: dict) -> None:
        """Emit a ``session/update`` notification for a session."""
        payload = {
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        }
        self.stdout.feed((json.dumps(payload) + "\n").encode())

    def finish(self, req_id: str, stop_reason: str = "end_turn") -> None:
        self.prompts.pop(req_id, None)
        self._reply(req_id, {"stopReason": stop_reason})

    def finish_all(self) -> None:
        for req_id in list(self.prompts):
            self.finish(req_id)

    def exit(self, code: int) -> None:
        if self.returncode is None:
            self.returncode = code
            self.stdout.feed(b"")
            self.stderr.feed(b"")
            self._exited.set()

    def crash(self) -> None:
        self.exit(1)

    def kill(self) -> None:
        self.exit(-9)

    async def wait(self) -> int:
        await self._exited.wait()
        assert self.returncode is not None
        return self.returncode


@pytest.fixture
def procs(monkeypatch) -> list[FakeProc]:
    """Route subprocess creation to FakeProc; returns the spawned processes."""
    spawned: list[FakeProc] = []

    async def fake_exec(*argv: str, **kwargs: Any) -> FakeProc:
        proc = FakeProc()
        spawned.append(proc)
        return proc

    monkeypatch.setattr("kiro.acp_client.asyncio.create_subprocess_exec", fake_exec)
    return spawned


def _fast_client(**kwargs: Any) -> ACPClient:
    """An ACPClient with test-sized backoff/poll intervals."""
    kwargs.setdefault("tool_audit_drain_timeout", 0.05)
    client = ACPClient(**kwargs)
    client._RESTART_BACKOFF_INITIAL = 0.01
    client._RESTART_BACKOFF_MAX = 0.04
    client._backoff_next = 0.01
    client._RECYCLE_POLL_INTERVAL = 0.005
    client._PROC_EXIT_TIMEOUT = 0.2
    return client


async def _wait_until(predicate: Callable[[], bool], timeout: float = 1.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.005)


def _params(session_id: str) -> PromptParams:
    return PromptParams(
        session_id=session_id, messages=[PromptMessage(role="user", content="hi")]
    )


async def _consume(client: ACPClient, session_id: str) -> list[dict]:
    return [event async for event in client.prompt_stream(_params(session_id))]


def _capture_writes(client: ACPClient) -> list[dict]:
    written: list[dict] = []

    async def fake_write_line(line: str) -> None:
        written.append(json.loads(line))

    client._write_line = fake_write_line  # type: ignore[assignment]
    return written


# ---------------------------------------------------------------------------
# Turn watchdogs
# ---------------------------------------------------------------------------

class TestTurnTimeouts:
    """A silent kiro-cli turn ends with a -32001 error and is cancelled."""

    @pytest.mark.asyncio
    async def test_idle_timeout_yields_error_and_cancels(self):
        client = ACPClient(idle_timeout=0.05, turn_timeout=0,
                           tool_audit_drain_timeout=0.01)
        written = _capture_writes(client)

        events = await asyncio.wait_for(_consume(client, "idle-1"), timeout=1.0)

        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert events[0]["code"] == GATEWAY_TIMEOUT_CODE
        assert "ACP_IDLE_TIMEOUT" in events[0]["message"]
        assert "0.05s" in events[0]["message"]
        await _wait_until(lambda: not client._cancel_tasks)
        cancels = [m for m in written if m.get("method") == "session/cancel"]
        assert cancels == [
            {"jsonrpc": "2.0", "method": "session/cancel",
             "params": {"sessionId": "idle-1"}}
        ]
        # The turn stays counted until the post-cancel drain settles.
        await _wait_until(lambda: not client._drain_tasks)
        assert client._active_prompt_ids == set()
        assert "idle-1" not in client._event_queues

    @pytest.mark.asyncio
    async def test_idle_timer_resets_on_each_event(self):
        client = ACPClient(idle_timeout=0.08, turn_timeout=0,
                           tool_audit_drain_timeout=0.01)
        _capture_writes(client)

        async def feeder() -> None:
            await _wait_until(lambda: "idle-2" in client._event_queues)
            queue = client._event_queues["idle-2"]
            for _ in range(4):
                await asyncio.sleep(0.03)
                queue.put_nowait({"type": "text", "content": "x"})
            queue.put_nowait({"type": "done", "finish_reason": "stop", "usage": {}})

        task = asyncio.create_task(feeder())
        events = await asyncio.wait_for(_consume(client, "idle-2"), timeout=1.0)
        await task
        assert [e["type"] for e in events] == ["text"] * 4 + ["done"]

    @pytest.mark.asyncio
    async def test_turn_timeout_caps_an_active_turn(self):
        client = ACPClient(idle_timeout=0, turn_timeout=0.1,
                           tool_audit_drain_timeout=0.01)
        written = _capture_writes(client)

        async def feeder() -> None:
            await _wait_until(lambda: "turn-1" in client._event_queues)
            queue = client._event_queues["turn-1"]
            while True:
                queue.put_nowait({"type": "text", "content": "."})
                await asyncio.sleep(0.01)

        task = asyncio.create_task(feeder())
        try:
            events = await asyncio.wait_for(_consume(client, "turn-1"), timeout=1.0)
        finally:
            task.cancel()
        assert events[-1]["type"] == "error"
        assert events[-1]["code"] == GATEWAY_TIMEOUT_CODE
        assert "ACP_TURN_TIMEOUT" in events[-1]["message"]
        assert all(e["type"] == "text" for e in events[:-1])
        await _wait_until(lambda: not client._cancel_tasks)
        assert any(m.get("method") == "session/cancel" for m in written)

    @pytest.mark.asyncio
    async def test_turn_timeout_wins_when_shorter_than_idle(self):
        client = ACPClient(idle_timeout=5, turn_timeout=0.05,
                           tool_audit_drain_timeout=0.01)
        _capture_writes(client)
        events = await asyncio.wait_for(_consume(client, "turn-2"), timeout=1.0)
        assert events[0]["code"] == GATEWAY_TIMEOUT_CODE
        assert "ACP_TURN_TIMEOUT" in events[0]["message"]

    @pytest.mark.asyncio
    async def test_non_streaming_prompt_raises_gateway_timeout(self):
        client = ACPClient(idle_timeout=0.05, tool_audit_drain_timeout=0.01)
        written = _capture_writes(client)

        with pytest.raises(ACPError) as excinfo:
            await asyncio.wait_for(client.prompt(_params("idle-3")), timeout=1.0)

        assert excinfo.value.code == GATEWAY_TIMEOUT_CODE
        mapped = classify_exception(excinfo.value)
        assert mapped.status_code == 504
        # prompt() closes the stream itself, so the cancel is sent right away.
        await _wait_until(lambda: not client._cancel_tasks)
        assert any(m.get("method") == "session/cancel" for m in written)

    def test_gateway_timeout_code_maps_to_504(self):
        mapped = classify_error("anything at all", code=GATEWAY_TIMEOUT_CODE)
        assert mapped.status_code == 504
        assert mapped.openai_type == "server_error"
        assert mapped.anthropic_type == "api_error"
        event = {"type": "error", "message": "kiro-cli turn timed out: no "
                 "activity for 300s (ACP_IDLE_TIMEOUT)", "code": GATEWAY_TIMEOUT_CODE}
        assert classify_event(event).status_code == 504


# ---------------------------------------------------------------------------
# _write_line
# ---------------------------------------------------------------------------

class TestWriteLine:
    """Writes fail loudly when kiro-cli is not running."""

    @pytest.mark.asyncio
    async def test_raises_without_process(self):
        client = ACPClient()
        with pytest.raises(ACPError) as excinfo:
            await client._write_line("{}")
        assert excinfo.value.code == -32000
        assert "not running" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_raises_when_process_exited(self):
        client = ACPClient()
        proc = FakeProc()
        proc.returncode = 1
        client._proc = proc  # type: ignore[assignment]
        with pytest.raises(ACPError, match="not running"):
            await client._write_line("{}")

    @pytest.mark.asyncio
    async def test_raises_when_stdin_closing(self):
        client = ACPClient()
        proc = FakeProc()
        proc.stdin._closing = True
        client._proc = proc  # type: ignore[assignment]
        with pytest.raises(ACPError, match="not running"):
            await client._write_line("{}")

    @pytest.mark.asyncio
    async def test_broken_pipe_becomes_acp_error(self):
        client = ACPClient()
        proc = FakeProc()

        def boom(data: bytes) -> None:
            raise BrokenPipeError("pipe closed")

        proc.stdin.write = boom  # type: ignore[method-assign]
        client._proc = proc  # type: ignore[assignment]
        with pytest.raises(ACPError, match="not running"):
            await client._write_line("{}")

    @pytest.mark.asyncio
    async def test_call_fails_fast_without_process(self):
        client = ACPClient()
        with pytest.raises(ACPError, match="not running"):
            await asyncio.wait_for(client._call("session/new", {}), timeout=1.0)
        assert client._pending == {}


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------

class TestSupervisor:
    """An unexpected exit fails pending work and restarts kiro-cli."""

    @pytest.mark.asyncio
    async def test_status_after_start(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            status = client.status()
            assert status == {
                "alive": True,
                "pid": procs[0].pid,
                "initialized": True,
                "generation": 1,
                "restarts": 0,
                "sessions_since_start": 0,
                "mcp_sessions_since_start": 0,
                "active_prompts": 0,
                "recycle_pending": False,
            }
        finally:
            await client.stop()
        assert client.status()["alive"] is False

    @pytest.mark.asyncio
    async def test_crash_fails_pending_and_restarts(self, procs):
        client = _fast_client()
        generations: list[int] = []
        client.add_restart_listener(generations.append)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].crash()

            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["type"] == "error"
            assert "exited" in events[-1]["message"]
            await _wait_until(
                lambda: client.generation == 2 and client.status()["initialized"]
            )
            assert len(procs) == 2
            assert generations == [2]
            status = client.status()
            assert status["alive"] is True
            assert status["pid"] == procs[1].pid
            assert status["restarts"] == 1
            assert status["sessions_since_start"] == 0
            assert status["active_prompts"] == 0
            # The new process serves sessions again.
            assert (await client.new_session()).startswith(f"p{procs[1].pid}")
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_pending_future_fails_with_acp_error(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            # Swallow requests so the future stays pending until the crash.
            procs[0].handle = lambda msg: None  # type: ignore[method-assign]
            call = asyncio.create_task(client._call("session/new", {}, timeout=5))
            await _wait_until(lambda: bool(client._pending))
            procs[0].crash()
            with pytest.raises(ACPError, match="exited"):
                await asyncio.wait_for(call, timeout=1.0)
            await _wait_until(lambda: client.generation == 2)
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_new_session_waits_for_restart(self, procs):
        client = _fast_client()
        client._RESTART_BACKOFF_INITIAL = 0.05
        client._backoff_next = 0.05
        await client.start()
        await client.initialize()
        try:
            procs[0].crash()
            await _wait_until(lambda: not client._ready.is_set())
            assert client.status()["alive"] is False
            session_id = await asyncio.wait_for(client.new_session(), timeout=1.0)
            assert session_id.startswith(f"p{procs[1].pid}")
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_failed_restarts_back_off_and_retry(self, procs, monkeypatch):
        client = _fast_client()
        await client.start()
        await client.initialize()
        attempts = {"n": 0}
        real_spawn = ACPClient._spawn

        async def flaky_spawn(self: ACPClient) -> None:
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise OSError("spawn failed")
            await real_spawn(self)

        monkeypatch.setattr(ACPClient, "_spawn", flaky_spawn)
        try:
            procs[0].crash()
            await _wait_until(
                lambda: client.generation == 2 and client.status()["initialized"],
                timeout=2.0,
            )
            assert attempts["n"] == 3
            assert client.generation == 2
            assert client.restarts == 1
            # Three attempts doubled the delay up to the cap.
            assert client._backoff_next == client._RESTART_BACKOFF_MAX
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_failed_initialize_after_spawn_is_retried(self, procs, monkeypatch):
        """A process that spawned but failed initialize is replaced, not kept."""
        client = _fast_client()
        await client.start()
        await client.initialize()
        calls = {"n": 0}
        real_initialize = _REAL_METHODS["initialize"]

        async def flaky_initialize(self: ACPClient, capabilities: Any = None) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise ACPError(-32000, "ACP initialize timed out after 120s")
            return await real_initialize(self, capabilities)

        monkeypatch.setattr(ACPClient, "initialize", flaky_initialize)
        try:
            procs[0].crash()
            await _wait_until(
                lambda: client.status()["initialized"] and len(procs) == 3,
                timeout=2.0,
            )
            assert calls["n"] == 2
            assert client.generation == 3
            assert procs[1].returncode is not None  # the half-started one
            assert client.status()["pid"] == procs[2].pid
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_listener_errors_do_not_break_restart(self, procs):
        client = _fast_client()

        def bad_listener(generation: int) -> None:
            raise RuntimeError("listener bug")

        seen: list[int] = []
        client.add_restart_listener(bad_listener)
        client.add_restart_listener(seen.append)
        await client.start()
        await client.initialize()
        try:
            procs[0].crash()
            await _wait_until(lambda: seen == [2])
            assert client.status()["alive"] is True
            client.remove_restart_listener(seen.append)
            client.remove_restart_listener(seen.append)  # unknown: ignored
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_no_restart_after_stop(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        proc = client._proc
        await client.stop()
        assert procs[0].returncode is not None
        # A late EOF from the stopped process must not trigger a restart.
        client._on_process_exit(proc)
        await asyncio.sleep(0.05)
        assert client._supervisor_task is None
        assert len(procs) == 1
        assert client.generation == 1

    @pytest.mark.asyncio
    async def test_stop_cancels_a_scheduled_restart(self, procs):
        client = _fast_client()
        client._backoff_next = 0.2
        await client.start()
        await client.initialize()
        procs[0].crash()
        await _wait_until(lambda: client._supervisor_task is not None)
        await client.stop()
        await asyncio.sleep(0.25)
        assert len(procs) == 1
        assert client._supervisor_task.done()

    @pytest.mark.asyncio
    async def test_eof_from_replaced_process_is_ignored(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            stale = FakeProc()
            client._on_process_exit(stale)
            assert client._supervisor_task is None
            assert client.status()["alive"] is True
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_patched_lifecycle_never_supervises(self):
        """The conftest-style no-op start leaves no process and no reader, so
        nothing can trigger a restart."""
        client = ACPClient()
        assert client._proc is None
        assert client._reader_task is None
        assert client._supervisor_task is None
        assert client.status()["alive"] is False
        await client.stop()
        assert client._supervisor_task is None


# ---------------------------------------------------------------------------
# Recycling
# ---------------------------------------------------------------------------

_MCP = [{"name": "m", "command": "x"}]


class TestRecycle:
    """kiro-cli is gracefully restarted after N sessions with MCP servers."""

    @pytest.mark.asyncio
    async def test_recycle_after_threshold_once_idle(self, procs):
        client = _fast_client(recycle_after_sessions=2, recycle_drain_timeout=2.0,
                              mcp_servers=_MCP)
        generations: list[int] = []
        client.add_restart_listener(generations.append)
        await client.start()
        await client.initialize()
        try:
            s1 = await client.new_session()
            t1 = asyncio.create_task(_consume(client, s1))
            s2 = await client.new_session()  # reaches the threshold
            t2 = asyncio.create_task(_consume(client, s2))
            assert client.status()["recycle_pending"] is True
            await _wait_until(lambda: len(procs[0].prompts) == 2)
            assert client.status()["active_prompts"] == 2

            # A third session waits for the recycle instead of using proc 0.
            third = asyncio.create_task(client.new_session())
            await asyncio.sleep(0.05)
            assert not third.done()
            assert client.generation == 1
            assert len(procs) == 1

            procs[0].finish_all()
            for task in (t1, t2):
                events = await asyncio.wait_for(task, timeout=1.0)
                assert events[-1]["type"] == "done"

            s3 = await asyncio.wait_for(third, timeout=1.0)
            assert s3.startswith(f"p{procs[1].pid}")
            assert procs[0].returncode is not None
            assert generations == [2]
            status = client.status()
            assert status["generation"] == 2
            assert status["restarts"] == 1
            assert status["sessions_since_start"] == 1
            assert status["recycle_pending"] is False
            assert status["active_prompts"] == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_recycle_forces_after_drain_timeout(self, procs):
        client = _fast_client(recycle_after_sessions=1, recycle_drain_timeout=0.05,
                              mcp_servers=_MCP)
        await client.start()
        await client.initialize()
        try:
            s1 = await client.new_session()
            turn = asyncio.create_task(_consume(client, s1))
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["type"] == "error"
            assert "recycled after 1 sessions" in events[-1]["message"]
            await _wait_until(lambda: client.generation == 2 and client._ready.is_set())
            assert client.status()["alive"] is True
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_unprompted_session_blocks_recycle_only_for_grace(self, procs):
        client = _fast_client(recycle_after_sessions=1, recycle_drain_timeout=2.0,
                              mcp_servers=_MCP)
        client._UNPROMPTED_GRACE = 0.1
        await client.start()
        await client.initialize()
        try:
            await client.new_session()  # never prompted
            await asyncio.sleep(0.03)
            assert client.generation == 1  # still within the grace window
            await _wait_until(lambda: client.generation == 2 and client._ready.is_set())
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_recycle_disabled(self, procs):
        client = _fast_client(recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            for _ in range(3):
                await client.new_session()
            assert client.status()["recycle_pending"] is False
            assert client.sessions_since_start == 3
            assert client._recycle_task is None
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_stop_during_pending_recycle(self, procs):
        client = _fast_client(recycle_after_sessions=1, recycle_drain_timeout=5.0,
                              mcp_servers=_MCP)
        await client.start()
        await client.initialize()
        s1 = await client.new_session()
        turn = asyncio.create_task(_consume(client, s1))
        await _wait_until(lambda: bool(procs[0].prompts))
        waiter = asyncio.create_task(client.new_session())
        await asyncio.sleep(0.02)
        await client.stop()
        events = await asyncio.wait_for(turn, timeout=1.0)
        assert events[-1]["type"] == "error"
        # The waiting new_session is released and fails fast.
        with pytest.raises(ACPError, match="not running"):
            await asyncio.wait_for(waiter, timeout=1.0)
        assert len(procs) == 1


# ---------------------------------------------------------------------------
# session/load (conversation session reuse)
# ---------------------------------------------------------------------------

_REPLAY = [
    {"sessionUpdate": "user_message_chunk",
     "content": {"type": "text", "text": "remember ZEBRA-42"}},
    {"sessionUpdate": "agent_message_chunk",
     "content": {"type": "text", "text": "OLD HISTORY"}},
    {"sessionUpdate": "agent_thought_chunk",
     "content": {"type": "text", "text": "old thought"}},
    {"sessionUpdate": "tool_call", "toolCallId": "old-tool", "title": "Reading x",
     "kind": "read", "rawInput": {"path": "/tmp/x"}},
]


class TestLoadSession:
    """``load_session`` resumes a session and drops the replayed history."""

    @pytest.mark.asyncio
    async def test_load_sends_params_and_drops_replay(self, procs, tmp_path):
        client = _fast_client(mcp_servers=[{"name": "m", "command": "x"}])
        await client.start()
        await client.initialize()
        try:
            procs[0].load_replay = list(_REPLAY)
            await client.load_session("old-sid", str(tmp_path))

            assert procs[0].loads == [{
                "sessionId": "old-sid", "cwd": str(tmp_path),
                "mcpServers": [{"name": "m", "command": "x"}],
            }]
            # The replay was consumed without creating any per-session state.
            assert client._event_queues == {}
            assert client.get_tool_audit("old-sid") is None
            assert "old-sid" not in client._session_metadata
            assert "old-sid" not in client._loading_sessions
            assert client.sessions_since_start == 1

            # A new turn on the loaded session sees only its own events.
            turn = asyncio.create_task(_consume(client, "old-sid"))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify("old-sid", {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "ZEBRA-42"},
            })
            procs[0].finish_all()
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events == [
                {"type": "text", "content": "ZEBRA-42"},
                {"type": "done", "finish_reason": "stop", "usage": {}},
            ]
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_explicit_mcp_servers_override_default(self, procs, tmp_path):
        client = _fast_client(mcp_servers=[{"name": "m", "command": "x"}])
        await client.start()
        await client.initialize()
        try:
            await client.load_session("sid", str(tmp_path), [])
            assert procs[0].loads[0]["mcpServers"] == []
        finally:
            await client.stop()

    def test_replay_never_reaches_an_existing_queue(self):
        """Even with a queue registered, updates for a loading session are dropped."""
        client = ACPClient()
        queue: asyncio.Queue = asyncio.Queue()
        client._event_queues["sid"] = queue
        client._loading_sessions.add("sid")
        for update in _REPLAY:
            client._handle_notification({
                "method": "session/update",
                "params": {"sessionId": "sid", "update": update},
            })
        client._handle_notification({
            "method": "_kiro.dev/metadata",
            "params": {"sessionId": "sid", "credits": 1.5},
        })
        assert queue.empty()
        assert client.get_tool_audit("sid") is None
        assert client._session_metadata == {}

    @pytest.mark.asyncio
    async def test_load_failure_raises_and_keeps_dropping_replay(self, procs, tmp_path):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            procs[0].load_error = {"code": -32603, "message": "Session not found"}
            with pytest.raises(ACPError, match="Session not found"):
                await client.load_session("gone", str(tmp_path))
            # A late replay for the abandoned load is still dropped.
            assert "gone" in client._loading_sessions
            assert client.sessions_since_start == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_load_sets_model_and_configured_mode(self, procs, tmp_path):
        client = _fast_client(mode="kiro_planner")
        await client.start()
        await client.initialize()
        try:
            await client.load_session("sid", str(tmp_path), model="claude-x")
            methods = procs[0].methods
            assert methods[-3:] == [
                "session/load", "session/set_mode", "session/set_model",
            ]
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_load_reinstalls_system_prompt_agent(self, procs, tmp_path):
        agents = tmp_path / "agents"
        client = _fast_client(system_prompt_channel="agent", agents_dir=agents)
        written = []
        real_handle = FakeProc.handle

        def spy(self: FakeProc, msg: dict) -> None:
            if msg.get("method") == "session/set_mode":
                written.append(msg["params"]["modeId"])
                # The agent file exists while kiro-cli selects it.
                assert (agents / f"{msg['params']['modeId']}.json").exists()
            real_handle(self, msg)

        await client.start()
        await client.initialize()
        procs[0].handle = spy.__get__(procs[0])  # type: ignore[method-assign]
        try:
            await client.load_session("sid", str(tmp_path), system_prompt="Be Claude.")
            assert len(written) == 1 and written[0].startswith("kiro-gateway-sys-")
            assert list(agents.glob("*.json")) == []
            # The delta of a resumed session must not lose a leading message.
            assert "sid" not in client._system_prompt_sessions
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_load_fails_when_agent_cannot_be_reinstalled(self, procs, tmp_path):
        client = _fast_client(
            system_prompt_channel="agent", agents_dir=tmp_path / "agents"
        )
        await client.start()
        await client.initialize()
        try:
            procs[0].errors["session/set_mode"] = {
                "code": -32603, "message": "Mode not found",
            }
            with pytest.raises(ACPError, match="system-prompt agent"):
                await client.load_session("sid", str(tmp_path), system_prompt="Be Claude.")
            assert list((tmp_path / "agents").glob("*.json")) == []
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_load_waits_for_recycle(self, procs, tmp_path):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            client._ready.clear()
            task = asyncio.create_task(client.load_session("sid", str(tmp_path)))
            await asyncio.sleep(0.03)
            assert not task.done()
            assert procs[0].loads == []
            client._ready.set()
            await asyncio.wait_for(task, timeout=1.0)
            assert len(procs[0].loads) == 1
        finally:
            await client.stop()

    def test_resolve_cwd_matches_new_session_choice(self, tmp_path):
        from kiro.acp_models import FilesystemRoot, GatewayCapabilities

        caps = GatewayCapabilities(filesystem=[FilesystemRoot(path=str(tmp_path))])
        assert ACPClient.resolve_cwd(caps) == str(tmp_path)
        assert ACPClient.resolve_cwd(None) == __import__("os").getcwd()


class TestCleanupPromptOwnership:
    """A finished turn never tears down the queue of a newer turn."""

    def test_cleanup_keeps_newer_queue(self):
        client = ACPClient()
        old: asyncio.Queue = asyncio.Queue()
        new: asyncio.Queue = asyncio.Queue()
        client._event_queues["sid"] = new
        client._prompt_sessions["req-old"] = "sid"
        client._cleanup_prompt("sid", "req-old", old)
        assert client._event_queues["sid"] is new
        assert "req-old" not in client._prompt_sessions
        client._cleanup_prompt("sid", "req-new", new)
        assert "sid" not in client._event_queues


# ---------------------------------------------------------------------------
# Wedged-process recycle after consecutive idle timeouts
# ---------------------------------------------------------------------------

class TestIdleRecycle:
    """N consecutive idle timeouts recycle kiro-cli; a finished turn resets."""

    @pytest.mark.asyncio
    async def test_recycle_after_consecutive_idle_timeouts(self, procs):
        client = _fast_client(idle_timeout=0.05, idle_recycle_after=2,
                              recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            first = await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
            assert first[-1]["code"] == GATEWAY_TIMEOUT_CODE
            await asyncio.sleep(0.05)
            assert client.generation == 1
            assert client.status()["recycle_pending"] is False

            second = await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
            assert second[-1]["code"] == GATEWAY_TIMEOUT_CODE
            await _wait_until(
                lambda: client.generation == 2 and client._ready.is_set(), timeout=2.0
            )
            assert client._consecutive_idle_timeouts == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_completed_turn_resets_the_count(self, procs):
        client = _fast_client(idle_timeout=0.05, idle_recycle_after=2,
                              recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
            assert client._consecutive_idle_timeouts == 1
            # Let the cancelled turn's drain settle before the next turn.
            await _wait_until(lambda: not client._drain_tasks)

            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].finish_all()
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["type"] == "done"
            assert client._consecutive_idle_timeouts == 0

            await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
            await asyncio.sleep(0.05)
            assert client.generation == 1
            assert client.status()["recycle_pending"] is False
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_turn_timeout_does_not_count(self, procs):
        client = _fast_client(idle_timeout=5, turn_timeout=0.05,
                              idle_recycle_after=1, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            events = await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
            assert "ACP_TURN_TIMEOUT" in events[-1]["message"]
            assert client._consecutive_idle_timeouts == 0
            assert client.status()["recycle_pending"] is False
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_disabled(self, procs):
        client = _fast_client(idle_timeout=0.05, idle_recycle_after=0,
                              recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            for _ in range(3):
                await asyncio.wait_for(_consume(client, session_id), timeout=1.0)
                await _wait_until(lambda: not client._drain_tasks)
            assert client.status()["recycle_pending"] is False
            assert client.generation == 1
        finally:
            await client.stop()


# ---------------------------------------------------------------------------
# Follow-up review fixes
# ---------------------------------------------------------------------------

class TestRecyclePolicy:
    """S1: forced recycles count MCP sessions; plain ones only recycle when idle."""

    @pytest.mark.asyncio
    async def test_plain_sessions_do_not_force_a_recycle(self, procs):
        client = _fast_client(recycle_after_sessions=2, recycle_idle_after_sessions=0,
                              recycle_hard_limit_sessions=0)
        await client.start()
        await client.initialize()
        try:
            for _ in range(5):
                await client.new_session()
            status = client.status()
            assert status["sessions_since_start"] == 5
            assert status["mcp_sessions_since_start"] == 0
            assert status["recycle_pending"] is False
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_mcp_sessions_and_loads_count(self, procs, tmp_path):
        client = _fast_client(recycle_after_sessions=3, recycle_idle_after_sessions=0,
                              recycle_hard_limit_sessions=0)
        await client.start()
        await client.initialize()
        try:
            await client.new_session(mcp_servers=_MCP)
            await client.new_session()  # plain: not counted
            await client.load_session("old", str(tmp_path), _MCP)
            assert client.status()["mcp_sessions_since_start"] == 2
            assert client.status()["recycle_pending"] is False
            await client.new_session(mcp_servers=_MCP)
            assert client.status()["recycle_pending"] is True
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_hard_limit_forces_a_recycle(self, procs):
        client = _fast_client(recycle_after_sessions=0, recycle_idle_after_sessions=0,
                              recycle_hard_limit_sessions=3,
                              recycle_drain_timeout=1.0)
        client._UNPROMPTED_GRACE = 0.01
        await client.start()
        await client.initialize()
        try:
            for _ in range(3):
                await client.new_session()
            assert client._recycle_reason == "after 3 sessions (hard limit)"
            await _wait_until(lambda: client.generation == 2 and client._ready.is_set())
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_idle_recycle_waits_for_idleness_and_never_aborts(self, procs):
        client = _fast_client(recycle_after_sessions=0, recycle_idle_after_sessions=2,
                              recycle_hard_limit_sessions=0)
        await client.start()
        await client.initialize()
        try:
            s1 = await client.new_session()
            s2 = await client.new_session()  # threshold reached, but busy
            t1 = asyncio.create_task(_consume(client, s1))
            t2 = asyncio.create_task(_consume(client, s2))
            await _wait_until(lambda: len(procs[0].prompts) == 2)
            # Not pending/blocking: new sessions are served right away.
            assert client.status()["recycle_pending"] is False
            assert client.ready
            assert (await client.new_session()).startswith(f"p{procs[0].pid}")
            client._unprompted_sessions.clear()

            # One turn finishes while the other still runs: no recycle.
            first_req = next(iter(procs[0].prompts))
            procs[0].finish(first_req)
            await asyncio.sleep(0.05)
            assert client.generation == 1
            # The last turn finishes: the process is idle -> recycled.
            procs[0].finish_all()
            for task in (t1, t2):
                events = await asyncio.wait_for(task, timeout=1.0)
                assert events[-1]["type"] == "done"
            await _wait_until(lambda: client.generation == 2 and client._ready.is_set())
            assert client.status()["sessions_since_start"] == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_idle_recycle_skips_recently_opened_session(self, procs):
        client = _fast_client(recycle_after_sessions=0, recycle_idle_after_sessions=1,
                              recycle_hard_limit_sessions=0)
        await client.start()
        await client.initialize()
        try:
            s1 = await client.new_session()
            turn = asyncio.create_task(_consume(client, s1))
            await _wait_until(lambda: bool(procs[0].prompts))
            await client.new_session()  # opened, not yet prompted
            procs[0].finish_all()
            await asyncio.wait_for(turn, timeout=1.0)
            await asyncio.sleep(0.05)
            assert client.generation == 1
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_warmup_session_is_discounted(self, procs):
        client = _fast_client(recycle_after_sessions=1, recycle_idle_after_sessions=0,
                              recycle_hard_limit_sessions=0, mcp_servers=_MCP)
        await client.start()
        await client.initialize()
        try:
            warmup = await client.new_session(mcp_servers=[])
            client.discount_session(warmup)
            assert client.sessions_since_start == 0
            assert client._unprompted_sessions == {}
            client.discount_session(warmup)  # idempotent
            client.discount_session("unknown")
            assert client.sessions_since_start == 0
        finally:
            await client.stop()


class TestToolRunPausesIdleWatchdog:
    """S2: a silent kiro-cli tool run is not an idle stall."""

    @pytest.mark.asyncio
    async def test_idle_paused_while_tool_runs(self, procs):
        client = _fast_client(idle_timeout=0.05, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            proc = procs[0]
            proc.notify(session_id, {"sessionUpdate": "tool_call", "toolCallId": "t1",
                                     "title": "Running: make", "kind": "execute",
                                     "status": "in_progress", "rawInput": {}})
            await asyncio.sleep(0.2)  # 4x the idle timeout, silently
            assert not turn.done()
            proc.notify(session_id, {"sessionUpdate": "tool_call_update",
                                     "toolCallId": "t1", "status": "completed"})
            proc.notify(session_id, {"sessionUpdate": "agent_message_chunk",
                                     "content": {"type": "text", "text": "built"}})
            proc.finish_all()
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert [e["type"] for e in events] == [
                "tool_call", "tool_call_update", "text", "done",
            ]
            assert client._consecutive_idle_timeouts == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_idle_resumes_after_tool_completes(self, procs):
        client = _fast_client(idle_timeout=0.05, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify(session_id, {"sessionUpdate": "tool_call", "toolCallId": "t1",
                                         "title": "x", "kind": "read"})
            procs[0].notify(session_id, {"sessionUpdate": "tool_call_update",
                                         "toolCallId": "t1", "status": "failed"})
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["code"] == GATEWAY_TIMEOUT_CODE
            assert "ACP_IDLE_TIMEOUT" in events[-1]["message"]
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_already_completed_tool_call_does_not_pause(self, procs):
        client = _fast_client(idle_timeout=0.05, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify(session_id, {"sessionUpdate": "tool_call", "toolCallId": "t1",
                                         "title": "x", "kind": "read",
                                         "status": "completed"})
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["code"] == GATEWAY_TIMEOUT_CODE
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_turn_timeout_still_applies_during_tool_run(self, procs):
        client = _fast_client(idle_timeout=0.05, turn_timeout=0.15,
                              recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify(session_id, {"sessionUpdate": "tool_call", "toolCallId": "t1",
                                         "title": "x", "kind": "execute"})
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert "ACP_TURN_TIMEOUT" in events[-1]["message"]
            assert client._consecutive_idle_timeouts == 0
        finally:
            await client.stop()


class TestRequestTimeoutsCount:
    """S3: hung JSON-RPC requests count towards ACP_IDLE_RECYCLE_AFTER."""

    @pytest.mark.asyncio
    async def test_call_timeouts_trigger_recycle(self, procs):
        client = _fast_client(idle_recycle_after=2, recycle_after_sessions=0,
                              recycle_drain_timeout=1.0)
        await client.start()
        await client.initialize()
        try:
            procs[0].handle = lambda msg: None  # type: ignore[method-assign]
            for method in ("session/new", "session/set_model"):
                with pytest.raises(ACPError, match="timed out"):
                    await client._call(method, {}, timeout=0.02)
            assert client._pending == {}
            await _wait_until(lambda: client.generation == 2 and client._ready.is_set())
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_initialize_timeout_does_not_count(self, procs):
        client = _fast_client(idle_recycle_after=1, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            procs[0].handle = lambda msg: None  # type: ignore[method-assign]
            with pytest.raises(ACPError):
                await client._call("initialize", {}, timeout=0.02)
            assert client._consecutive_idle_timeouts == 0
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_cancelled_call_leaves_no_pending_future(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            procs[0].handle = lambda msg: None  # type: ignore[method-assign]
            call = asyncio.create_task(client._call("session/new", {}, timeout=5))
            await _wait_until(lambda: bool(client._pending))
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            assert client._pending == {}
        finally:
            await client.stop()


def _drop_mcp_requests(proc: FakeProc, method: str) -> None:
    """Make ``proc`` swallow ``method`` requests that register MCP servers."""
    original = proc.handle

    def handle(msg: dict) -> None:
        if msg.get("method") == method and msg["params"].get("mcpServers"):
            return
        original(msg)

    proc.handle = handle  # type: ignore[method-assign]


class TestMcpTimeoutsDoNotCount:
    """N1: a slow MCP server is not a wedged kiro-cli."""

    @pytest.mark.asyncio
    async def test_mcp_bounded_session_new_timeouts_do_not_recycle(self, procs):
        client = _fast_client(idle_recycle_after=1, recycle_after_sessions=0,
                              mcp_servers=_MCP, mcp_init_timeout=0.02)
        await client.start()
        await client.initialize()
        try:
            _drop_mcp_requests(procs[0], "session/new")
            for _ in range(3):
                # The MCP-bounded call times out, then retries without MCP.
                await client.new_session()
                client._unprompted_sessions.clear()
            assert client._consecutive_idle_timeouts == 0
            assert client.status()["recycle_pending"] is False
            assert client.generation == 1
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_mcp_bounded_session_load_timeout_does_not_count(
        self, procs, tmp_path
    ):
        client = _fast_client(idle_recycle_after=1, recycle_after_sessions=0,
                              mcp_servers=_MCP, mcp_init_timeout=0.02)
        await client.start()
        await client.initialize()
        try:
            _drop_mcp_requests(procs[0], "session/load")
            with pytest.raises(ACPError, match="timed out"):
                await client.load_session("old", str(tmp_path))
            assert client._consecutive_idle_timeouts == 0
            assert client.status()["recycle_pending"] is False
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_plain_timeouts_still_count(self, procs):
        client = _fast_client(idle_recycle_after=3, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            procs[0].handle = lambda msg: None  # type: ignore[method-assign]
            with pytest.raises(ACPError, match="timed out"):
                await client._call("session/new", {}, timeout=0.02)
            assert client._consecutive_idle_timeouts == 1
            with pytest.raises(ACPError, match="timed out"):
                await client._call("session/new", {}, timeout=0.02,
                                   count_timeout=False)
            assert client._consecutive_idle_timeouts == 1
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_successful_call_keeps_the_counter(self, procs):
        """Quick answers (session/new for the next request) must not mask a
        process whose turns keep stalling; only a completed turn resets."""
        client = _fast_client(idle_recycle_after=3, recycle_after_sessions=0)
        await client.start()
        await client.initialize()
        try:
            client._consecutive_idle_timeouts = 2
            await client._call("session/set_mode", {})
            assert client._consecutive_idle_timeouts == 2
        finally:
            await client.stop()


class TestRejectedToolUnpausesWatchdog:
    """N2: a rejected permission request must not leave the watchdog paused."""

    @staticmethod
    def _permission(proc: FakeProc, session_id: str, tool_id: str) -> None:
        payload = {
            "jsonrpc": "2.0", "id": "perm-1",
            "method": "session/request_permission",
            "params": {
                "sessionId": session_id,
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ],
                "toolCall": {"toolCallId": tool_id, "title": "x", "kind": "execute"},
            },
        }
        proc.stdout.feed((json.dumps(payload) + "\n").encode())

    @pytest.mark.asyncio
    async def test_rejected_permission_lets_idle_timeout_fire(self, procs):
        client = _fast_client(idle_timeout=0.05, recycle_after_sessions=0,
                              trust_tools=False)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify(session_id, {"sessionUpdate": "tool_call",
                                         "toolCallId": "t1", "title": "x",
                                         "kind": "execute", "status": "in_progress"})
            await _wait_until(lambda: "t1" in client._running_tools[session_id])
            self._permission(procs[0], session_id, "t1")
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["code"] == GATEWAY_TIMEOUT_CODE
            assert "ACP_IDLE_TIMEOUT" in events[-1]["message"]
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_allowed_permission_keeps_watchdog_paused(self, procs):
        client = _fast_client(idle_timeout=0.05, recycle_after_sessions=0,
                              trust_tools=True)
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()
            turn = asyncio.create_task(_consume(client, session_id))
            await _wait_until(lambda: bool(procs[0].prompts))
            procs[0].notify(session_id, {"sessionUpdate": "tool_call",
                                         "toolCallId": "t1", "title": "x",
                                         "kind": "execute", "status": "in_progress"})
            await _wait_until(lambda: "t1" in client._running_tools[session_id])
            self._permission(procs[0], session_id, "t1")
            await asyncio.sleep(0.2)  # 4x the idle timeout
            assert not turn.done()
            assert "t1" in client._running_tools[session_id]
            procs[0].finish_all()
            events = await asyncio.wait_for(turn, timeout=1.0)
            assert events[-1]["type"] == "done"
        finally:
            await client.stop()

    def test_disabled_turn_timeout_warns(self):
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            ACPClient(turn_timeout=0)
            ACPClient(turn_timeout=30)
        finally:
            logger.remove(sink_id)
        assert sum("ACP_TURN_TIMEOUT is disabled" in m for m in messages) == 1


class TestIdleRecycleRespectsPendingRecycle:
    """N4: an idle recycle must not release ``_ready`` under a pending recycle."""

    @pytest.mark.asyncio
    async def test_pending_forced_recycle_still_sets_ready_eventually(self, procs):
        client = _fast_client(recycle_after_sessions=0, recycle_drain_timeout=1.0)
        await client.start()
        await client.initialize()
        try:
            real_restart = client._restart_process

            async def restart_with_forced_recycle(*args: Any, **kwargs: Any) -> None:
                assert client._schedule_recycle("forced")
                await real_restart(*args, **kwargs)

            client._restart_process = restart_with_forced_recycle  # type: ignore[method-assign]
            await client._idle_recycle(client.generation)
            # The idle recycle finished, but a forced recycle is still pending.
            assert client._recycle_pending
            assert not client._ready.is_set()
            await _wait_until(
                lambda: client._ready.is_set() and not client._recycle_pending,
                timeout=2.0,
            )
            assert client.ready
        finally:
            await client.stop()


class TestFailedLoadGrace:
    """S7: a failed load's id is forgotten after a short grace."""

    @pytest.mark.asyncio
    async def test_failed_load_id_is_forgotten(self, procs, tmp_path):
        client = _fast_client()
        client._FAILED_LOAD_GRACE = 0.05
        await client.start()
        await client.initialize()
        try:
            procs[0].load_error = {"code": -32603, "message": "Session not found"}
            with pytest.raises(ACPError):
                await client.load_session("gone", str(tmp_path))
            assert "gone" in client._loading_sessions
            await _wait_until(lambda: "gone" not in client._loading_sessions)
        finally:
            await client.stop()


class TestPromptErrorMarkers:
    """B2/S5 markers set by the real prompt path."""

    @pytest.mark.asyncio
    async def test_prompt_error_carries_events_seen(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        try:
            session_id = await client.new_session()

            async def run_turn(feed_text: bool) -> ACPError:
                task = asyncio.create_task(client.prompt(_params(session_id)))
                await _wait_until(lambda: bool(procs[0].prompts))
                if feed_text:
                    procs[0].notify(session_id, {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "partial"},
                    })
                req_id = next(iter(procs[0].prompts))
                procs[0].prompts.pop(req_id)
                procs[0]._reply_error(req_id, {"code": -32603, "message": "boom"})
                with pytest.raises(ACPError) as excinfo:
                    await asyncio.wait_for(task, timeout=1.0)
                return excinfo.value

            assert (await run_turn(False)).events_seen == 0  # type: ignore[attr-defined]
            assert (await run_turn(True)).events_seen == 1  # type: ignore[attr-defined]
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_prompt_write_failure_has_zero_events_seen(self):
        client = ACPClient()
        with pytest.raises(ACPError) as excinfo:
            await client.prompt(_params("sid"))
        assert excinfo.value.events_seen == 0  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_stop_sequence_done_is_marked_truncated(self):
        client = ACPClient(tool_audit_drain_timeout=0.01)
        _capture_writes(client)
        params = PromptParams(
            session_id="stop-1", stop=["END"],
            messages=[PromptMessage(role="user", content="hi")],
        )

        async def feeder() -> None:
            await _wait_until(lambda: "stop-1" in client._event_queues)
            client._event_queues["stop-1"].put_nowait(
                {"type": "text", "content": "hello END more"}
            )

        task = asyncio.create_task(feeder())
        events = [e async for e in client.prompt_stream(params)]
        await task
        assert events[-1]["type"] == "done"
        assert events[-1]["truncated_by_gateway"] is True


# ---------------------------------------------------------------------------
# Account usage (/usage over _kiro.dev/commands/execute)
# ---------------------------------------------------------------------------

_USAGE_METHOD = "_kiro.dev/commands/execute"
_USAGE_RESULT = {
    "success": True,
    "message": "Credits (4774.43 of 10000 covered in plan), 47.7%",
    "data": {"usageBreakdowns": [{"resourceType": "CREDIT", "percentage": 47.7443}]},
}


class TestFetchAccountUsageSuccess:
    @pytest.mark.asyncio
    async def test_runs_usage_command_on_a_session_without_mcp(self, procs):
        client = _fast_client(mcp_servers=[{"type": "http", "name": "x", "url": "http://x", "headers": []}])
        await client.start()
        await client.initialize()
        procs[0].results[_USAGE_METHOD] = _USAGE_RESULT
        try:
            result = await client.fetch_account_usage()

            assert result == _USAGE_RESULT
            assert procs[0].params["session/new"][-1]["mcpServers"] == []
            execute = procs[0].params[_USAGE_METHOD][-1]
            assert execute["command"] == {"command": "usage", "args": {}}
            assert execute["sessionId"] == f"p{procs[0].pid}-s1"
            assert "session/prompt" not in procs[0].methods
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_usage_session_is_reused_and_not_counted(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        procs[0].results[_USAGE_METHOD] = _USAGE_RESULT
        try:
            await client.fetch_account_usage()
            await client.fetch_account_usage()

            assert procs[0].sessions == 1
            assert len(procs[0].params[_USAGE_METHOD]) == 2
            assert client.status()["sessions_since_start"] == 0
            assert not client._is_busy()
        finally:
            await client.stop()


class TestFetchAccountUsageErrors:
    @pytest.mark.asyncio
    async def test_not_running_raises_without_spawning(self, procs):
        client = _fast_client()
        with pytest.raises(ACPError, match="not running"):
            await client.fetch_account_usage()
        assert procs == []

    @pytest.mark.asyncio
    async def test_rejected_command_forgets_the_session(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        procs[0].errors[_USAGE_METHOD] = {"code": -32602, "message": "Session not found"}
        try:
            with pytest.raises(ACPError, match="Session not found"):
                await client.fetch_account_usage()
            del procs[0].errors[_USAGE_METHOD]
            procs[0].results[_USAGE_METHOD] = _USAGE_RESULT

            assert await client.fetch_account_usage() == _USAGE_RESULT
            assert procs[0].sessions == 2
        finally:
            await client.stop()


class TestFetchAccountUsageEdgeCases:
    @pytest.mark.asyncio
    async def test_restart_opens_a_new_usage_session(self, procs):
        client = _fast_client()
        await client.start()
        await client.initialize()
        procs[0].results[_USAGE_METHOD] = _USAGE_RESULT
        try:
            await client.fetch_account_usage()
            procs[0].crash()
            await _wait_until(
                lambda: client.generation == 2 and client.status()["initialized"]
            )
            procs[1].results[_USAGE_METHOD] = _USAGE_RESULT

            await client.fetch_account_usage()

            assert procs[1].params[_USAGE_METHOD][-1]["sessionId"] == f"p{procs[1].pid}-s1"
        finally:
            await client.stop()

    @pytest.mark.asyncio
    async def test_process_uptime_is_none_before_start(self, procs):
        client = _fast_client()
        assert client.process_uptime_seconds is None
        await client.start()
        try:
            assert client.process_uptime_seconds is not None
            assert client.process_uptime_seconds >= 0
        finally:
            await client.stop()
