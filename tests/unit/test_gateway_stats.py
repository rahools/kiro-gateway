"""Unit tests for kiro.gateway_stats and its recording in ShimService."""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from kiro.gateway_stats import GatewayStats
from kiro.shim_service import ShimService


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestGatewayStatsSuccess:
    def test_new_stats_are_zero(self):
        snap = GatewayStats().snapshot()
        assert snap["turns"] == {"total": 0, "done": 0, "error": 0, "aborted": 0, "active": 0}
        assert snap["credits"] == {"since_start": 0.0, "last_turn": None}
        assert snap["last_context_usage_percentage"] is None

    def test_turns_are_counted_by_outcome(self):
        stats = GatewayStats()
        for outcome in ("done", "done", "error", "aborted"):
            stats.turn_started()
            stats.record_turn(outcome)

        turns = stats.snapshot()["turns"]
        assert turns == {"total": 4, "done": 2, "error": 1, "aborted": 1, "active": 0}

    def test_credits_are_summed_and_last_turn_kept(self):
        stats = GatewayStats()
        stats.record_turn("done", {"credits": 0.25, "context_usage_percentage": 3.5})
        stats.record_turn("done", {"credits": 1.5, "context_usage_percentage": 7.0})

        snap = stats.snapshot()
        assert snap["credits"] == {"since_start": 1.75, "last_turn": 1.5}
        assert snap["last_context_usage_percentage"] == 7.0

    def test_active_turns_track_in_flight_requests(self):
        stats = GatewayStats()
        stats.turn_started()
        stats.turn_started()
        assert stats.active == 2
        stats.record_turn("done")
        assert stats.snapshot()["turns"]["active"] == 1

    def test_uptime_uses_injected_clock(self):
        clock = FakeClock(100.0)
        stats = GatewayStats(clock=clock)
        clock.now = 160.5
        assert stats.snapshot()["uptime_seconds"] == 60.5


class TestGatewayStatsEdgeCases:
    def test_unknown_outcome_counts_as_error(self):
        stats = GatewayStats()
        stats.record_turn("weird")
        assert stats.snapshot()["turns"]["error"] == 1

    def test_non_numeric_metadata_is_ignored(self):
        stats = GatewayStats()
        stats.record_turn("done", {"credits": "1.0", "context_usage_percentage": True})
        snap = stats.snapshot()
        assert snap["credits"] == {"since_start": 0.0, "last_turn": None}
        assert snap["last_context_usage_percentage"] is None

    def test_turn_without_credits_keeps_previous_last_turn(self):
        stats = GatewayStats()
        stats.record_turn("done", {"credits": 2.0})
        stats.record_turn("done", {"turn_duration_ms": 10})
        assert stats.snapshot()["credits"]["last_turn"] == 2.0

    def test_active_never_goes_negative(self):
        stats = GatewayStats()
        stats.record_turn("done")
        assert stats.active == 0


# ---------------------------------------------------------------------------
# Recording in ShimService (both modes)
# ---------------------------------------------------------------------------

class StatsACP:
    """Minimal ACP stand-in returning one turn with kiro-cli metadata."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def new_session(self, *args: Any, **kwargs: Any) -> str:
        return "sid"

    async def prompt(self, params: Any) -> dict:
        if self.fail:
            raise RuntimeError("boom")
        return {
            "content": "hi", "tool_calls": [], "finish_reason": "stop", "usage": {},
            "metadata": {"credits": 0.5, "context_usage_percentage": 12.0},
        }

    async def prompt_stream(self, params: Any) -> AsyncIterator[dict]:
        yield {"type": "text", "content": "hi"}
        if self.fail:
            yield {"type": "error", "message": "boom"}
            return
        yield {
            "type": "done", "finish_reason": "stop", "usage": {},
            "metadata": {"credits": 0.25, "context_usage_percentage": 9.0},
        }


_MSG = [{"role": "user", "content": "hello"}]


class TestShimServiceRecordsTurns:
    @pytest.mark.asyncio
    async def test_non_streaming_turn_is_recorded_with_credits(self):
        shim = ShimService(StatsACP(), session_store=None)
        await shim.complete(_MSG)

        snap = shim.stats.snapshot()
        assert snap["turns"]["done"] == 1
        assert snap["turns"]["active"] == 0
        assert snap["credits"]["since_start"] == 0.5
        assert snap["last_context_usage_percentage"] == 12.0

    @pytest.mark.asyncio
    async def test_streaming_turn_is_recorded_with_credits(self):
        shim = ShimService(StatsACP(), session_store=None)
        events = [e async for e in shim.stream_tokens(_MSG)]
        assert events[-1]["type"] == "done"

        snap = shim.stats.snapshot()
        assert snap["turns"]["done"] == 1
        assert snap["credits"]["since_start"] == 0.25

    @pytest.mark.asyncio
    async def test_failed_non_streaming_turn_counts_as_error(self):
        shim = ShimService(StatsACP(fail=True), session_store=None)
        with pytest.raises(RuntimeError):
            await shim.complete(_MSG)
        assert shim.stats.snapshot()["turns"]["error"] == 1

    @pytest.mark.asyncio
    async def test_failed_streaming_turn_counts_as_error(self):
        shim = ShimService(StatsACP(fail=True), session_store=None)
        _ = [e async for e in shim.stream_tokens(_MSG)]
        assert shim.stats.snapshot()["turns"]["error"] == 1

    @pytest.mark.asyncio
    async def test_abandoned_stream_counts_as_aborted(self):
        shim = ShimService(StatsACP(), session_store=None)
        stream = shim.stream_tokens(_MSG)
        first = await stream.__anext__()
        assert first["type"] == "text"
        assert shim.stats.active == 1

        await stream.aclose()

        turns = shim.stats.snapshot()["turns"]
        assert turns["aborted"] == 1
        assert turns["active"] == 0

    @pytest.mark.asyncio
    async def test_stream_closed_after_done_counts_as_done(self):
        shim = ShimService(StatsACP(), session_store=None)
        stream = shim.stream_tokens(_MSG)
        async for event in stream:
            if event["type"] == "done":
                break
        await stream.aclose()
        assert shim.stats.snapshot()["turns"]["done"] == 1
