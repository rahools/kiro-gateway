"""Process-wide gateway counters for ``GET /stats``.

kiro-cli reports credits and context usage per turn (``_kiro.dev/metadata``,
parsed by :meth:`kiro.acp_client.ACPClient._parse_kiro_metadata` and attached
to the terminal ``done`` event as ``metadata``). Nothing else adds them up, so
:class:`GatewayStats` keeps small in-memory totals since the gateway started.

Turns are recorded by :class:`kiro.shim_service.ShimService` once per
completion request (all routes, streaming and non-streaming). The counters
live in memory only and reset when the gateway restarts.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

TURN_OUTCOMES = ("done", "error", "aborted")


def _number(value: Any) -> float | None:
    """Return ``value`` as a float when it is a real number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class GatewayStats:
    """Counts completion turns and kiro-cli credits since the gateway started.

    Single event loop only (no locking): every method is synchronous and
    called from the gateway's asyncio loop.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Create zeroed counters.

        Args:
            clock: Monotonic time source (injectable for tests).
        """
        self._clock = clock
        self._started_at = clock()
        self._outcomes: dict[str, int] = {name: 0 for name in TURN_OUTCOMES}
        self._active = 0
        self._credits_total = 0.0
        self._credits_last_turn: float | None = None
        self._last_context_pct: float | None = None

    def turn_started(self) -> None:
        """Note a completion request that has begun (counted as active)."""
        self._active += 1

    def record_turn(self, outcome: str, metadata: Mapping[str, Any] | None = None) -> None:
        """Record a finished completion request.

        Args:
            outcome: ``done``, ``error`` or ``aborted``; any other value is
                counted as ``error``.
            metadata: The ``done`` event's kiro-cli metadata, if any. Its
                ``credits`` are added to the total and its
                ``context_usage_percentage`` becomes the latest value.
        """
        self._active = max(0, self._active - 1)
        key = outcome if outcome in self._outcomes else "error"
        self._outcomes[key] += 1
        if not metadata:
            return
        credits = _number(metadata.get("credits"))
        if credits is not None:
            self._credits_total += credits
            self._credits_last_turn = credits
        pct = _number(metadata.get("context_usage_percentage"))
        if pct is not None:
            self._last_context_pct = pct

    @property
    def active(self) -> int:
        """Completion requests currently in progress."""
        return self._active

    def uptime_seconds(self) -> float:
        """Seconds since these counters were created."""
        return max(0.0, self._clock() - self._started_at)

    def snapshot(self) -> dict[str, Any]:
        """Return the counters as a JSON-serialisable dict.

        Returns:
            ``{"uptime_seconds", "turns": {"total", "done", "error",
            "aborted", "active"}, "credits": {"since_start", "last_turn"},
            "last_context_usage_percentage"}``.
        """
        finished = sum(self._outcomes.values())
        return {
            "uptime_seconds": round(self.uptime_seconds(), 1),
            "turns": {
                "total": finished,
                **self._outcomes,
                "active": self._active,
            },
            "credits": {
                "since_start": round(self._credits_total, 6),
                "last_turn": self._credits_last_turn,
            },
            "last_context_usage_percentage": self._last_context_pct,
        }
