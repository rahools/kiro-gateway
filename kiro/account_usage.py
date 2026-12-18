"""Account (billing-cycle) credit usage from kiro-cli's ``/usage`` command.

kiro-cli exposes its slash commands over ACP as a Kiro extension. Verified
against a live kiro-cli 3.12.1 probe (``scripts/probe_usage.py``):

* ``/usage`` is listed in the ``_kiro.dev/commands/available`` notification
  (``{"name": "/usage", "meta": {"inputType": "panel"}}``).
* ``_kiro.dev/commands/execute`` with
  ``{"sessionId", "command": {"command": "usage", "args": {}}}`` returns
  ``{"success": true, "message": "<panel text>", "data": {"planName",
  "billingCycleReset", "usageBreakdowns": [{"resourceType": "CREDIT",
  "used", "limit", "percentage", ...}], ...}}``.
* It runs no turn: no ``session/prompt`` is sent and no ``meteringUsage``
  notification follows, so reading it costs no credits.

The fixture ``tests/fixtures/kiro_usage/`` holds the real response. This module
only parses that response and caches it; :meth:`ACPClient.fetch_account_usage`
performs the call.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

USAGE_OK_TTL = 300.0
USAGE_ERROR_TTL = 60.0

_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


class AccountUsageError(Exception):
    """The ``/usage`` response carried no usable credit percentage."""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def parse_usage_percent(text: str) -> float | None:
    """Extract the credit percentage from ``/usage`` panel text.

    Prefers a percentage on a line mentioning credits (``Credits (4774.43 of
    10000 covered in plan), 47.7%``), else the first percentage anywhere.

    Args:
        text: The ``message`` text of the ``/usage`` response.

    Returns:
        The percentage, or ``None`` when the text contains none.
    """
    if not isinstance(text, str) or not text:
        return None
    lines = text.splitlines()
    for line in lines:
        if "credit" in line.lower():
            match = _PERCENT_RE.search(line)
            if match:
                return float(match.group(1))
    match = _PERCENT_RE.search(text)
    return float(match.group(1)) if match else None


def parse_account_usage(result: Any) -> dict[str, Any]:
    """Turn a ``_kiro.dev/commands/execute`` ``/usage`` result into a summary.

    The structured ``data.usageBreakdowns`` entry with ``resourceType ==
    "CREDIT"`` is preferred; the panel ``message`` text is the fallback.

    Args:
        result: The JSON-RPC ``result`` object.

    Returns:
        ``{"credits_used_percent", "plan_name", "resets_on"}`` (the last two
        may be ``None``).

    Raises:
        AccountUsageError: The command failed or reported no percentage.
    """
    if not isinstance(result, dict):
        raise AccountUsageError("kiro-cli returned no /usage result")
    if result.get("success") is False:
        message = str(result.get("message") or "kiro-cli /usage failed").strip()
        raise AccountUsageError(message.splitlines()[0] if message else "kiro-cli /usage failed")

    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    percent: float | None = None
    for item in data.get("usageBreakdowns") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("resourceType") or "").upper() != "CREDIT":
            continue
        percent = _number(item.get("percentage"))
        if percent is None:
            used, limit = _number(item.get("used")), _number(item.get("limit"))
            if used is not None and limit:
                percent = used / limit * 100.0
        if percent is not None:
            break
    if percent is None:
        percent = parse_usage_percent(str(result.get("message") or ""))
    if percent is None:
        raise AccountUsageError("kiro-cli /usage reported no credit percentage")

    plan = data.get("planName")
    resets = data.get("billingCycleReset")
    return {
        "credits_used_percent": round(percent, 2),
        "plan_name": plan if isinstance(plan, str) and plan else None,
        "resets_on": resets if isinstance(resets, str) and resets else None,
    }


class AccountUsageCache:
    """Caches the account usage summary; one fetch at a time.

    A successful result is kept for ``ok_ttl`` seconds and a failure for
    ``error_ttl`` seconds, so a ``/stats`` poller asks kiro-cli at most once
    per window. Concurrent callers share a single in-flight fetch.
    """

    def __init__(
        self,
        ok_ttl: float = USAGE_OK_TTL,
        error_ttl: float = USAGE_ERROR_TTL,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        """Create an empty cache.

        Args:
            ok_ttl: Seconds a successful result stays fresh.
            error_ttl: Seconds a failure is remembered before retrying.
            clock: Monotonic clock for expiry (injectable for tests).
            wall_clock: Wall clock for the reported ``fetched_at``.
        """
        self._ok_ttl = ok_ttl
        self._error_ttl = error_ttl
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = asyncio.Lock()
        self._value: dict[str, Any] | None = None
        self._expires_at = 0.0

    def invalidate(self) -> None:
        """Forget the cached value so the next call fetches again."""
        self._value = None
        self._expires_at = 0.0

    def _fresh(self) -> dict[str, Any] | None:
        if self._value is not None and self._clock() < self._expires_at:
            return self._value
        return None

    async def get(self, fetch: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
        """Return the cached summary, fetching it when stale.

        Args:
            fetch: Coroutine factory returning the raw ``/usage`` result.

        Returns:
            ``{"credits_used_percent", "plan_name", "resets_on", "fetched_at",
            "error"}``. On failure the numbers are ``None`` and ``error`` holds
            a short reason; this method never raises (except cancellation).
        """
        cached = self._fresh()
        if cached is not None:
            return cached
        async with self._lock:
            cached = self._fresh()
            if cached is not None:
                return cached
            try:
                summary = parse_account_usage(await fetch())
                value = {**summary, "fetched_at": self._wall_clock(), "error": None}
                ttl = self._ok_ttl
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the caller as data
                reason = str(exc).strip() or type(exc).__name__
                logger.warning(f"Account usage (/usage) unavailable: {reason}")
                value = {
                    "credits_used_percent": None,
                    "plan_name": None,
                    "resets_on": None,
                    "fetched_at": self._wall_clock(),
                    "error": reason,
                }
                ttl = self._error_ttl
            self._value = value
            self._expires_at = self._clock() + ttl
            return value
