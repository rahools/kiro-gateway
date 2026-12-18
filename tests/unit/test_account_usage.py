"""Unit tests for kiro.account_usage — /usage parsing and caching."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from kiro.account_usage import (
    AccountUsageCache,
    AccountUsageError,
    parse_account_usage,
    parse_usage_percent,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "kiro_usage"


def _real_result() -> dict:
    """The live kiro-cli 3.12.1 ``/usage`` answer captured by scripts/probe_usage.py."""
    return json.loads((_FIXTURES / "usage_kiro_power_v3_12_1.json").read_text())["result"]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestParseUsagePercent:
    def test_real_panel_text(self):
        assert parse_usage_percent(_real_result()["message"]) == 47.7

    def test_prefers_the_credit_line(self):
        text = "Context 12%\nCredits (10 of 100 covered in plan), 10.0%"
        assert parse_usage_percent(text) == 10.0

    def test_falls_back_to_first_percentage(self):
        assert parse_usage_percent("Usage: 3% of plan") == 3.0

    @pytest.mark.parametrize("text", ["", "no numbers here", "50 credits", None])
    def test_no_percentage_returns_none(self, text):
        assert parse_usage_percent(text) is None  # type: ignore[arg-type]


class TestParseAccountUsageSuccess:
    def test_real_result_uses_structured_breakdown(self):
        summary = parse_account_usage(_real_result())
        assert summary == {
            "credits_used_percent": 47.74,
            "plan_name": "KIRO POWER",
            "resets_on": "2027-01-01",
        }

    def test_used_and_limit_without_percentage(self):
        result = {"success": True, "data": {"usageBreakdowns": [
            {"resourceType": "CREDIT", "used": 250, "limit": 1000},
        ]}}
        assert parse_account_usage(result)["credits_used_percent"] == 25.0

    def test_text_fallback_when_data_is_missing(self):
        result = {"success": True, "message": "Credits (1 of 4 covered in plan), 25%"}
        summary = parse_account_usage(result)
        assert summary == {"credits_used_percent": 25.0, "plan_name": None, "resets_on": None}

    def test_non_credit_breakdowns_are_skipped(self):
        result = {"success": True, "data": {"usageBreakdowns": [
            {"resourceType": "AGENTIC_REQUEST", "percentage": 90.0},
            {"resourceType": "CREDIT", "percentage": 5.0},
        ]}}
        assert parse_account_usage(result)["credits_used_percent"] == 5.0


class TestParseAccountUsageErrors:
    def test_failed_command_raises_its_first_line(self):
        with pytest.raises(AccountUsageError, match="Not logged in"):
            parse_account_usage({"success": False, "message": "Not logged in\nRun kiro-cli login"})

    def test_missing_percentage_raises(self):
        with pytest.raises(AccountUsageError, match="no credit percentage"):
            parse_account_usage({"success": True, "message": "Estimated Usage", "data": {}})

    @pytest.mark.parametrize("result", [None, [], "text", 3])
    def test_non_dict_result_raises(self, result):
        with pytest.raises(AccountUsageError):
            parse_account_usage(result)

    def test_zero_limit_does_not_divide_by_zero(self):
        result = {"success": True, "data": {"usageBreakdowns": [
            {"resourceType": "CREDIT", "used": 5, "limit": 0},
        ]}}
        with pytest.raises(AccountUsageError):
            parse_account_usage(result)


class TestAccountUsageCache:
    @pytest.mark.asyncio
    async def test_success_is_cached_for_ok_ttl(self):
        clock = FakeClock()
        cache = AccountUsageCache(ok_ttl=300, error_ttl=60, clock=clock, wall_clock=lambda: 42.0)
        calls = 0

        async def fetch():
            nonlocal calls
            calls += 1
            return _real_result()

        first = await cache.get(fetch)
        clock.now += 299
        second = await cache.get(fetch)
        clock.now += 2
        await cache.get(fetch)

        assert first["credits_used_percent"] == 47.74
        assert first["fetched_at"] == 42.0
        assert first["error"] is None
        assert second is first
        assert calls == 2

    @pytest.mark.asyncio
    async def test_error_is_reported_and_cached_for_error_ttl(self):
        clock = FakeClock()
        cache = AccountUsageCache(ok_ttl=300, error_ttl=60, clock=clock)
        calls = 0

        async def fetch():
            nonlocal calls
            calls += 1
            raise RuntimeError("kiro-cli is not running")

        value = await cache.get(fetch)
        clock.now += 59
        await cache.get(fetch)
        clock.now += 2
        await cache.get(fetch)

        assert value["credits_used_percent"] is None
        assert value["error"] == "kiro-cli is not running"
        assert calls == 2

    @pytest.mark.asyncio
    async def test_concurrent_callers_share_one_fetch(self):
        cache = AccountUsageCache()
        calls = 0
        release = asyncio.Event()

        async def fetch():
            nonlocal calls
            calls += 1
            await release.wait()
            return _real_result()

        tasks = [asyncio.create_task(cache.get(fetch)) for _ in range(5)]
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(*tasks)

        assert calls == 1
        assert all(r["credits_used_percent"] == 47.74 for r in results)

    @pytest.mark.asyncio
    async def test_invalidate_forces_a_new_fetch(self):
        cache = AccountUsageCache()
        calls = 0

        async def fetch():
            nonlocal calls
            calls += 1
            return _real_result()

        await cache.get(fetch)
        cache.invalidate()
        await cache.get(fetch)
        assert calls == 2

    @pytest.mark.asyncio
    async def test_exception_without_message_uses_type_name(self):
        cache = AccountUsageCache()

        async def fetch():
            raise TimeoutError()

        assert (await cache.get(fetch))["error"] == "TimeoutError"
