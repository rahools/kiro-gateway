"""``GET /stats``: gateway counters and account usage for local tooling.

Used by the macOS menu bar app (``macos/``). Requires the gateway key
(``Authorization: Bearer``), unlike ``/health``, because it reveals account
usage.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from kiro.account_usage import AccountUsageCache
from kiro.auth import verify_openai_key
from kiro.config import APP_VERSION
from kiro.gateway_stats import GatewayStats
from kiro.session_store import SessionStore

router = APIRouter(tags=["Stats"])


def _usage_cache(request: Request) -> AccountUsageCache:
    """Return the app-wide account usage cache, creating it on first use."""
    cache = getattr(request.app.state, "account_usage_cache", None)
    if cache is None:
        cache = AccountUsageCache()
        request.app.state.account_usage_cache = cache
    return cache


def _kiro_cli_block(acp_client: Any) -> dict[str, Any] | None:
    """kiro-cli status plus the current process uptime."""
    if acp_client is None:
        return None
    block = dict(acp_client.status())
    uptime = getattr(acp_client, "process_uptime_seconds", None)
    block["uptime_seconds"] = round(uptime, 1) if isinstance(uptime, (int, float)) else None
    return block


def _conversations_block(shim: Any) -> dict[str, int] | None:
    """Session-reuse store sizes, or ``None`` when reuse is off."""
    store = getattr(shim, "session_store", None) if shim is not None else None
    if not isinstance(store, SessionStore):
        return None
    return {"remembered": len(store), "responses": store.response_count()}


@router.get("/stats", dependencies=[Depends(verify_openai_key)])
async def stats(
    request: Request,
    account_usage: bool = Query(
        default=True,
        description="Include the billing-cycle credit % from kiro-cli /usage (cached 5 min).",
    ),
) -> dict[str, Any]:
    """Report gateway counters, kiro-cli status and account usage.

    Args:
        request: The incoming request (used to reach ``app.state``).
        account_usage: Whether to include ``account_usage`` (may ask kiro-cli
            when the cached value is stale).

    Returns:
        ``{"version", "uptime_seconds", "kiro_cli", "turns", "conversations",
        "credits", "last_context_usage_percentage", "account_usage"}``.
    """
    acp_client = getattr(request.app.state, "acp_client", None)
    shim = getattr(request.app.state, "shim_service", None)
    gateway_stats = getattr(shim, "stats", None) if shim is not None else None
    counters = gateway_stats.snapshot() if isinstance(gateway_stats, GatewayStats) else {
        "uptime_seconds": None,
        "turns": None,
        "credits": None,
        "last_context_usage_percentage": None,
    }

    usage: dict[str, Any] | None = None
    if account_usage and acp_client is not None:
        usage = await _usage_cache(request).get(acp_client.fetch_account_usage)

    return {
        "version": APP_VERSION,
        "uptime_seconds": counters["uptime_seconds"],
        "kiro_cli": _kiro_cli_block(acp_client),
        "turns": counters["turns"],
        "conversations": _conversations_block(shim),
        "credits": counters["credits"],
        "last_context_usage_percentage": counters["last_context_usage_percentage"],
        "account_usage": usage,
    }
