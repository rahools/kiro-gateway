#!/usr/bin/env python3
"""Latency benchmark for a RUNNING Kiro Gateway (does not start one).

Fires streaming ``POST /v1/chat/completions`` requests and reports TTFB, TTFT
and total latency per scenario.

Usage:
    uv run python scripts/bench.py                       # all scenarios, 3 runs
    uv run python scripts/bench.py --scenario long --turns 60 --runs 5
    uv run python scripts/bench.py --scenario parallel --concurrency 8 --json

Scenarios:
    short     one tiny user message
    long      ``--turns`` synthetic user/assistant pairs + a final question
    parallel  ``--concurrency`` short requests at once; reports overlap_ratio
              = sum(individual totals) / batch wall time (~1 means serialised,
              ~concurrency means fully parallel)

Metrics (ms): ttfb = first response byte, ttft = first delta with non-empty
``content``, total = end of stream.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from typing import Any

import httpx

FINAL = "Reply with the single word: pong"


def build_long(turns: int) -> list[dict[str, str]]:
    """Build a deterministic synthetic conversation of ``turns`` pairs."""
    msgs: list[dict[str, str]] = []
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": (
            f"For step {i} of Project Aurora, the ingest service must batch events "
            f"into groups of {i * 8} before writing them to the shard store. "
            f"Please note the retry budget for shard {i % 7} is {i % 5 + 2} attempts.")})
        msgs.append({"role": "assistant", "content": (
            f"Understood: step {i} batches {i * 8} events per write to the shard store. "
            f"Shard {i % 7} will use a retry budget of {i % 5 + 2} attempts.")})
    msgs.append({"role": "user", "content": FINAL})
    return msgs


async def one_request(client: httpx.AsyncClient, args: argparse.Namespace,
                      messages: list[dict[str, str]]) -> dict[str, Any]:
    """Run one streaming request and return its timings."""
    body = {"model": args.model, "messages": messages, "stream": True}
    headers = {"Authorization": f"Bearer {args.api_key}"}
    t0 = time.perf_counter()
    res: dict[str, Any] = {"ttfb_ms": None, "ttft_ms": None, "total_ms": None,
                           "ok": False, "error": None}
    try:
        async with client.stream("POST", f"{args.base_url}/v1/chat/completions",
                                 json=body, headers=headers) as resp:
            if resp.status_code != 200:
                res["error"] = f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
            else:
                async for line in resp.aiter_lines():
                    if res["ttfb_ms"] is None:
                        res["ttfb_ms"] = (time.perf_counter() - t0) * 1000
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        res["error"] = str(chunk["error"])[:200]
                    for ch in chunk.get("choices") or []:
                        if res["ttft_ms"] is None and (ch.get("delta") or {}).get("content"):
                            res["ttft_ms"] = (time.perf_counter() - t0) * 1000
                res["ok"] = res["error"] is None
    except Exception as exc:  # noqa: BLE001 - benchmark must keep going
        res["error"] = f"{type(exc).__name__}: {exc}"
    res["total_ms"] = (time.perf_counter() - t0) * 1000
    return res


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in 0..100); ``None`` for empty input."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def summarise(name: str, results: list[dict[str, Any]], wall_ms: float | None = None) -> dict[str, Any]:
    """Aggregate per-request results into one scenario summary."""
    ttft = [r["ttft_ms"] for r in results if r["ok"] and r["ttft_ms"] is not None]
    total = [r["total_ms"] for r in results if r["ok"]]
    out: dict[str, Any] = {
        "scenario": name, "n": len(results),
        "errors": sum(1 for r in results if not r["ok"]),
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
        "total_p50": pct(total, 50), "total_p95": pct(total, 95),
        "error_samples": sorted({r["error"] for r in results if r["error"]})[:3],
    }
    if wall_ms is not None:
        out["wall_ms"] = wall_ms
        out["overlap_ratio"] = round(sum(total) / wall_ms, 2) if wall_ms else None
    return out


async def run_scenario(name: str, client: httpx.AsyncClient, args: argparse.Namespace) -> dict[str, Any]:
    """Run ``--runs`` iterations of one scenario and summarise them."""
    results: list[dict[str, Any]] = []
    walls: list[float] = []
    short = [{"role": "user", "content": FINAL}]
    for _ in range(args.runs):
        if name == "short":
            results.append(await one_request(client, args, short))
        elif name == "long":
            results.append(await one_request(client, args, build_long(args.turns)))
        else:
            t0 = time.perf_counter()
            batch = await asyncio.gather(
                *(one_request(client, args, short) for _ in range(args.concurrency)))
            walls.append((time.perf_counter() - t0) * 1000)
            results.extend(batch)
    return summarise(name, results, sum(walls) / len(walls) if walls else None)


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.0f}"


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--api-key", default=os.environ.get("KIRO_GATEWAY_API_KEY", "change-me"))
    ap.add_argument("--model", default="claude-sonnet-4.6")
    ap.add_argument("--scenario", choices=["short", "long", "parallel", "all"], default="all")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--json", action="store_true", help="print machine-readable results")
    args = ap.parse_args()
    args.base_url = args.base_url.rstrip("/")

    names = ["short", "long", "parallel"] if args.scenario == "all" else [args.scenario]
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        summaries = [await run_scenario(n, client, args) for n in names]

    if args.json:
        print(json.dumps(summaries, indent=2))
        return
    print(f"{'scenario':<9} {'n':>3} {'err':>3} {'ttft p50':>9} {'ttft p95':>9} "
          f"{'total p50':>10} {'total p95':>10} {'wall':>7} {'overlap':>7}")
    for s in summaries:
        print(f"{s['scenario']:<9} {s['n']:>3} {s['errors']:>3} {fmt(s['ttft_p50']):>9} "
              f"{fmt(s['ttft_p95']):>9} {fmt(s['total_p50']):>10} {fmt(s['total_p95']):>10} "
              f"{fmt(s.get('wall_ms')):>7} {s.get('overlap_ratio', '-')!s:>7}")
        for e in s["error_samples"]:
            print(f"    error: {e}")
    print("(times in ms; wall/overlap are for the parallel scenario, per batch)")


if __name__ == "__main__":
    asyncio.run(main())
