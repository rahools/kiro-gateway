#!/usr/bin/env python3
"""Dev-only probe: does kiro-cli run ``/usage`` over ACP?

Spawns ``kiro-cli acp --agent-engine v2``, runs ``initialize`` and
``session/new`` (no MCP servers), prints the ``_kiro.dev/commands/available``
notification, then calls ``_kiro.dev/commands/execute`` for ``/usage`` and
prints the raw response plus any notification that follows. No
``session/prompt`` is ever sent, so no turn runs.

Usage:
    uv run scripts/probe_usage.py [--kiro-cli PATH] [--wait SECONDS]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any


class Probe:
    """Minimal JSON-RPC client over a kiro-cli ACP subprocess."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc
        self.next_id = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.notifications: list[dict] = []

    async def read_loop(self) -> None:
        assert self.proc.stdout is not None
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                return
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in msg and ("result" in msg or "error" in msg):
                fut = self.pending.pop(msg["id"], None)
                if fut and not fut.done():
                    fut.set_result(msg)
            elif "method" in msg and "id" in msg:
                # Agent -> client request (e.g. permission): refuse politely.
                await self.send({"jsonrpc": "2.0", "id": msg["id"], "result": {
                    "outcome": {"outcome": "cancelled"}}})
            else:
                self.notifications.append(msg)

    async def send(self, msg: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        await self.proc.stdin.drain()

    async def call(self, method: str, params: dict, timeout: float = 60.0) -> dict:
        self.next_id += 1
        rid = self.next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        await self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return await asyncio.wait_for(fut, timeout)


def dump(title: str, obj: Any) -> None:
    print(f"\n===== {title} =====")
    print(json.dumps(obj, indent=2, ensure_ascii=False))


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kiro-cli", default=os.environ.get("KIRO_CLI_PATH", "kiro-cli"))
    parser.add_argument("--wait", type=float, default=5.0)
    parser.add_argument("--command", default="/usage")
    args = parser.parse_args()

    proc = await asyncio.create_subprocess_exec(
        args.kiro_cli, "acp", "--agent-engine", "v2",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=16 * 1024 * 1024,
    )
    probe = Probe(proc)
    reader = asyncio.create_task(probe.read_loop())
    try:
        init = await probe.call("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            },
        })
        dump("initialize", init.get("result", init))
        new = await probe.call("session/new", {"cwd": os.path.expanduser("~"), "mcpServers": []})
        session_id = new["result"]["sessionId"]
        print(f"\nsessionId={session_id}")
        await asyncio.sleep(args.wait)

        available = [n for n in probe.notifications
                     if n.get("method", "").endswith("commands/available")]
        for n in available:
            cmds = n.get("params", {}).get("commands", [])
            usage = [c for c in cmds if "usage" in json.dumps(c).lower()]
            dump("commands/available (usage entries)", usage)
            dump("commands/available (all names)", [c.get("name") for c in cmds])
        if not available:
            dump("notifications so far (no commands/available seen)",
                 [n.get("method") for n in probe.notifications])

        before = len(probe.notifications)
        name = args.command.lstrip("/")
        shapes = [
            {"sessionId": session_id, "command": {"command": name, "args": {}}},
            {"sessionId": session_id, "command": f"/{name}"},
            {"sessionId": session_id, "command": name},
            {"sessionId": session_id, "name": name, "args": {}},
        ]
        for shape in shapes:
            try:
                resp = await probe.call("_kiro.dev/commands/execute", shape, timeout=60)
            except TimeoutError:
                dump(f"execute {json.dumps(shape)}", "TIMEOUT")
                continue
            dump(f"execute params={json.dumps(shape)}", resp)
            if "result" in resp:
                break
        await asyncio.sleep(args.wait)
        after = probe.notifications[before:]
        dump("notifications after execute", after)
        metering = [n for n in after if "meteringUsage" in json.dumps(n)]
        print(f"\nmetering notifications after execute: {len(metering)}")
    finally:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except TimeoutError:
            proc.kill()
        reader.cancel()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
