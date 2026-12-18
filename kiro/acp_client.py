# -*- coding: utf-8 -*-
"""
ACP client — manages a kiro-cli subprocess via the Agent Client Protocol
(ACP, the Zed JSON-RPC 2.0 protocol) over stdio.

Wire protocol (as implemented by `kiro-cli acp`, agent version 2.x):

  1. ``initialize`` (request, once per process)
       params:  {"protocolVersion": 1, "clientCapabilities": {...}}
       result:  {"protocolVersion", "agentCapabilities", "authMethods", ...}

  2. ``session/new`` (request, once per conversation)
       params:  {"cwd": "<abs path>", "mcpServers": []}
       result:  {"sessionId": "<uuid>", "modes": {...}}

  3. ``session/prompt`` (request, per user turn)
       params:  {"sessionId", "prompt": [{"type": "text", "text": "..."}]}
       result:  {"stopReason": "end_turn" | "max_tokens" | ...}

     While a prompt is in flight the agent emits ``session/update``
     notifications (no id) and may send ``session/request_permission``
     requests (with id) back to the gateway.

  4. ``session/cancel`` (notification, no id)
       params:  {"sessionId": "<uuid>"}
     Sent when the client abandons a turn (disconnect / cancelled request).
     The agent stops the current turn and returns the pending
     ``session/prompt`` result with ``stopReason: "cancelled"``. This frees
     the shared subprocess so a subsequent request is not head-of-line
     blocked by the abandoned turn.

``session/update`` payloads carry an ``update.sessionUpdate`` discriminator:
  - ``agent_message_chunk``   → assistant text delta
  - ``agent_thought_chunk``   → reasoning/thinking delta
  - ``tool_call``             → a tool invocation the agent is starting
  - ``tool_call_update``      → status change for a running tool call

The gateway translates these into a normalised internal event contract
(plain dicts) consumed by ShimService and the shim routes:
  - {"type": "text",      "content": str}
  - {"type": "thinking",  "content": str}
  - {"type": "tool_call", "id": str, "name": str, "arguments": dict}
  - {"type": "done",      "finish_reason": str, "usage": dict}
  - {"type": "error",     "message": str}

Process supervision (see :class:`ACPClient`):
  - A streaming turn is bounded by ``ACP_IDLE_TIMEOUT`` (no event from
    kiro-cli) and optionally ``ACP_TURN_TIMEOUT`` (overall cap). On expiry the
    turn yields an ``error`` event with code ``-32001`` and is cancelled.
  - If kiro-cli exits unexpectedly, every pending request/turn fails and the
    process is restarted with exponential backoff.
  - ACP has no ``session/close``; MCP servers registered on ``session/new``
    live until kiro-cli exits. The process is therefore recycled (gracefully
    restarted) after ``ACP_RECYCLE_AFTER_SESSIONS`` sessions.
"""
from __future__ import annotations

import asyncio
import json
import os
import re as _re
import time
import uuid
from asyncio import Queue
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

from loguru import logger

from kiro.acp_models import (
    JsonRpcRequest, JsonRpcResponse,
    SessionInitResult,
    PromptParams,
    GatewayCapabilities,
)
from kiro.config import ACP_STDIO_MAX_BYTES, settings
from kiro.error_mapping import GATEWAY_TIMEOUT_CODE
from kiro.output_limits import StreamLimiter
from kiro.system_prompt_agent import (
    cleanup_stale_agents,
    default_agents_dir,
    is_ephemeral_agent,
    remove_agent,
    split_leading_system,
    write_agent,
)
from kiro.tool_permissions import (
    DECISION_ALLOW,
    DECISION_DENY,
    ToolPermissionPolicy,
    select_option_id,
)
from kiro.tool_audit import ToolAuditStore


# Map ACP stopReason values to the gateway's normalised finish_reason.
_STOP_REASON_MAP: dict[str, str] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "tool_use": "tool_calls",
    "refusal": "stop",
    "cancelled": "stop",
}


def format_plan_text(entries: list, description: str = "") -> str:
    """Render normalised plan entries into a human-readable checklist.

    Used to fold a task list into the reasoning channel for the OpenAI/Anthropic
    shims (the native ACP route surfaces the structured ``plan`` event instead).

    Args:
        entries: A list of ``{"content", "status"}`` dicts.
        description: Optional task-list title.

    Returns:
        A markdown checklist string, or ``""`` when there are no entries.
    """
    if not entries:
        return ""
    header = f"Plan — {description}" if description else "Plan"
    lines = [header]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        box = {"completed": "[x]", "in_progress": "[~]"}.get(entry.get("status"), "[ ]")
        lines.append(f"- {box} {entry.get('content', '')}")
    return "\n".join(lines)


def _render_diff(content: list) -> str:
    """Render ACP ``diff`` content blocks as a unified +/- diff body.

    Each diff block is ``{"type": "diff", "path", "oldText", "newText"}``.
    Removed lines are prefixed ``-``, added lines ``+`` — suitable for a
    fenced ```diff block so harness markdown renderers colour them red/green.

    Args:
        content: The ``content`` list from a tool call/update.

    Returns:
        The diff body (no fences), or ``""`` when there is no diff.
    """
    blocks: list[str] = []
    for block in content or []:
        if not isinstance(block, dict) or block.get("type") != "diff":
            continue
        old_text = block.get("oldText")
        new_text = block.get("newText")
        lines: list[str] = []
        if old_text:
            lines += [f"-{ln}" for ln in str(old_text).splitlines()]
        if new_text:
            lines += [f"+{ln}" for ln in str(new_text).splitlines()]
        if lines:
            blocks.append("\n".join(lines))
    return "\n".join(blocks)


_MAX_TOOL_OUTPUT = 4000

# rawInput keys worth showing as structured activity args (in order), skipping
# internal/huge fields (e.g. __tool_use_purpose, write `content`, todo `tasks`).
_ARG_KEYS = (
    "command", "pattern", "path", "include", "query", "url",
    "label", "operation_name", "service_name", "region", "profile_name",
)
# Values for these keys (or any path-like value) are wrapped in inline code so
# harness markdown renders them in a distinct colour from prose and output.
_CODE_KEYS = {"command", "pattern", "path", "include", "url"}


def _truncate(text: str, limit: int = _MAX_TOOL_OUTPUT) -> str:
    """Truncate long tool output for the reasoning channel."""
    text = text.rstrip()
    if len(text) > limit:
        return text[:limit] + "\n… (truncated)"
    return text


def _format_tool_args(arguments: dict) -> str:
    """Render a tool call's ``rawInput`` as indented activity sub-lines.

    Shows a curated set of meaningful keys; path/command/pattern values are
    wrapped in inline code so a harness highlights them distinctly from output.

    Args:
        arguments: The tool ``rawInput`` dict.

    Returns:
        Newline-joined ``  key=value`` lines, or ``""`` when nothing useful.
    """
    if not isinstance(arguments, dict):
        return ""
    lines: list[str] = []
    for key in _ARG_KEYS:
        value = arguments.get(key)
        if value in (None, "", {}, []):
            continue
        text = str(value)
        if key in _CODE_KEYS or "/" in text:
            text = f"`{text}`"
        lines.append(f"  {key}={text}")
    # File read/edit tools carry path(s) under `operations` rather than `path`.
    operations = arguments.get("operations")
    if isinstance(operations, list):
        for op in operations:
            if isinstance(op, dict) and op.get("path"):
                lines.append(f"  path=`{op['path']}`")
    return "\n".join(lines)


def _summarize_json_output(payload: Any) -> str:
    """Summarise a structured tool result into activity text.

    Handles the ``Json`` result shapes kiro-cli emits on a ``tool_call_update``:

    * **grep** — ``{"numMatches", "numFiles", …}`` → a one-line match summary.
    * **glob** — ``{"filePaths"|"totalFiles", …}`` → a one-line file-count summary.
    * **web_search** — ``{"results": [{"title", "url", "snippet"}, …]}`` → a short
      list of the top result titles/URLs. Verified against a live kiro-cli 2.12.0
      probe: web_search runs as a ``search``-kind tool whose result is this
      ``Json`` shape — without this branch the results are dropped from the
      activity view (inconsistent with grep/glob, which are summarised).
    * **execute (shell)** — ``{"exit_status", "stdout", "stderr"}`` → the command's
      stdout/stderr text, with a ``[exit: …]`` marker appended when the command
      failed (non-zero exit) so a failing command is visible even with no output.
      Verified against a live kiro-cli 2.12.0 probe: shell output (and ``use_aws``,
      which also runs as an ``execute``-kind tool) arrives as this ``Json`` shape,
      **not** as a ``Text`` item — so without this branch the output (and any
      failure) is silently dropped from the activity view.

    Args:
        payload: The ``Json`` value from a tool ``rawOutput`` item.

    Returns:
        The summary/output text, or ``""`` for shapes we don't render (avoids
        dumping arbitrary JSON into the reasoning stream).
    """
    if not isinstance(payload, dict):
        return ""
    if "numMatches" in payload:  # grep
        summary = (
            f"{payload.get('numMatches', 0)} match(es) in "
            f"{payload.get('numFiles', 0)} file(s)"
        )
        if payload.get("truncated"):
            summary += " (truncated)"
        return summary
    if "filePaths" in payload or "totalFiles" in payload:  # glob
        if payload.get("message"):
            return str(payload["message"])
        count = payload.get("totalFiles")
        if count is None:
            count = len(payload.get("filePaths") or [])
        return f"{count} file(s) found"
    # web_search: {"results": [{"title", "url", "snippet"}, ...]}. Checked after
    # grep (whose result items are file/matches, not title/url, and which is
    # caught by numMatches above) so the two never collide.
    results = payload.get("results")
    if (
        isinstance(results, list) and results
        and isinstance(results[0], dict)
        and ("title" in results[0] or "url" in results[0])
    ):
        lines = [f"{len(results)} result(s):"]
        for entry in results[:5]:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            url = str(entry.get("url") or "").strip()
            if title and url:
                lines.append(f"- {title} ({url})")
            elif title or url:
                lines.append(f"- {title or url}")
        return "\n".join(lines)
    # execute (shell): {"exit_status": "exit status: N", "stdout": ..., "stderr": ...}
    if "exit_status" in payload or "stdout" in payload or "stderr" in payload:
        stdout = str(payload.get("stdout") or "").rstrip()
        stderr = str(payload.get("stderr") or "").rstrip()
        segments = [seg for seg in (stdout, stderr) if seg]
        body = "\n".join(segments)
        exit_status = str(payload.get("exit_status") or "").strip()
        match = _re.search(r"-?\d+", exit_status)
        exit_code = int(match.group()) if match else 0
        if exit_code != 0:
            marker = f"[exit: {exit_code}]"
            body = f"{body}\n{marker}" if body else marker
        return body
    return ""


# Markdown inline-formatting characters that must be escaped inside a bold label.
# kiro-cli tool titles are prose that can embed glob patterns / paths (e.g.
# "Finding **/* in linkedin-agent"); interpolating them raw into ``**…**`` makes
# the embedded ``*``/`` ` ``/``~`` collide with the bold markers and leak stray
# literal asterisks into the reasoning channel. ``_`` is deliberately NOT escaped
# — it is not intraword emphasis in CommonMark and escaping it would mangle the
# many identifier-style titles/paths (``use_aws``, ``operation_name``).
_MD_ESCAPE = str.maketrans({c: f"\\{c}" for c in ("\\", "*", "`", "~")})


def _escape_md(text: str) -> str:
    """Escape markdown inline-formatting characters in a label.

    Backslash-escapes ``* ` ~`` (and the backslash itself) so a tool title
    containing glob/markdown characters cannot break the surrounding ``**…**``
    bold wrapping when rendered by a harness's markdown renderer. ``_`` is left
    as-is to avoid mangling identifier-style titles (``use_aws``).

    Args:
        text: The raw label text (a kiro-cli tool title).

    Returns:
        The text with markdown-special characters backslash-escaped.
    """
    return text.translate(_MD_ESCAPE)


def render_tool_activity(event: dict) -> str:
    """Render a streamed tool_call / tool_call_update event as reasoning text.

    Produces kiro-cli-style activity for the OpenAI/Anthropic reasoning channel:
    a bold ``⚙ <title>`` label, structured argument sub-lines (with paths/commands
    in inline code), a fenced ```diff block for file edits (added/removed lines),
    a result summary for searches (grep/glob), and a fenced output block for
    shell/command execution. File-read contents are not dumped.

    Args:
        event: A normalised ``tool_call`` or ``tool_call_update`` event.

    Returns:
        Reasoning text (with surrounding newlines), or ``""`` when nothing to show.
    """
    etype = event.get("type")
    kind = event.get("kind") or ""
    if etype == "tool_call":
        parts: list[str] = []
        name = (event.get("name") or "").strip()
        if name:
            parts.append(f"**⚙ {_escape_md(name)}**")
        args = _format_tool_args(event.get("arguments") or {})
        if args:
            parts.append(args)
        diff = _render_diff(event.get("content") or [])
        if diff:
            parts.append("```diff\n" + diff + "\n```")
        return ("\n" + "\n".join(parts) + "\n") if parts else ""
    if etype == "tool_call_update":
        output = (event.get("output") or "").strip()
        if not output:
            return ""
        if kind == "execute":  # shell command output → fenced block
            return "\n```\n" + _truncate(output) + "\n```\n"
        if kind == "search":   # grep/glob result summary → inline sub-line
            return f"\n  ↳ {_truncate(output, 500)}\n"
        return ""
    return ""


def render_tool_call_summary(tool_call: dict) -> str:
    """Render an aggregated (non-streaming) tool call as reasoning text.

    Non-streaming equivalent of :func:`render_tool_activity`: label + args +
    file-edit diff + (shell output / search summary).

    Args:
        tool_call: An aggregated tool call with ``name``/``kind``/``arguments``/
            ``content``/``output``.

    Returns:
        Reasoning text (with surrounding newlines), or ``""`` when empty.
    """
    parts: list[str] = []
    name = (tool_call.get("name") or "").strip()
    if name:
        parts.append(f"**⚙ {_escape_md(name)}**")
    args = _format_tool_args(tool_call.get("arguments") or {})
    if args:
        parts.append(args)
    diff = _render_diff(tool_call.get("content") or [])
    if diff:
        parts.append("```diff\n" + diff + "\n```")
    output = (tool_call.get("output") or "").strip()
    if output:
        if tool_call.get("kind") == "execute":
            parts.append("```\n" + _truncate(output) + "\n```")
        elif tool_call.get("kind") == "search":
            parts.append(f"  ↳ {_truncate(output, 500)}")
    return ("\n" + "\n".join(parts) + "\n") if parts else ""


class ACPError(Exception):
    """Raised when the agent returns a JSON-RPC error response."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class ACPClient:
    """
    Manages a single ``kiro-cli acp`` subprocess.

    Lifetime: created once per gateway process, shared across requests.
    Concurrency: coroutine-safe. ``initialize`` runs once at startup;
    ``new_session`` is called per request to obtain an isolated sessionId,
    so concurrent prompts never interfere.

    The ``command`` parameter maps directly to the ``KIRO_CLI_PATH`` env var.

    Supervision: when the subprocess exits unexpectedly the client fails all
    in-flight work and restarts it in the background with exponential backoff
    (``_RESTART_BACKOFF_INITIAL`` doubling up to ``_RESTART_BACKOFF_MAX``; the
    backoff only resets once a process has stayed up for
    ``_RESTART_STABLE_SECONDS``, so a crash loop keeps backing off). It also
    recycles the process after ``ACP_RECYCLE_AFTER_SESSIONS`` sessions to free
    the MCP children kiro-cli keeps per session. Each (re)start bumps
    :attr:`generation`; callbacks registered with :meth:`add_restart_listener`
    run after every successful restart or recycle.
    """

    # Restart backoff policy (seconds). Class attributes so tests can shrink them.
    _RESTART_BACKOFF_INITIAL: float = 0.5
    _RESTART_BACKOFF_MAX: float = 30.0
    # A process that stayed up this long counts as healthy: its exit resets
    # the backoff to the initial delay.
    _RESTART_STABLE_SECONDS: float = 60.0
    # How long to wait for kiro-cli to exit after closing stdin before killing.
    _PROC_EXIT_TIMEOUT: float = 5.0
    # Recycler poll interval while waiting for in-flight prompts to finish.
    _RECYCLE_POLL_INTERVAL: float = 0.1
    # A session opened but not yet prompted counts as busy for this long, so a
    # recycle never pulls the process out from under a request that is between
    # session/new and session/prompt. Older never-prompted sessions (e.g. the
    # start-up warm-up session) are ignored.
    _UNPROMPTED_GRACE: float = 10.0
    # How long the id of a failed session/load keeps dropping late history
    # replay notifications before it is forgotten.
    _FAILED_LOAD_GRACE: float = 30.0
    # Tool-call statuses that end a tool run (the idle watchdog resumes).
    _TOOL_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "canceled"})

    def __init__(
        self,
        command: str = "kiro-cli",
        trust_tools: bool = True,
        stdio_limit: int = ACP_STDIO_MAX_BYTES,
        mode: Optional[str] = None,
        agent: Optional[str] = None,
        initial_model: Optional[str] = None,
        effort: Optional[str] = None,
        engine: str = "v2",
        extra_args: Optional[list[str]] = None,
        mcp_servers: Optional[list[dict]] = None,
        mcp_init_timeout: int = 30,
        permission_policy: Optional[ToolPermissionPolicy] = None,
        tool_audit_ttl: Optional[float] = None,
        tool_audit_drain_timeout: Optional[float] = None,
        tool_audit_max_records: Optional[int] = None,
        tool_audit_max_tools: Optional[int] = None,
        tool_audit_max_bytes: Optional[int] = None,
        tool_audit_max_updates: Optional[int] = None,
        system_prompt_channel: str | None = None,
        agents_dir: Path | None = None,
        idle_timeout: float | None = None,
        turn_timeout: float | None = None,
        recycle_after_sessions: int | None = None,
        recycle_drain_timeout: float | None = None,
        idle_recycle_after: int | None = None,
        recycle_idle_after_sessions: int | None = None,
        recycle_hard_limit_sessions: int | None = None,
    ):
        self._command = command
        self._trust_tools = trust_tools
        # Where a harness system prompt goes (see kiro.system_prompt_agent):
        # "agent" installs it as an ephemeral custom agent's prompt, "inline"
        # keeps the legacy ``System:`` label in the user turn.
        self._system_prompt_channel = (
            settings.SYSTEM_PROMPT_CHANNEL
            if system_prompt_channel is None else system_prompt_channel
        )
        self._agents_dir = agents_dir or default_agents_dir()
        # Sessions whose leading system prompt was installed as an agent
        # prompt; their prompt_stream turn omits it from the transcript.
        self._system_prompt_sessions: set[str] = set()
        # Every live session whose system prompt is an agent prompt (unlike
        # _system_prompt_sessions this is kept past the first turn). Lets a
        # resume re-install the agent only when the session originally had it;
        # a session that got the prompt inline already holds it in its history.
        self._agent_prompt_sessions: set[str] = set()
        # Sessions being resumed with session/load. kiro-cli may replay their
        # history as session/update notifications; those are dropped (never
        # queued, audited or surfaced to a client).
        self._loading_sessions: set[str] = set()
        # Declarative allow/deny rules consulted on every
        # session/request_permission (issue #31 comment). ``None`` or an empty
        # policy means only ``trust_tools`` applies, so behaviour is unchanged
        # unless rules are configured. Defaults to the env-configured policy.
        if permission_policy is None:
            permission_policy = ToolPermissionPolicy.from_config(
                settings.ACP_TOOL_ALLOW, settings.ACP_TOOL_DENY,
                default_allow=trust_tools,
            )
        self._permission_policy = permission_policy
        if self._permission_policy.has_rules:
            logger.info(
                f"Tool permission policy active: "
                f"{len(self._permission_policy.deny)} deny rule(s), "
                f"{len(self._permission_policy.allow)} allow rule(s); "
                f"default={'allow' if trust_tools else 'deny'}"
            )
        # Optional ACP session "mode" (agent persona) selected on every session
        # via session/set_mode. Empty/None leaves the session on kiro-cli's
        # default mode (behaviour unchanged).
        self._mode = (mode or "").strip() or None
        # ``kiro-cli acp`` spawn arguments (issue #53). Each is optional; the
        # engine is always pinned explicitly (default "v2") so a future change
        # to kiro-cli's default engine cannot silently alter behaviour.
        self._agent = (agent or "").strip() or None
        self._initial_model = (initial_model or "").strip() or None
        self._effort = (effort or "").strip() or None
        self._engine = (engine or "v2").strip() or "v2"
        self._extra_args = list(extra_args or [])
        # Default MCP servers registered on every session/new (issue: MCP never
        # registered). kiro-cli executes these itself (mcpCapabilities.http) —
        # the only external-tool channel over ACP. Empty leaves the historical
        # behaviour (``mcpServers: []``) unchanged; a per-call override is still
        # accepted by :meth:`new_session` (used by the warm-up session, which
        # skips MCP setup so it can never block startup).
        self._mcp_servers = [dict(s) for s in (mcp_servers or []) if isinstance(s, dict)]
        # Bounded timeout for session/new when MCP servers are registered, so a
        # malformed/unreachable server fails fast instead of stalling every
        # request for the full ACP_TIMEOUT (see config.MCP_INIT_TIMEOUT).
        self._mcp_init_timeout = mcp_init_timeout
        # Max bytes per JSON-RPC line read from kiro-cli stdout (see config).
        self._stdio_limit = stdio_limit
        self._tool_audit = ToolAuditStore(
            ttl_seconds=(
                settings.ACP_TOOL_AUDIT_TTL
                if tool_audit_ttl is None else tool_audit_ttl
            ),
            max_records=(
                settings.ACP_TOOL_AUDIT_MAX_RECORDS
                if tool_audit_max_records is None else tool_audit_max_records
            ),
            max_tools=(
                settings.ACP_TOOL_AUDIT_MAX_TOOLS
                if tool_audit_max_tools is None else tool_audit_max_tools
            ),
            max_bytes=(
                settings.ACP_TOOL_AUDIT_MAX_BYTES
                if tool_audit_max_bytes is None else tool_audit_max_bytes
            ),
            max_updates=(
                settings.ACP_TOOL_AUDIT_MAX_UPDATES
                if tool_audit_max_updates is None else tool_audit_max_updates
            ),
        )
        self._tool_audit_drain_timeout = max(
            0.0,
            settings.ACP_TOOL_AUDIT_DRAIN_TIMEOUT
            if tool_audit_drain_timeout is None else tool_audit_drain_timeout,
        )
        self._proc: Optional[asyncio.subprocess.Process] = None
        # Pending request id -> Future (for initialize / session/new).
        self._pending: dict[str, asyncio.Future] = {}
        # Per-session event queues for streaming prompts.
        self._event_queues: dict[str, Queue] = {}
        # Prompt request id -> sessionId, so the final result can be routed
        # to the correct session queue as a terminal "done" event.
        self._prompt_sessions: dict[str, str] = {}
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        # Fire-and-forget session/cancel notification tasks, tracked so they
        # survive the teardown of a disconnected streaming generator and can
        # be cleaned up on stop().
        self._cancel_tasks: set[asyncio.Task] = set()
        # Post-cancel drain tasks keep the ACP queue alive long enough to capture
        # late tool updates and the terminal session/prompt result.
        self._drain_tasks: set[asyncio.Task] = set()
        self._draining_sessions: set[str] = set()
        self._write_lock = asyncio.Lock()
        self._initialized = False
        # Kept for backward-compatibility with older tests/callers.
        self._session_id: Optional[str] = None
        # Live model catalogue captured from session/new (normalised dicts:
        # {"id", "name", "description"}), and kiro-cli's current default model.
        self._available_models: list[dict] = []
        self._current_model_id: Optional[str] = None
        # Live mode ("agent") catalogue captured from session/new (same
        # normalised {"id", "name", "description"} shape) and the session's
        # current default mode id. kiro-cli reports these under a ``modes``
        # block; they let the gateway advertise/select the agent persona.
        self._available_modes: list[dict] = []
        self._current_mode_id: Optional[str] = None
        # Per-session token usage captured from session/update notifications,
        # merged into the terminal "done" event. kiro-cli 2.x does not report
        # usage over ACP today (its /usage view is an interactive REPL command),
        # so this is usually empty and the shims fall back to a tokenizer
        # estimate; it is forward-compatible if a future kiro-cli emits counts.
        self._session_usage: dict[str, dict] = {}
        # Per-session kiro-cli usage/cost/context metadata captured from
        # _kiro.dev/metadata (v2: credits, context%, turn duration) and
        # session_info_update contextUsage (v3: per-category token breakdown).
        # Surfaced additively under usage["kiro_metadata"] — never mixed into
        # the native token counts. Empty when kiro-cli reports nothing.
        self._session_metadata: dict[str, dict] = {}

        # --- Turn watchdogs (seconds; <=0 disables) -------------------------
        self._idle_timeout = float(
            settings.ACP_IDLE_TIMEOUT if idle_timeout is None else idle_timeout
        )
        self._turn_timeout = float(
            settings.ACP_TURN_TIMEOUT if turn_timeout is None else turn_timeout
        )
        if self._turn_timeout <= 0:
            logger.warning(
                "ACP_TURN_TIMEOUT is disabled (<=0): kiro-cli tool runs are "
                "unbounded, because the idle watchdog pauses while a tool is "
                "running. Set ACP_TURN_TIMEOUT to cap a whole turn."
            )

        # --- Supervision / recycling ----------------------------------------
        self._recycle_after = int(
            settings.ACP_RECYCLE_AFTER_SESSIONS
            if recycle_after_sessions is None else recycle_after_sessions
        )
        self._recycle_drain_timeout = max(0.0, float(
            settings.ACP_RECYCLE_DRAIN_TIMEOUT
            if recycle_drain_timeout is None else recycle_drain_timeout
        ))
        # Opportunistic recycle (only when fully idle) after this many sessions
        # of any kind, and a forced recycle at the hard limit (<=0 disables).
        self._recycle_idle_after = int(
            settings.ACP_RECYCLE_IDLE_AFTER_SESSIONS
            if recycle_idle_after_sessions is None else recycle_idle_after_sessions
        )
        self._recycle_hard_limit = int(
            settings.ACP_RECYCLE_HARD_LIMIT_SESSIONS
            if recycle_hard_limit_sessions is None else recycle_hard_limit_sessions
        )
        self._idle_recycle_task: asyncio.Task | None = None
        # Recycle after this many consecutive idle timeouts (<=0 disables).
        self._idle_recycle_after = int(
            settings.ACP_IDLE_RECYCLE_AFTER
            if idle_recycle_after is None else idle_recycle_after
        )
        self._consecutive_idle_timeouts = 0
        # Why the pending recycle was scheduled (logging / aborted-turn error).
        self._recycle_reason = ""
        # How long new_session waits for a restart/recycle before failing.
        self._ready_timeout = max(
            float(settings.ACP_TIMEOUT), self._recycle_drain_timeout + 30.0
        )
        self._stopping = False
        # Set when the reader saw EOF on the current process's stdout.
        self._proc_eof = False
        self._generation = 0
        self._restarts = 0
        self._sessions_since_start = 0
        # Sessions opened/loaded with >= 1 MCP server (ACP_RECYCLE_AFTER_SESSIONS).
        self._mcp_sessions_since_start = 0
        self._started_at: float | None = None
        # Prompt request ids whose turn is still running (or draining).
        self._active_prompt_ids: set[str] = set()
        # session/new calls currently awaiting kiro-cli.
        self._opening_sessions = 0
        # sessionId -> monotonic creation time, until its first prompt.
        self._unprompted_sessions: dict[str, float] = {}
        # Unprompted sessions that were counted as MCP sessions.
        self._unprompted_mcp: set[str] = set()
        # sessionId -> ids of kiro-cli tool calls still running in its turn.
        # While non-empty the idle watchdog is paused (a silent tool run is
        # not a stall); ACP_TURN_TIMEOUT still applies.
        self._running_tools: dict[str, set[str]] = {}
        self._recycle_pending = False
        # Set while new sessions may be opened; cleared during restart/recycle.
        self._ready = asyncio.Event()
        self._ready.set()
        # Serialises crash restarts and recycles.
        self._restart_lock = asyncio.Lock()
        self._supervisor_task: asyncio.Task | None = None
        self._recycle_task: asyncio.Task | None = None
        # Generation of the process the supervisor must replace.
        self._restart_target_gen = 0
        # A further exit was seen while the supervisor was already running.
        self._restart_again = False
        self._backoff_next = self._RESTART_BACKOFF_INITIAL
        self._restart_listeners: list[Callable[[int], None]] = []
        # Never-prompted session used only for kiro-cli's /usage command, and
        # the process generation it belongs to.
        self._usage_session_id: str | None = None
        self._usage_session_gen = 0
        # Agent -> gateway request handlers (kept referenced until done).
        self._agent_request_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _build_argv(self) -> list[str]:
        """Assemble the ``kiro-cli acp`` argv from the configured spawn options.

        Deterministic order: base command, an explicit ``--agent-engine`` pin,
        then the optional ``--agent`` / ``--model`` / ``--effort`` flags (only
        when set), then any raw ``extra_args`` appended verbatim. With nothing
        configured this yields ``[command, "acp", "--agent-engine", "v2"]`` — the
        same process as before plus an explicit engine pin (issue #53).

        Returns:
            The argv list to spawn.
        """
        argv = [self._command, "acp", "--agent-engine", self._engine]
        if self._agent:
            argv += ["--agent", self._agent]
        if self._initial_model:
            argv += ["--model", self._initial_model]
        if self._effort:
            argv += ["--effort", self._effort]
        argv += self._extra_args
        return argv

    async def start(self) -> None:
        """Spawn ``kiro-cli acp`` and begin reading its stdio."""
        self._stopping = False
        await self._spawn()

    async def _spawn(self) -> None:
        """Launch a new ``kiro-cli acp`` process and its stdio reader tasks.

        Bumps :attr:`generation` and resets the per-process session counter.
        The caller must run :meth:`initialize` afterwards.
        """
        argv = self._build_argv()
        if self._system_prompt_channel == "agent":
            try:
                cleanup_stale_agents(self._agents_dir)
            except OSError as exc:
                logger.warning(f"Stale ephemeral agent cleanup failed: {exc}")
        logger.info(f"Spawning ACP subprocess: {' '.join(argv)}")
        self._initialized = False
        self._proc_eof = False
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=self._stdio_limit,
        )
        self._proc = proc
        self._generation += 1
        self._sessions_since_start = 0
        self._mcp_sessions_since_start = 0
        self._started_at = time.monotonic()
        self._reader_task = asyncio.create_task(self._read_loop(proc))
        self._stderr_task = asyncio.create_task(self._stderr_loop(proc))
        logger.info(
            f"kiro-cli ACP subprocess started (pid={proc.pid}, "
            f"generation={self._generation})"
        )

    async def stop(self) -> None:
        """Gracefully stop the subprocess and cancel background tasks.

        Marks the client as stopping first, so neither the crash supervisor
        nor the recycler will start a new process afterwards.
        """
        self._stopping = True
        await self._cancel_tasks_and_wait((
            self._supervisor_task,
            self._recycle_task,
            self._idle_recycle_task,
            *self._cancel_tasks,
            *self._drain_tasks,
            *self._agent_request_tasks,
        ))
        self._cancel_tasks.clear()
        await self._terminate_process(self._proc)
        self._initialized = False
        self._fail_all("kiro-cli subprocess stopped")
        # Only now wake any new_session waiting for a restart/recycle: the
        # process is gone, so it fails fast instead of racing the teardown.
        self._ready.set()
        logger.info("kiro-cli ACP subprocess stopped")

    @staticmethod
    async def _cancel_tasks_and_wait(tasks: Any) -> None:
        """Cancel tasks and wait for them to finish.

        Uses :func:`asyncio.wait` so a task's own ``CancelledError`` is not
        re-raised here, while cancellation of the *caller* still propagates.

        Args:
            tasks: Iterable of tasks (``None`` entries and the current task are
                skipped).
        """
        current = asyncio.current_task()
        pending = [
            task for task in tasks
            if task is not None and task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending)

    async def _terminate_process(
        self, proc: asyncio.subprocess.Process | None
    ) -> None:
        """Stop the stdio readers and terminate a kiro-cli process.

        Closes stdin (kiro-cli exits on EOF), waits up to
        ``_PROC_EXIT_TIMEOUT`` seconds, then kills it. Killing kiro-cli also
        releases its MCP child processes.

        Args:
            proc: The process to terminate (``None`` is a no-op beyond
                cancelling the reader tasks).
        """
        await self._cancel_tasks_and_wait((self._reader_task, self._stderr_task))
        self._reader_task = None
        self._stderr_task = None
        if proc is None or proc.returncode is not None:
            return
        try:
            if proc.stdin and not proc.stdin.is_closing():
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=self._PROC_EXIT_TIMEOUT)
            return
        except (TimeoutError, ProcessLookupError, OSError):
            pass
        try:
            proc.kill()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=self._PROC_EXIT_TIMEOUT)
        except (TimeoutError, ProcessLookupError, OSError) as exc:
            logger.warning(f"kiro-cli (pid={proc.pid}) did not exit after kill: {exc!r}")

    # ------------------------------------------------------------------
    # Supervision: health, crash restart, recycling
    # ------------------------------------------------------------------

    @property
    def generation(self) -> int:
        """Number of kiro-cli processes this client has started (1 after start)."""
        return self._generation

    @property
    def restarts(self) -> int:
        """Number of successful crash restarts and recycles."""
        return self._restarts

    @property
    def ready(self) -> bool:
        """Whether sessions can be used now (no restart/recycle pending)."""
        return self._ready.is_set() and not self._recycle_pending

    @property
    def sessions_since_start(self) -> int:
        """Sessions opened on the current kiro-cli process."""
        return self._sessions_since_start

    @property
    def process_uptime_seconds(self) -> float | None:
        """Seconds since the current kiro-cli process was spawned (``None`` before)."""
        if self._started_at is None:
            return None
        return max(0.0, time.monotonic() - self._started_at)

    def _is_alive(self) -> bool:
        """Whether the current kiro-cli process is running and readable."""
        proc = self._proc
        return proc is not None and proc.returncode is None and not self._proc_eof

    def status(self) -> dict[str, Any]:
        """Return a health snapshot of the kiro-cli subprocess.

        Returns:
            ``{"alive", "pid", "initialized", "generation", "restarts",
            "sessions_since_start", "active_prompts", "recycle_pending"}``.
        """
        proc = self._proc
        return {
            "alive": self._is_alive(),
            "pid": getattr(proc, "pid", None) if proc is not None else None,
            "initialized": self._initialized,
            "generation": self._generation,
            "restarts": self._restarts,
            "sessions_since_start": self._sessions_since_start,
            "mcp_sessions_since_start": self._mcp_sessions_since_start,
            "active_prompts": len(self._active_prompt_ids),
            "recycle_pending": self._recycle_pending,
        }

    def add_restart_listener(self, callback: Callable[[int], None]) -> None:
        """Register a callback run after each successful restart or recycle.

        Args:
            callback: Sync callable receiving the new :attr:`generation`. Any
                session ids cached by the caller are invalid afterwards.
                Exceptions are logged and ignored.
        """
        self._restart_listeners.append(callback)

    def remove_restart_listener(self, callback: Callable[[int], None]) -> None:
        """Unregister a callback added with :meth:`add_restart_listener`.

        Args:
            callback: The callback to remove (unknown callbacks are ignored).
        """
        try:
            self._restart_listeners.remove(callback)
        except ValueError:
            pass

    def _notify_restart_listeners(self) -> None:
        """Invoke every restart listener with the current generation."""
        for callback in list(self._restart_listeners):
            try:
                callback(self._generation)
            except Exception as exc:  # noqa: BLE001 - listener bugs must not break restarts
                logger.warning(f"kiro-cli restart listener {callback!r} failed: {exc!r}")

    def _on_process_exit(self, proc: Any) -> None:
        """Handle EOF on a process's stdout (the process exited or closed it).

        Fails all in-flight work and, unless the client is stopping, schedules
        a supervised restart. EOF from a process that was already replaced is
        ignored.

        Args:
            proc: The process whose stdout reached EOF.
        """
        if proc is not self._proc:
            return
        self._proc_eof = True
        self._initialized = False
        uptime = (
            time.monotonic() - self._started_at
            if self._started_at is not None else 0.0
        )
        self._fail_all("kiro-cli subprocess exited")
        if self._stopping:
            return
        if uptime >= self._RESTART_STABLE_SECONDS:
            self._backoff_next = self._RESTART_BACKOFF_INITIAL
        logger.error(
            f"kiro-cli exited unexpectedly (generation={self._generation}, "
            f"uptime={uptime:.1f}s); scheduling restart"
        )
        self._schedule_restart()

    def _schedule_restart(self) -> None:
        """Start the restart supervisor (single-flight) for the current process."""
        if self._stopping:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Interpreter/loop teardown: nothing can be restarted.
            return
        self._restart_target_gen = self._generation
        self._ready.clear()
        if self._supervisor_task is not None and not self._supervisor_task.done():
            self._restart_again = True
            return
        self._restart_again = False
        self._supervisor_task = loop.create_task(self._supervise_restart())

    async def _supervise_restart(self) -> None:
        """Restart kiro-cli with exponential backoff until it comes back up.

        Each attempt (successful or not) doubles the next delay up to
        ``_RESTART_BACKOFF_MAX``; the delay is reset to
        ``_RESTART_BACKOFF_INITIAL`` only when a process had stayed up for at
        least ``_RESTART_STABLE_SECONDS`` before exiting.
        """
        while not self._stopping:
            delay = self._backoff_next
            self._backoff_next = min(delay * 2, self._RESTART_BACKOFF_MAX)
            logger.warning(f"Restarting kiro-cli in {delay:.1f}s")
            await asyncio.sleep(delay)
            if self._stopping:
                return
            self._restart_again = False
            try:
                async with self._restart_lock:
                    if self._stopping:
                        return
                    if (
                        self._generation != self._restart_target_gen
                        and self._is_alive()
                        and self._initialized
                    ):
                        # A recycle already replaced the dead process.
                        if not self._recycle_pending:
                            self._ready.set()
                        return
                    await self._restart_process(
                        "kiro-cli subprocess exited", reason="crash"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep supervising
                logger.error(f"kiro-cli restart attempt failed: {exc!r}")
                # Whatever this attempt spawned (if anything) is unusable and
                # must be replaced by the next attempt.
                self._restart_target_gen = self._generation
                continue
            if self._restart_again or not self._is_alive():
                continue
            if not self._recycle_pending:
                self._ready.set()
            return

    async def _restart_process(self, fail_message: str, reason: str) -> None:
        """Replace the kiro-cli process. The caller must hold ``_restart_lock``.

        Terminates the old process, fails and clears all per-process state,
        spawns a new process, runs ``initialize`` and notifies restart
        listeners.

        Args:
            fail_message: Error delivered to any still-pending request/turn.
            reason: ``"crash"`` or ``"recycle"`` (logging only).

        Raises:
            Exception: Whatever spawning or ``initialize`` raised.
        """
        old = self._proc
        await self._terminate_process(old)
        self._reset_process_state(fail_message)
        await self._spawn()
        await self.initialize()
        self._restarts += 1
        logger.info(
            f"kiro-cli {reason} restart complete: generation={self._generation} "
            f"restarts={self._restarts}"
        )
        self._notify_restart_listeners()

    def _reset_process_state(self, message: str) -> None:
        """Fail and drop all state tied to the current kiro-cli process.

        Args:
            message: Error message delivered to pending futures and queues.
        """
        self._fail_all(message)
        self._event_queues.clear()
        self._prompt_sessions.clear()
        self._system_prompt_sessions.clear()
        self._agent_prompt_sessions.clear()
        self._session_usage.clear()
        self._session_metadata.clear()
        self._draining_sessions.clear()
        self._active_prompt_ids.clear()
        self._unprompted_sessions.clear()
        self._unprompted_mcp.clear()
        self._running_tools.clear()
        self._loading_sessions.clear()
        self._consecutive_idle_timeouts = 0
        self._initialized = False

    async def _await_ready(self) -> None:
        """Wait while a restart or recycle is in progress.

        Raises:
            ACPError: If kiro-cli does not become ready within the wait budget.
        """
        if self._ready.is_set():
            return
        logger.info("session/new waiting for kiro-cli restart/recycle to finish")
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=self._ready_timeout)
        except TimeoutError:
            raise ACPError(
                -32000, "kiro-cli is restarting; try again later"
            ) from None
        if self._stopping:
            raise ACPError(-32000, "kiro-cli is not running")

    def _prune_unprompted(self) -> None:
        """Forget never-prompted sessions older than ``_UNPROMPTED_GRACE``."""
        cutoff = time.monotonic() - self._UNPROMPTED_GRACE
        for session_id, created in list(self._unprompted_sessions.items()):
            if created < cutoff:
                del self._unprompted_sessions[session_id]
                self._unprompted_mcp.discard(session_id)

    def _is_busy(self) -> bool:
        """Whether recycling now would interrupt a request.

        Busy while any prompt is running/draining, a ``session/new`` is in
        flight, or a session was opened within ``_UNPROMPTED_GRACE`` seconds
        and has not been prompted yet.
        """
        if self._active_prompt_ids or self._opening_sessions:
            return True
        self._prune_unprompted()
        return bool(self._unprompted_sessions)

    def _note_session_opened(self, session_id: str, uses_mcp: bool = False) -> None:
        """Count a new/loaded session and schedule a forced recycle if due.

        Two thresholds force a (draining, blocking) recycle:

        * ``ACP_RECYCLE_AFTER_SESSIONS`` counts only sessions registered with
          at least one MCP server — those leave MCP child processes alive in
          kiro-cli until it exits (the measured leak). Plain sessions do not
          leak processes (live: 1 process / ~279 MB after 7 sessions).
        * ``ACP_RECYCLE_HARD_LIMIT_SESSIONS`` counts every session, as a memory
          backstop.

        ``ACP_RECYCLE_IDLE_AFTER_SESSIONS`` is handled separately by
        :meth:`_maybe_idle_recycle` and never blocks anything.

        The triggering session itself proceeds normally; the recycle runs in a
        background task once the process is idle.

        Args:
            session_id: The session kiro-cli just created or loaded.
            uses_mcp: Whether it was registered with >= 1 MCP server.
        """
        self._sessions_since_start += 1
        if uses_mcp:
            self._mcp_sessions_since_start += 1
        self._prune_unprompted()
        self._unprompted_sessions[session_id] = time.monotonic()
        if uses_mcp:
            self._unprompted_mcp.add(session_id)
        mcp_count = self._mcp_sessions_since_start
        total = self._sessions_since_start
        if self._recycle_after > 0 and mcp_count >= self._recycle_after:
            self._schedule_recycle(f"after {mcp_count} sessions with MCP servers")
        elif self._recycle_hard_limit > 0 and total >= self._recycle_hard_limit:
            self._schedule_recycle(f"after {total} sessions (hard limit)")

    def discount_session(self, session_id: str) -> None:
        """Exclude a never-prompted session from recycle accounting.

        Used for the start-up warm-up session: it must neither count towards
        any recycle threshold nor hold the "recently opened, not prompted"
        window that delays a recycle. Unknown ids are ignored.

        Args:
            session_id: The session to discount.
        """
        if self._unprompted_sessions.pop(session_id, None) is None:
            return
        self._sessions_since_start = max(0, self._sessions_since_start - 1)
        if session_id in self._unprompted_mcp:
            self._unprompted_mcp.discard(session_id)
            self._mcp_sessions_since_start = max(
                0, self._mcp_sessions_since_start - 1
            )

    async def fetch_account_usage(self, timeout: float = 30.0) -> Any:
        """Run kiro-cli's ``/usage`` slash command and return its raw result.

        Uses the ``_kiro.dev/commands/execute`` extension on a dedicated session
        that is never prompted (verified against kiro-cli 3.12.1: no turn runs
        and no credits are metered). The session is opened once per kiro-cli
        process with no MCP servers and excluded from recycle accounting; a
        restart or recycle makes the next call open a new one.

        Args:
            timeout: Seconds to wait for kiro-cli's answer.

        Returns:
            The JSON-RPC ``result`` (parse with
            :func:`kiro.account_usage.parse_account_usage`).

        Raises:
            ACPError: kiro-cli is not ready, rejected the command or timed out.
        """
        if not (self._is_alive() and self._initialized):
            raise ACPError(-32000, "kiro-cli is not running")
        session_id = self._usage_session_id
        if session_id is None or self._usage_session_gen != self._generation:
            session_id = await self.new_session(mcp_servers=[])
            self.discount_session(session_id)
            self._usage_session_id = session_id
            self._usage_session_gen = self._generation
        params = {"sessionId": session_id, "command": {"command": "usage", "args": {}}}
        try:
            return await self._call(
                "_kiro.dev/commands/execute", params, timeout=timeout,
                count_timeout=False,
            )
        except ACPError:
            # The session may be gone (e.g. kiro-cli forgot it): open a new one
            # on the next call instead of failing forever.
            self._usage_session_id = None
            raise

    def _maybe_idle_recycle(self) -> None:
        """Start an opportunistic recycle if one is due and kiro-cli is idle.

        Due after ``ACP_RECYCLE_IDLE_AFTER_SESSIONS`` sessions of any kind.
        Only starts when nothing uses the process (no running/draining turn,
        no session being opened or loaded, no recently opened unprompted
        session), so it never aborts a turn and never makes a request wait for
        a drain. Checked whenever a turn finishes.
        """
        if (
            self._recycle_idle_after <= 0
            or self._sessions_since_start < self._recycle_idle_after
            or self._stopping
            or self._recycle_pending
            or not self._ready.is_set()
            or (self._idle_recycle_task is not None and not self._idle_recycle_task.done())
            or self._is_busy()
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._idle_recycle_task = loop.create_task(
            self._idle_recycle(self._generation)
        )

    async def _idle_recycle(self, generation: int) -> None:
        """Restart kiro-cli now if it is still idle (see :meth:`_maybe_idle_recycle`).

        The idle check and the ``_ready`` gate are applied atomically (no await
        in between), so a request that starts afterwards waits only for the
        restart itself (spawn + ``initialize``), never for a drain.

        Args:
            generation: The process generation the recycle was decided for.
        """
        async with self._restart_lock:
            if (
                self._stopping
                or self._recycle_pending
                or self._generation != generation
                or not self._ready.is_set()
                or not self._is_alive()
                or self._is_busy()
            ):
                return
            sessions = self._sessions_since_start
            self._ready.clear()
            logger.info(
                f"Recycling idle kiro-cli: generation={generation} "
                f"sessions={sessions} (ACP_RECYCLE_IDLE_AFTER_SESSIONS)"
            )
            try:
                await self._restart_process(
                    "kiro-cli was recycled while idle", reason="idle recycle"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - hand over to the supervisor
                logger.error(
                    f"kiro-cli idle recycle failed: {exc!r}; handing over to the "
                    "restart supervisor"
                )
                self._schedule_restart()
                return
            supervisor_busy = (
                self._supervisor_task is not None
                and not self._supervisor_task.done()
            )
            if (
                self._is_alive()
                and not supervisor_busy
                and not self._stopping
                and not self._recycle_pending
            ):
                self._ready.set()

    def _schedule_recycle(self, reason: str) -> bool:
        """Schedule a graceful recycle of the current process (single-flight).

        New sessions wait (``_ready`` is cleared) while the background task
        drains in-flight prompts and restarts kiro-cli.

        Args:
            reason: Human-readable cause, e.g. ``"after 100 sessions"``; used
                in logs and in the error delivered to aborted turns.

        Returns:
            ``True`` when a recycle was scheduled by this call.
        """
        if self._recycle_pending or self._stopping:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self._recycle_pending = True
        self._recycle_reason = reason
        self._ready.clear()
        self._recycle_task = loop.create_task(self._recycle_when_idle())
        return True

    def _note_turn_completed(self) -> None:
        """Reset the consecutive idle-timeout counter after a natural turn end."""
        self._consecutive_idle_timeouts = 0

    def _note_idle_timeout(self, source: str = "prompt") -> None:
        """Count a timeout; recycle a wedged process at the threshold.

        Counts prompt idle timeouts (``ACP_IDLE_TIMEOUT``) and timed-out
        JSON-RPC requests (``session/new``, ``session/load``, ``set_mode``,
        ``set_model``, …). After ``ACP_IDLE_RECYCLE_AFTER`` consecutive ones
        (with no naturally completed turn in between) the process is recycled
        with the same mechanism as ``ACP_RECYCLE_AFTER_SESSIONS``.

        Args:
            source: What timed out (logging only).
        """
        self._consecutive_idle_timeouts += 1
        count = self._consecutive_idle_timeouts
        if self._idle_recycle_after <= 0 or count < self._idle_recycle_after:
            return
        if self._schedule_recycle(f"after {count} consecutive timeouts"):
            logger.warning(
                f"kiro-cli looks wedged: {count} consecutive timeouts (last: "
                f"{source}); recycling the process"
            )
            self._consecutive_idle_timeouts = 0

    async def _recycle_when_idle(self) -> None:
        """Gracefully restart kiro-cli once no request is using it.

        Waits until :meth:`_is_busy` is false or ``ACP_RECYCLE_DRAIN_TIMEOUT``
        elapses, then restarts the process (turns still running at that point
        receive an error event). New sessions wait for this to finish. On
        failure the crash supervisor takes over.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._recycle_drain_timeout
        generation = self._generation
        sessions = self._sessions_since_start
        reason = self._recycle_reason or f"after {sessions} sessions"
        logger.info(
            f"kiro-cli recycle scheduled ({reason}): generation={generation} "
            f"sessions={sessions} active_prompts={len(self._active_prompt_ids)} "
            f"drain_timeout={self._recycle_drain_timeout:g}s"
        )
        succeeded = False
        try:
            while (
                not self._stopping
                and self._is_busy()
                and loop.time() < deadline
            ):
                await asyncio.sleep(self._RECYCLE_POLL_INTERVAL)
            if self._stopping:
                return
            async with self._restart_lock:
                if self._stopping:
                    return
                if self._generation != generation:
                    logger.info(
                        "kiro-cli was already restarted; recycle not needed"
                    )
                else:
                    active = len(self._active_prompt_ids)
                    logger.info(
                        f"Recycling kiro-cli: generation={generation} "
                        f"sessions={sessions} active_prompts={active}"
                        + (" (drain timeout reached; aborting them)" if active else "")
                    )
                    await self._restart_process(
                        f"kiro-cli was recycled {reason}; "
                        "the in-flight turn was aborted",
                        reason="recycle",
                    )
            succeeded = self._is_alive()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - hand over to the supervisor
            logger.error(
                f"kiro-cli recycle failed: {exc!r}; handing over to the restart "
                "supervisor"
            )
            self._schedule_restart()
        finally:
            self._recycle_pending = False
            self._recycle_reason = ""
            supervisor_busy = (
                self._supervisor_task is not None
                and not self._supervisor_task.done()
            )
            # On stop(), stop() itself releases waiters after teardown.
            if succeeded and not supervisor_busy and not self._stopping:
                self._ready.set()

    async def initialize(
        self, capabilities: Optional[GatewayCapabilities] = None
    ) -> SessionInitResult:
        """
        Perform the one-time ACP ``initialize`` handshake.

        The gateway advertises *no* client-side filesystem or terminal
        capabilities: kiro-cli runs its own built-in tools and only asks
        the gateway for permission (``session/request_permission``).

        Args:
            capabilities: Reserved for forward-compatibility (currently unused
                by the wire request, retained for API stability).

        Returns:
            SessionInitResult describing the negotiated protocol version.
        """
        params = {
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            },
        }
        result = await self._call("initialize", params)
        proto = "1"
        if isinstance(result, dict):
            proto = str(result.get("protocolVersion", 1))
            agent = result.get("agentInfo", {})
            logger.info(
                f"ACP initialized: agent={agent.get('name', 'unknown')} "
                f"v{agent.get('version', '?')} protocol={proto}"
            )
        self._initialized = True
        return SessionInitResult(session_id="", protocol_version=proto)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def new_session(
        self,
        capabilities: Optional[GatewayCapabilities] = None,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        mcp_servers: Optional[list[dict]] = None,
        system_prompt: str | None = None,
    ) -> str:
        """
        Create a fresh ACP session and return its id.

        Args:
            capabilities: Optional gateway capabilities; the ``filesystem``
                roots are used to derive the working directory when ``cwd``
                is not given explicitly.
            cwd: Absolute working directory for the session. Defaults to the
                first filesystem root, else the gateway process cwd.
            model: Optional model id to select for this session (forwarded to
                kiro-cli via ``session/set_model``). When omitted, the session
                uses kiro-cli's current default model.
            mode: Optional mode ("agent") id to select for this session
                (forwarded via ``session/set_mode``). When omitted, the
                client's configured default mode (``KIRO_ACP_MODE``) is used,
                and when that is unset too the session keeps kiro-cli's default.
            mcp_servers: Optional list of MCP server configs to register for
                this session (``session/new``'s ``mcpServers``). ``None`` uses
                the client's configured default (``KIRO_MCP_SERVERS`` /
                ``KIRO_MCP_CONFIG``); pass an explicit ``[]`` to register none
                regardless of config (used by the warm-up session so a
                misconfigured/unreachable server cannot block startup). kiro-cli
                executes these tools itself (``mcpCapabilities.http``).
            system_prompt: Optional harness system prompt. With the ``agent``
                channel (default) and no configured mode/agent persona, it is
                installed as the prompt of an ephemeral kiro-cli agent selected
                for this session (see :mod:`kiro.system_prompt_agent`), and the
                session's turn then omits it from the transcript. If that cannot
                be done, the session is created normally and the prompt stays
                in the transcript as a ``System:`` label.

        Returns:
            The agent-assigned ``sessionId``.
        """
        # Never open a session on a process that is about to be recycled or is
        # being restarted after a crash.
        await self._await_ready()
        workdir = cwd or self._derive_cwd(capabilities)
        servers = self._mcp_servers if mcp_servers is None else mcp_servers
        desired_mode = mode or self._mode

        agent_name: str | None = None
        agent_file: Path | None = None
        if self._wants_system_prompt_agent(system_prompt, desired_mode):
            try:
                # Written before session/new: kiro-cli discovers agents when the
                # session is created.
                agent_name, agent_file = write_agent(
                    str(system_prompt), self._agents_dir
                )
            except OSError as exc:
                logger.warning(
                    f"Could not write ephemeral system-prompt agent in "
                    f"{self._agents_dir}: {exc}; sending the system prompt inline"
                )
        installed = False
        open_ms = install_ms = mode_ms = model_ms = 0.0
        try:
            _t0 = time.perf_counter()
            self._opening_sessions += 1
            try:
                result = await self._open_session(workdir, servers)
            finally:
                self._opening_sessions -= 1
            open_ms = (time.perf_counter() - _t0) * 1000
            session_id = str(result["sessionId"])
            self._session_id = session_id
            # Counts towards the recycle thresholds (may schedule a background
            # recycle; this session still proceeds normally).
            self._note_session_opened(session_id, uses_mcp=bool(servers))
            self._capture_available_models(result)
            self._capture_available_modes(result)
            logger.debug(f"ACP session created: {session_id} (cwd={workdir})")
            if agent_name:
                _t0 = time.perf_counter()
                installed = await self._install_system_prompt_agent(
                    session_id, agent_name
                )
                install_ms = (time.perf_counter() - _t0) * 1000
        finally:
            if agent_file is not None:
                # The session keeps the prompt once the mode is selected, so the
                # file is never needed past this point (live probe).
                remove_agent(agent_file)
        if installed:
            self._system_prompt_sessions.add(session_id)
            self._agent_prompt_sessions.add(session_id)
        elif desired_mode and desired_mode != self._current_mode_id:
            # Select the mode ("agent") only when one is requested (per call or
            # via the configured default) and it differs from the session's
            # current mode, so the common default-mode path adds no round-trip.
            _t0 = time.perf_counter()
            await self.set_mode(session_id, desired_mode)
            mode_ms = (time.perf_counter() - _t0) * 1000
        # The model is selected after the agent, so switching agents cannot
        # reset it. Only issued when the requested model differs from the
        # session's current default, avoiding a redundant RTT.
        if model and model != self._current_model_id:
            _t0 = time.perf_counter()
            await self.set_model(session_id, model)
            model_ms = (time.perf_counter() - _t0) * 1000
        logger.debug(
            f"ACP new_session timing: open_session_ms={open_ms:.0f} "
            f"set_mode_ms={install_ms + mode_ms:.0f} set_model_ms={model_ms:.0f}"
        )
        return session_id

    def _wants_system_prompt_agent(
        self, system_prompt: str | None, desired_mode: str | None
    ) -> bool:
        """Decide whether a system prompt should go through an ephemeral agent.

        Args:
            system_prompt: The harness system prompt (may be empty).
            desired_mode: The per-call or configured mode (``KIRO_ACP_MODE``).

        Returns:
            ``True`` only with the ``agent`` channel, a non-empty prompt, and no
            configured persona (``KIRO_ACP_MODE`` / ``KIRO_ACP_AGENT``). A
            persona keeps its own agent config, so the prompt stays inline.
        """
        if not system_prompt or not system_prompt.strip():
            return False
        if self._system_prompt_channel != "agent":
            return False
        if desired_mode or self._agent:
            logger.debug(
                "Agent persona configured; sending the system prompt inline"
            )
            return False
        return True

    async def _install_system_prompt_agent(
        self, session_id: str, agent_name: str
    ) -> bool:
        """Select the ephemeral system-prompt agent for a session.

        Unlike :meth:`set_mode`, this reports failure (kiro-cli answers an
        unknown mode with ``Mode '<id>' not found``) so the caller can keep the
        prompt inline, and it leaves ``_current_mode_id`` alone: the agent is
        per-session and must not change the default for later sessions.

        Args:
            session_id: The new session.
            agent_name: The mode id written by :func:`write_agent`.

        Returns:
            ``True`` when kiro-cli accepted the mode.
        """
        try:
            await self._call(
                "session/set_mode", {"sessionId": session_id, "modeId": agent_name}
            )
        except ACPError as exc:
            logger.warning(
                f"Could not select the system-prompt agent for session "
                f"{session_id}: {exc}; sending the system prompt inline"
            )
            return False
        logger.debug(f"ACP session {session_id} uses system-prompt agent {agent_name}")
        return True

    async def _open_session(self, workdir: str, servers: list[dict]) -> dict:
        """Issue ``session/new`` with the bounded MCP timeout and fallback.

        Args:
            workdir: Absolute session working directory.
            servers: MCP servers to register.

        Returns:
            The ``session/new`` result (guaranteed to carry ``sessionId``).

        Raises:
            ACPError: If kiro-cli fails or returns no ``sessionId``.
        """
        params = {"cwd": workdir, "mcpServers": servers}
        if servers:
            logger.info(
                f"session/new registering {len(servers)} MCP server(s): "
                f"{[s.get('name') for s in servers if isinstance(s, dict)]}"
            )
            # A malformed/unreachable MCP server makes kiro-cli's session/new
            # block with no error; cap it so the request fails fast instead of
            # stalling for the full ACP_TIMEOUT.
            #
            # If that cap trips, do NOT fail the turn. With discovery or
            # KIRO_MCP_SERVERS enabled, a single slow MCP server would otherwise
            # make *every* request return 504 and the gateway unusable — a far worse
            # outcome than losing MCP tools for one turn. Retry once with no
            # MCP servers (the same fallback the start-up warm-up already uses)
            # and log loudly so the cause is visible.
            try:
                result = await self._call(
                    "session/new",
                    params,
                    timeout=self._mcp_init_timeout,
                    count_timeout=False,
                )
            except ACPError as exc:
                if exc.code != -32000 or "timed out" not in str(exc).lower():
                    raise
                names = [s.get("name") for s in servers if isinstance(s, dict)]
                logger.warning(
                    f"session/new timed out after {self._mcp_init_timeout}s while "
                    f"registering {len(servers)} MCP server(s) {names}; retrying "
                    "without MCP servers. This turn has no MCP tools. Fix or remove "
                    "the slow/unreachable server, or set MCP_DISCOVERY=off / lower "
                    "MCP_INIT_TIMEOUT."
                )
                result = await self._call(
                    "session/new", {"cwd": workdir, "mcpServers": []}
                )
        else:
            result = await self._call("session/new", params)
        if not isinstance(result, dict) or "sessionId" not in result:
            raise ACPError(-32603, f"session/new returned no sessionId: {result!r}")
        return result

    def _capture_available_models(self, session_result: dict) -> None:
        """
        Cache the model catalogue reported by ``session/new``.

        kiro-cli returns a ``models`` object on every ``session/new``::

            {"models": {"currentModelId": "...",
                        "availableModels": [{"modelId", "name", "description"}, ...]}}

        The list is normalised to ``{"id", "name", "description"}`` dicts and
        cached so ``GET /v1/models`` can advertise the live catalogue instead of
        a static fallback.

        Args:
            session_result: The raw ``session/new`` result dict.
        """
        models_info = session_result.get("models")
        if not isinstance(models_info, dict):
            return
        current = models_info.get("currentModelId")
        if isinstance(current, str) and current:
            self._current_model_id = current
        available = models_info.get("availableModels")
        if not isinstance(available, list):
            return
        normalised: list[dict] = []
        for entry in available:
            if not isinstance(entry, dict):
                continue
            model_id = entry.get("modelId")
            if not model_id:
                continue
            normalised.append({
                "id": str(model_id),
                "name": str(entry.get("name") or model_id),
                "description": str(entry.get("description") or ""),
            })
        if normalised:
            self._available_models = normalised

    async def set_model(self, session_id: str, model_id: str) -> None:
        """
        Select the model for an existing session via ``session/set_model``.

        kiro-cli accepts this request silently (it does not validate the id),
        so an unknown model simply leaves the session on its default model.
        Failures are logged and swallowed so a model-selection problem never
        breaks the completion itself.

        Args:
            session_id: The ACP session to configure.
            model_id: The model id requested by the caller (e.g.
                ``claude-sonnet-4.6``).
        """
        try:
            await self._call(
                "session/set_model",
                {"sessionId": session_id, "modelId": model_id},
            )
            logger.info(f"ACP session {session_id} model set to '{model_id}'")
        except ACPError as exc:
            logger.warning(
                f"session/set_model failed for '{model_id}': {exc}; "
                "session will use its default model"
            )

    def has_agent_prompt(self, session_id: str) -> bool:
        """Whether a live session carries its system prompt as an agent prompt.

        Args:
            session_id: The ACP session id.

        Returns:
            ``True`` when the harness system prompt was installed as the
            session's ephemeral agent prompt (not sent inline).
        """
        return session_id in self._agent_prompt_sessions

    @property
    def available_models(self) -> list[dict]:
        """Return the cached live model catalogue (``{"id","name","description"}``)."""
        return list(self._available_models)

    def _capture_available_modes(self, session_result: dict) -> None:
        """
        Cache the mode ("agent") catalogue reported by ``session/new``.

        kiro-cli returns a ``modes`` object on ``session/new``::

            {"modes": {"currentModeId": "kiro_default",
                       "availableModes": [{"id", "name", "description"}, ...]}}

        Each mode is an agent persona (``kiro_default``, ``code``,
        ``kiro_planner``, ``kiro_guide``, …). The list is normalised to
        ``{"id", "name", "description"}`` dicts and cached alongside the current
        mode id so the gateway can advertise/select the active agent.

        Args:
            session_result: The raw ``session/new`` result dict.
        """
        modes_info = session_result.get("modes")
        if not isinstance(modes_info, dict):
            return
        current = modes_info.get("currentModeId")
        if isinstance(current, str) and current:
            self._current_mode_id = current
        available = modes_info.get("availableModes")
        if not isinstance(available, list):
            return
        normalised: list[dict] = []
        for entry in available:
            if not isinstance(entry, dict):
                continue
            mode_id = entry.get("id")
            if not mode_id or is_ephemeral_agent(mode_id):
                # Another in-flight request's system-prompt agent: per-session,
                # never part of the advertised catalogue.
                continue
            normalised.append({
                "id": str(mode_id),
                "name": str(entry.get("name") or mode_id),
                "description": str(entry.get("description") or ""),
            })
        if normalised:
            self._available_modes = normalised

    async def set_mode(self, session_id: str, mode_id: str) -> None:
        """
        Select the mode ("agent") for a session via ``session/set_mode``.

        Mirrors :meth:`set_model`: failures are logged and swallowed so a
        mode-selection problem never breaks the completion itself (the session
        keeps its default mode). Verified against a live kiro-cli 2.12.0 probe:
        ``{"sessionId", "modeId"}`` → ``{}``; kiro-cli 2.28.0 answers an unknown
        mode with an ``Internal error`` / ``Mode '<id>' not found`` error.

        Args:
            session_id: The ACP session to configure.
            mode_id: The mode/agent id requested (e.g. ``kiro_planner``).
        """
        try:
            await self._call(
                "session/set_mode",
                {"sessionId": session_id, "modeId": mode_id},
            )
            self._current_mode_id = mode_id
            logger.info(f"ACP session {session_id} mode set to '{mode_id}'")
        except ACPError as exc:
            logger.warning(
                f"session/set_mode failed for '{mode_id}': {exc}; "
                "session will use its default mode"
            )

    @property
    def available_modes(self) -> list[dict]:
        """Return the cached live mode catalogue (``{"id","name","description"}``)."""
        return list(self._available_modes)

    @staticmethod
    def resolve_cwd(capabilities: Optional[GatewayCapabilities]) -> str:
        """Return the working directory :meth:`new_session` would use.

        Pure (no I/O beyond an ``isdir`` check): the first filesystem root when
        it is an existing directory, else the gateway process cwd.

        Args:
            capabilities: The gateway capabilities carrying filesystem roots.

        Returns:
            The absolute working directory.
        """
        return ACPClient._derive_cwd(capabilities)

    async def load_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: Optional[list[dict]] = None,
        *,
        model: Optional[str] = None,
        system_prompt: str | None = None,
    ) -> None:
        """Resume an existing kiro-cli session with ``session/load``.

        Used to continue a conversation whose session was created by an earlier
        kiro-cli process (before a crash restart or recycle). Verified against a
        live kiro-cli 3.11.1: a session loaded into a new process keeps its
        history. Per the ACP spec the agent may replay that history as
        ``session/update`` notifications while loading; they are dropped here
        and never reach any turn queue, audit record or client.

        Mirrors :meth:`new_session`: waits for a pending restart/recycle, counts
        towards ``ACP_RECYCLE_AFTER_SESSIONS`` (the load allocates session state
        in kiro-cli), re-selects the configured mode and the requested model,
        and re-installs the harness system prompt as an ephemeral agent when
        :meth:`new_session` would have done so. Because a resumed session must
        be exactly the conversation the caller expects, failing to re-install
        that agent raises instead of silently continuing without the prompt.

        Args:
            session_id: The session to resume.
            cwd: Absolute working directory (as used when it was created).
            mcp_servers: MCP servers to register; ``None`` uses the configured
                default (same semantics as :meth:`new_session`). With servers,
                the call is bounded by ``MCP_INIT_TIMEOUT``.
            model: Optional model to select after loading.
            system_prompt: Optional harness system prompt to re-install.

        Raises:
            ACPError: If kiro-cli rejects or times out the load, or the system
                prompt agent cannot be re-installed. The caller should fall
                back to a fresh session.
        """
        await self._await_ready()
        servers = self._mcp_servers if mcp_servers is None else mcp_servers
        desired_mode = self._mode
        agent_name: str | None = None
        agent_file: Path | None = None
        if self._wants_system_prompt_agent(system_prompt, desired_mode):
            try:
                agent_name, agent_file = write_agent(
                    str(system_prompt), self._agents_dir
                )
            except OSError as exc:
                raise ACPError(
                    -32603, f"could not write the system-prompt agent: {exc}"
                ) from exc
        params = {"sessionId": session_id, "cwd": cwd, "mcpServers": servers}
        timeout = float(self._mcp_init_timeout) if servers else 120.0
        self._loading_sessions.add(session_id)
        loaded = False
        try:
            t0 = time.perf_counter()
            self._opening_sessions += 1
            try:
                await self._call(
                    "session/load",
                    params,
                    timeout=timeout,
                    count_timeout=not servers,
                )
            finally:
                self._opening_sessions -= 1
            load_ms = (time.perf_counter() - t0) * 1000
            # The model/mode catalogue in a load result describes the loaded
            # session, not kiro-cli's defaults for new sessions, so it is
            # deliberately not captured here.
            self._note_session_opened(session_id, uses_mcp=bool(servers))
            if agent_name and not await self._install_system_prompt_agent(
                session_id, agent_name
            ):
                raise ACPError(
                    -32603,
                    "could not re-install the system-prompt agent on the "
                    "loaded session",
                )
            if agent_name:
                self._agent_prompt_sessions.add(session_id)
            loaded = True
        finally:
            if agent_file is not None:
                remove_agent(agent_file)
            if loaded:
                self._loading_sessions.discard(session_id)
            else:
                # Keep dropping a late history replay for the abandoned load
                # for a short grace period, then forget the id.
                self._forget_loading_later(session_id)
        if not agent_name and desired_mode:
            await self.set_mode(session_id, desired_mode)
        if model:
            await self.set_model(session_id, model)
        logger.info(
            f"ACP session {session_id} resumed with session/load "
            f"(load_ms={load_ms:.0f}, generation={self._generation})"
        )

    def _forget_loading_later(self, session_id: str) -> None:
        """Remove a failed load's id from ``_loading_sessions`` after a grace.

        Args:
            session_id: The session whose ``session/load`` failed.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loading_sessions.discard(session_id)
            return
        generation = self._generation

        def forget() -> None:
            # A restart already cleared the set; never touch a newer process's
            # (possibly reloading) state.
            if self._generation == generation:
                self._loading_sessions.discard(session_id)

        loop.call_later(self._FAILED_LOAD_GRACE, forget)

    @staticmethod
    def _derive_cwd(capabilities: Optional[GatewayCapabilities]) -> str:
        """Pick a working directory from filesystem roots or fall back to cwd."""
        if capabilities and capabilities.filesystem:
            first = capabilities.filesystem[0]
            path = None
            if isinstance(first, dict):
                path = first.get("path") or first.get("uri")
            else:
                path = getattr(first, "path", None) or getattr(first, "uri", None)
            if path:
                if path.startswith("file://"):
                    path = path[len("file://"):]
                if os.path.isdir(path):
                    return path
        return os.getcwd()

    # ------------------------------------------------------------------
    # Prompting
    # ------------------------------------------------------------------

    async def prompt(self, params: PromptParams) -> dict[str, Any]:
        """
        Run a non-streaming prompt and return an aggregated result dict.

        Internally consumes the same streaming pipeline as ``prompt_stream``
        and accumulates text / tool calls into a single response.

        Returns:
            {"content": str, "reasoning": str, "tool_calls": list[dict],
             "finish_reason": str, "usage": dict}
        """
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict] = []
        tool_by_id: dict[str, dict] = {}
        finish_reason = "stop"
        usage: dict[str, Any] = {}
        metadata: dict[str, Any] = {}
        truncated = False
        # Events received before a failure; attached to the raised ACPError as
        # ``events_seen`` so callers can tell "failed before doing anything"
        # (safe to retry) from "failed mid-turn" (tools may have run).
        events_seen = 0

        stream = self.prompt_stream(params)
        try:
            async for event in stream:
                etype = event.get("type")
                if etype == "error":
                    error = ACPError(
                        event.get("code", -32000),
                        event.get("message", "ACP prompt failed"),
                        event.get("data"),
                    )
                    error.events_seen = events_seen  # type: ignore[attr-defined]
                    raise error
                events_seen += 1
                if etype == "text":
                    content_parts.append(event.get("content", ""))
                elif etype == "thinking":
                    thinking_parts.append(event.get("content", ""))
                elif etype == "plan":
                    rendered = format_plan_text(
                        event.get("entries", []), event.get("description", "")
                    )
                    if rendered:
                        thinking_parts.append("\n" + rendered + "\n")
                elif etype == "tool_call":
                    tool_call = {
                        "id": event.get("id", ""),
                        "name": event.get("name", ""),
                        "kind": event.get("kind", ""),
                        "arguments": event.get("arguments", {}),
                        "content": event.get("content") or [],
                    }
                    tool_calls.append(tool_call)
                    if tool_call["id"]:
                        tool_by_id[tool_call["id"]] = tool_call
                elif etype == "tool_call_update":
                    # Attach diff/output to the matching tool call (for the
                    # non-streaming activity summary).
                    target = tool_by_id.get(event.get("id", ""))
                    if target is not None:
                        if event.get("output"):
                            target["output"] = event["output"]
                        if event.get("content") and not target.get("content"):
                            target["content"] = event["content"]
                elif etype == "done":
                    finish_reason = event.get("finish_reason", "stop")
                    usage = event.get("usage", {}) or {}
                    metadata = event.get("metadata", {}) or {}
                    truncated = bool(event.get("truncated_by_gateway"))
        except ACPError as exc:
            if not hasattr(exc, "events_seen"):
                # Raised by prompt_stream itself (e.g. the write failed).
                exc.events_seen = events_seen  # type: ignore[attr-defined]
            raise
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                # Run prompt_stream's cleanup (cancel/drain or release) now
                # rather than whenever the generator is garbage collected.
                await aclose()

        result: dict[str, Any] = {
            "content": "".join(content_parts),
            "reasoning": "".join(thinking_parts),
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": usage,
            "metadata": metadata,
        }
        if truncated:
            result["truncated_by_gateway"] = True
        return result

    async def prompt_stream(self, params: PromptParams) -> AsyncIterator[dict[str, Any]]:
        """
        Stream normalised events for a ``session/prompt`` turn.

        Yields dict events (see module docstring) as they arrive, terminating
        after the ``done`` (or ``error``) event.
        """
        session_id = params.session_id
        if not session_id:
            raise ACPError(-32602, "prompt_stream requires a session_id")

        self._tool_audit.begin(session_id)
        self._unprompted_sessions.pop(session_id, None)
        self._unprompted_mcp.discard(session_id)
        self._running_tools[session_id] = set()
        messages = params.messages
        if session_id in self._system_prompt_sessions:
            # The leading system prompt is already the session's agent prompt;
            # repeating it as a ``System:`` label would send it twice.
            self._system_prompt_sessions.discard(session_id)
            _, messages = split_leading_system(messages)
        prompt_blocks = self._build_prompt_blocks(messages)
        queue: Queue = Queue()
        self._event_queues[session_id] = queue

        req_id = str(uuid.uuid4())
        self._prompt_sessions[req_id] = session_id
        # Counted as active until _cleanup_prompt (directly or after a drain).
        self._active_prompt_ids.add(req_id)

        prompt_sent = False
        completed = False
        try:
            prompt_params: dict[str, Any] = {
                "sessionId": session_id,
                "prompt": prompt_blocks,
            }
            # ACP reserves ``_meta`` for implementation-specific extension data,
            # so forwarding sampling hints and client tool definitions there is
            # schema-safe (a strict agent will not reject them).
            meta: dict[str, Any] = {}
            gen_meta = self._generation_meta(params)
            if gen_meta:
                # kiro-cli 2.8.0 accepts but does not act on these — see
                # _generation_meta.
                meta["generationConfig"] = gen_meta
            tool_meta = self._tool_meta(params)
            if tool_meta:
                # Client-declared tools. Verified against a live kiro-cli 2.8.0
                # ACP probe: the agent does NOT honor client tools passed on
                # session/prompt (it exposes only its own built-in tools and any
                # MCP-server tools), so these are currently inert. They are
                # forwarded under _meta so they reach kiro-cli and take effect
                # automatically if a future version ingests them — see
                # _tool_meta and the README "Tool execution" section.
                meta["tools"] = tool_meta
            structured_meta = self._structured_output_meta(params)
            if structured_meta:
                # Structured-output controls (response_format / tool_choice).
                # Verified inert on kiro-cli 2.8.0 (no structured-output or
                # tool-choice capability advertised); forwarded under _meta so
                # they reach kiro-cli and take effect automatically if a future
                # version honors them — see _structured_output_meta and the
                # README "Structured outputs" section (issue #35).
                meta["structuredOutput"] = structured_meta
            if meta:
                prompt_params["_meta"] = meta
            await self._send(JsonRpcRequest(
                id=req_id,
                method="session/prompt",
                params=prompt_params,
            ))
            prompt_sent = True
            # Gateway-side enforcement of stop sequences / max_tokens (kiro-cli
            # honors neither over ACP — issue #32). No-op unless active.
            limiter = StreamLimiter(
                params.stop, params.max_tokens, params.enforce_max_tokens
            )
            loop = asyncio.get_running_loop()
            idle = self._idle_timeout if self._idle_timeout > 0 else None
            turn_deadline = (
                loop.time() + self._turn_timeout if self._turn_timeout > 0 else None
            )
            while True:
                # A kiro-cli tool run produces no wire traffic while it works
                # (a long build/test command); pause the idle watchdog while
                # one is in flight. The overall turn cap still applies.
                tools_running = bool(self._running_tools.get(session_id))
                event = await self._next_turn_event(
                    queue, None if tools_running else idle, turn_deadline
                )
                if event is None:
                    # Watchdog fired. Leave ``completed`` False so the finally
                    # block cancels the kiro-cli turn and drains late events.
                    if not tools_running and not self._turn_expired(idle, turn_deadline):
                        self._note_idle_timeout()
                    yield self._turn_timeout_event(session_id, idle, turn_deadline)
                    break
                etype = event.get("type")
                if etype == "_watchdog_wake":
                    # Internal wake-up (a rejected tool stopped pausing the
                    # idle watchdog); never surfaced to consumers.
                    continue

                if limiter.active and etype == "text":
                    emit, finish_reason = limiter.feed(event.get("content", ""))
                    if emit:
                        yield {"type": "text", "content": emit}
                    if finish_reason:
                        # A stop sequence or the token cap was hit: end the turn
                        # ourselves and let the finally-block cancel kiro-cli so
                        # it stops generating.
                        usage = self._session_usage.pop(session_id, {})
                        # ``truncated_by_gateway``: kiro-cli is cancelled and its
                        # session history no longer matches what the client
                        # saw, so the session must not be reused.
                        yield {"type": "done",
                               "finish_reason": finish_reason, "usage": usage,
                               "truncated_by_gateway": True}
                        break
                    continue

                if etype == "done":
                    self._note_turn_completed()
                if etype in ("done", "error"):
                    # Release any text held back for stop-sequence matching
                    # before the terminal event.
                    if limiter.active and etype == "done":
                        tail = limiter.flush()
                        if tail:
                            yield {"type": "text", "content": tail}
                    # The turn is over on kiro-cli's side; a consumer that
                    # stops right after this event needs no session/cancel.
                    completed = True
                    yield event
                    break

                yield event
        finally:
            # If the turn was started but the consumer stopped before a
            # terminal event — e.g. the client disconnected and the streaming
            # generator is being torn down (GeneratorExit / CancelledError) —
            # tell kiro-cli to abandon the turn. All requests multiplex over
            # one subprocess, so an abandoned long turn would otherwise block
            # every other request (head-of-line blocking). Fire-and-forget so
            # the notification is still dispatched even while this generator is
            # unwinding under cancellation.
            draining = False
            if prompt_sent and not completed:
                self._tool_audit.request_cancel(session_id)
                self._schedule_cancel(session_id)
                self._schedule_drain(session_id, req_id, queue)
                draining = True
            if not draining:
                self._cleanup_prompt(session_id, req_id, queue)

    @staticmethod
    async def _next_turn_event(
        queue: Queue, idle: float | None, turn_deadline: float | None
    ) -> dict[str, Any] | None:
        """Wait for the next turn event, bounded by the turn watchdogs.

        Args:
            queue: The turn's event queue.
            idle: Max seconds to wait for this event (``None`` = unbounded).
            turn_deadline: Loop-time deadline for the whole turn, or ``None``.

        Returns:
            The next event, or ``None`` when a watchdog expired.
        """
        wait = idle
        if turn_deadline is not None:
            remaining = turn_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return None
            wait = remaining if wait is None else min(wait, remaining)
        if wait is None:
            return await queue.get()
        try:
            return await asyncio.wait_for(queue.get(), timeout=wait)
        except TimeoutError:
            return None

    @staticmethod
    def _turn_expired(idle: float | None, turn_deadline: float | None) -> bool:
        """Whether a fired watchdog was the overall turn cap (not idleness).

        Args:
            idle: The idle timeout in effect (``None`` when disabled).
            turn_deadline: The turn deadline in loop time (``None`` when
                disabled).

        Returns:
            ``True`` for an ``ACP_TURN_TIMEOUT`` expiry (or when no idle
            timeout is active), ``False`` for an ``ACP_IDLE_TIMEOUT`` expiry.
        """
        if idle is None:
            return True
        return (
            turn_deadline is not None
            and asyncio.get_running_loop().time() >= turn_deadline - 1e-3
        )

    def _turn_timeout_event(
        self, session_id: str, idle: float | None, turn_deadline: float | None
    ) -> dict[str, Any]:
        """Build (and log) the error event for an expired turn watchdog.

        Args:
            session_id: The timed-out session.
            idle: The idle timeout in effect (``None`` when disabled).
            turn_deadline: The turn deadline in loop time (``None`` when
                disabled).

        Returns:
            An ``error`` event with code :data:`GATEWAY_TIMEOUT_CODE`.
        """
        if self._turn_expired(idle, turn_deadline):
            message = (
                f"kiro-cli turn timed out after {self._turn_timeout:g}s "
                "(ACP_TURN_TIMEOUT)"
            )
        else:
            message = (
                f"kiro-cli turn timed out: no activity for {idle:g}s "
                "(ACP_IDLE_TIMEOUT)"
            )
        logger.warning(f"{message}; cancelling session {session_id}")
        return {"type": "error", "message": message, "code": GATEWAY_TIMEOUT_CODE}

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    async def cancel(self, session_id: str) -> None:
        """Ask the agent to abandon the in-flight turn for a session.

        Sends the ACP ``session/cancel`` notification (client → agent, no id)
        with ``{"sessionId": ...}``. Verified against a live ``kiro-cli acp``
        probe: the agent stops the current turn and returns the pending
        ``session/prompt`` result with ``stopReason: "cancelled"``.

        This is best-effort and idempotent from the caller's perspective; a
        blank ``session_id`` is a no-op.

        Args:
            session_id: The ACP session whose current turn should be cancelled.
        """
        if not session_id:
            return
        await self._send_notification("session/cancel", {"sessionId": session_id})
        # DEBUG, not INFO: cancellation is an expected teardown step (the client
        # disconnected or the harness cancelled the turn before it finished), not
        # a business event — logging it at INFO is noisy for harnesses that
        # routinely abandon streams. See issue: log noise on session/cancel.
        logger.debug(f"ACP session/cancel sent for session {session_id}")

    async def _cancel_quietly(self, session_id: str) -> None:
        """Run :meth:`cancel`, swallowing transport errors.

        Cancellation happens during request teardown, where raising would be
        useless and could mask the original disconnect. Failures (closed stdin,
        no subprocess) are logged at WARNING and otherwise ignored.

        Args:
            session_id: The ACP session whose current turn should be cancelled.
        """
        try:
            await self.cancel(session_id)
        except (OSError, RuntimeError, ACPError) as exc:
            logger.warning(f"session/cancel failed for {session_id}: {exc}")

    def _schedule_cancel(self, session_id: str) -> None:
        """Fire-and-forget a ``session/cancel`` notification.

        Spawned as an independent, tracked task so the notification is written
        even when the calling streaming generator is being torn down by a
        client disconnect (the generator's ``finally`` cannot reliably ``await``
        under ``CancelledError``). The task keeps a reference in
        ``_cancel_tasks`` until it completes.

        Args:
            session_id: The ACP session whose current turn should be cancelled.
        """
        if not session_id:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (interpreter/loop teardown) — nothing to do.
            return
        task = loop.create_task(self._cancel_quietly(session_id))
        self._cancel_tasks.add(task)
        task.add_done_callback(self._cancel_tasks.discard)

    def _cleanup_prompt(
        self, session_id: str, req_id: str, queue: Queue | None = None
    ) -> None:
        """Release routing and usage state after a prompt is fully settled.

        Args:
            session_id: The prompted session.
            req_id: The ``session/prompt`` request id.
            queue: The turn's event queue. When given and a newer turn of the
                same (reused) session already installed its own queue, the
                per-session queue/usage/metadata state belongs to that turn
                and is left alone.
        """
        if self._prompt_sessions.get(req_id) == session_id:
            self._prompt_sessions.pop(req_id, None)
        self._active_prompt_ids.discard(req_id)
        current = self._event_queues.get(session_id)
        if queue is not None and current is not None and current is not queue:
            return
        self._event_queues.pop(session_id, None)
        self._session_usage.pop(session_id, None)
        self._session_metadata.pop(session_id, None)
        self._running_tools.pop(session_id, None)
        # A turn finished: a good moment for an opportunistic recycle.
        self._maybe_idle_recycle()

    def _schedule_drain(
        self,
        session_id: str,
        req_id: str,
        queue: Queue,
    ) -> None:
        """Drain late ACP events after a disconnected prompt is cancelled."""
        if session_id in self._draining_sessions:
            # An earlier drain owns this session's queue; just stop counting
            # this turn as active.
            self._active_prompt_ids.discard(req_id)
            if self._prompt_sessions.get(req_id) == session_id:
                self._prompt_sessions.pop(req_id, None)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._tool_audit.mark_drain_timeout(session_id)
            self._cleanup_prompt(session_id, req_id)
            return
        self._draining_sessions.add(session_id)
        task = loop.create_task(
            self._drain_after_cancel(session_id, req_id, queue)
        )
        self._drain_tasks.add(task)

        def _discard_drain(done: asyncio.Task) -> None:
            self._drain_tasks.discard(done)
            self._draining_sessions.discard(session_id)

        task.add_done_callback(_discard_drain)

    async def _drain_after_cancel(
        self,
        session_id: str,
        req_id: str,
        queue: Queue,
    ) -> None:
        """Wait briefly for late tool updates and the prompt terminal result.

        The HTTP consumer is gone, so this worker consumes the queue solely to
        preserve audit state. It never emits a response and never waits longer
        than ``ACP_TOOL_AUDIT_DRAIN_TIMEOUT``.
        """
        deadline = asyncio.get_running_loop().time() + self._tool_audit_drain_timeout
        try:
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    self._tool_audit.mark_drain_timeout(session_id)
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    self._tool_audit.mark_drain_timeout(session_id)
                    return
                if event.get("type") in ("done", "error"):
                    return
        finally:
            self._cleanup_prompt(session_id, req_id, queue)
            self._draining_sessions.discard(session_id)

    def get_tool_audit(self, session_id: str) -> dict[str, Any] | None:
        """Return the retained redacted audit record for an ACP session.

        This is intentionally an internal accessor; exposing records through a
        public endpoint would require an additional authentication and privacy
        policy because even redacted tool metadata can be sensitive.
        """
        return self._tool_audit.get(session_id)

    @staticmethod
    def _generation_meta(params: PromptParams) -> dict[str, Any]:
        """Translate sampling fields on ``PromptParams`` into an ACP ``_meta`` map.

        Only fields the caller actually set are included, using ACP-style
        camelCase keys.

        Note:
            Verified against a live ``kiro-cli`` 2.8.0 probe: the agent
            advertises no sampling capability and ignores these values
            (``maxTokens``, ``stopSequences``, ``temperature``, ``topP``,
            ``topK``) — output is identical with or without them. They are
            forwarded anyway so they reach kiro-cli and take effect with no
            gateway change if a future version honors them. The only
            per-request control kiro-cli currently honors is the model
            (``session/set_model``).

        Args:
            params: The prompt parameters carrying optional sampling settings.

        Returns:
            A dict of the set sampling params (camelCase keys), possibly empty.
        """
        candidates = {
            "temperature": params.temperature,
            "maxTokens": params.max_tokens,
            "topP": params.top_p,
            "topK": params.top_k,
            "stopSequences": params.stop,
        }
        return {key: value for key, value in candidates.items() if value is not None}

    @staticmethod
    def _tool_meta(params: PromptParams) -> list[dict]:
        """Translate client-declared tool definitions into an ACP ``_meta`` list.

        Each tool is rendered as ``{"name", "description", "inputSchema"}`` —
        the MCP/JSON-Schema tool shape — so the payload is ready for an agent
        that ingests client tools.

        Note:
            Verified against a live ``kiro-cli`` 2.8.0 ACP probe: the agent does
            **not** honor client-declared tools passed on ``session/prompt``
            (neither a top-level ``tools`` field nor ``_meta.tools``). It exposes
            only its own built-in tools plus any tools provided by **MCP servers**
            registered at ``session/new`` (``mcpServers``; the agent advertises
            ``mcpCapabilities.http: true``). In a probe the model replied that it
            had no client tool available. These definitions are forwarded under
            ``_meta`` anyway so they reach kiro-cli and take effect with no
            gateway change if a future version ingests them — and so the wire
            request faithfully carries the caller's intent. True client-side
            function calling requires the MCP-bridge path (see the README
            "Tool execution & permissions" section).

        Args:
            params: The prompt parameters carrying optional ``tools``.

        Returns:
            A list of tool dicts (``name``/``description``/``inputSchema``);
            empty when the caller declared no tools.
        """
        tools = getattr(params, "tools", None)
        if not tools:
            return []
        rendered: list[dict] = []
        for tool in tools:
            if hasattr(tool, "model_dump"):
                tool = tool.model_dump()
            if not isinstance(tool, dict):
                continue
            name = tool.get("name")
            if not name:
                continue
            rendered_tool = {
                "name": name,
                "description": tool.get("description") or "",
                "inputSchema": tool.get("input_schema") or tool.get("inputSchema") or {},
            }
            # Preserve OpenAI "strict" tool schemas (structured tool outputs).
            # Inert on kiro-cli today (client tools are not honored over ACP),
            # but forwarded so the wire request faithfully carries the caller's
            # intent and a future kiro-cli can act on it (issue #35).
            strict = tool.get("strict")
            if strict is not None:
                rendered_tool["strict"] = strict
            rendered.append(rendered_tool)
        return rendered

    @staticmethod
    def _structured_output_meta(params: PromptParams) -> dict[str, Any]:
        """Translate structured-output controls into an ACP ``_meta`` map.

        Collects the response-format / tool-choice controls a caller set into a
        single camelCase map suitable for the ``_meta.structuredOutput``
        extension. Only fields the caller actually set are included.

        Note:
            kiro-cli (ACP) does **not** honor structured-output controls today:
            it advertises no JSON-mode / json-schema / tool-choice capability,
            so ``response_format`` (OpenAI JSON mode or ``json_schema`` /
            Responses ``text.format``) and ``tool_choice``
            (``auto``/``none``/``required``/``any`` or a named-tool object) are
            inert. They are forwarded under the schema-safe ``_meta`` extension
            so they reach kiro-cli and take effect automatically if a future
            version honors them, and so the wire request faithfully carries the
            caller's intent. OpenAI strict tool schemas are carried per-tool by
            :meth:`_tool_meta` (the ``strict`` flag). See issue #35 and the
            README "Structured outputs" section.

        Args:
            params: The prompt parameters carrying optional ``response_format``
                / ``tool_choice``.

        Returns:
            A dict with ``responseFormat`` and/or ``toolChoice`` for the fields
            the caller set; empty when neither is present.
        """
        meta: dict[str, Any] = {}
        if params.response_format is not None:
            meta["responseFormat"] = params.response_format
        if params.tool_choice is not None:
            meta["toolChoice"] = params.tool_choice
        return meta

    @staticmethod
    def _build_prompt_blocks(messages: list) -> list[dict]:
        """
        Render a conversation into ACP ``session/prompt`` content blocks.

        **Why a labelled transcript (issue #43).** ACP's ``session/prompt.prompt``
        is a list of **role-less** content blocks (the protocol's ContentBlock
        has no per-message ``role`` field — only ``text``/``image``/… kinds), and
        ACP keeps multi-turn state *server-side* across successive prompts within
        one session. The gateway, however, is **stateless**: it opens a fresh
        session per request and must carry the entire conversation in a single
        ``session/prompt``. There is therefore no protocol channel for
        structured, role-tagged turns — so the faithful maximum is a single text
        block whose turns are delimited by stable ``Role:`` labels
        (``System:`` / ``Developer:`` / ``User:`` / ``Assistant:``), in order,
        separated by blank lines. Prior tool turns are preserved as
        ``[tool_use id=… name=…]`` / ``[tool_result id=…]`` markers emitted by the
        shims, so tool-heavy histories stay legible rather than being dropped.

        A lone user message is sent verbatim (no label) — the common single-turn
        case is unchanged. Multiple text blocks (one per turn) were considered
        but rejected: ACP attaches no role to a block, so splitting gains no
        structural fidelity while risking ambiguous boundaries if an agent
        concatenates blocks without a separator. The labelled, blank-line-
        delimited single block keeps boundaries explicit and stable.

        **Images (issue #33).** kiro-cli advertises ``promptCapabilities.image``
        (verified against a live 2.10.0 probe), so image attachments — carried
        as ``{"type": "image", …}`` entries inside a message's structured
        content — are emitted as their own ACP image content blocks **after** the
        text transcript, with an inline ``[image]`` marker left in the turn's
        text to mark where each appeared. The result is a mixed prompt array
        ``[{text transcript}, {image}, …]`` (documents/audio are already reduced
        to text by the shims; only images travel as binary blocks).
        """
        label = {
            "user": "User",
            "assistant": "Assistant",
            "system": "System",
            "developer": "Developer",
        }
        parts: list[tuple[str, str]] = []
        image_blocks: list[dict] = []
        for m in messages:
            role = getattr(m, "role", None) if not isinstance(m, dict) else m.get("role")
            content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
            text, images = ACPClient._split_content(content)
            # Leave an inline marker per image so the (role-less) transcript
            # still references where each attachment occurred, then carry the
            # image as a real ACP block appended after the text.
            for img in images:
                text = (text + "\n[image]") if text else "[image]"
                image_blocks.append(img)
            parts.append((role or "user", text))

        blocks: list[dict] = []
        if not parts:
            text_block_text = ""
        elif len(parts) == 1 and parts[0][0] == "user":
            text_block_text = parts[0][1]
        else:
            text_block_text = "\n\n".join(
                f"{label.get(r, 'User')}: {c}" for r, c in parts
            )

        if text_block_text or not image_blocks:
            blocks.append({"type": "text", "text": text_block_text})
        blocks.extend(image_blocks)
        return blocks or [{"type": "text", "text": ""}]

    @staticmethod
    def _split_content(content: Any) -> tuple[str, list[dict]]:
        """Split message content into (flattened text, image content blocks).

        Text and any non-image parts are flattened to a single string (as
        :meth:`_flatten_content`), while ``image`` parts are extracted as ACP
        image wire blocks (``{"type": "image", "mimeType", "data"}``) so the
        prompt builder can forward them. Plain-string content yields no images.

        Args:
            content: A message's content (``str`` or list of normalised blocks).

        Returns:
            A ``(text, images)`` tuple.
        """
        if content is None:
            return "", []
        if isinstance(content, str):
            return content, []
        if isinstance(content, list):
            chunks: list[str] = []
            images: list[dict] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "image" and part.get("data"):
                        images.append({
                            "type": "image",
                            "mimeType": part.get("mimeType") or part.get("mime_type") or "image/png",
                            "data": part["data"],
                        })
                    else:
                        chunks.append(str(part.get("text") or part.get("content") or ""))
                else:
                    chunks.append(str(part))
            return "\n".join(c for c in chunks if c), images
        return str(content), []

    @staticmethod
    def _flatten_content(content: Any) -> str:
        """Flatten str | list[content_part] into plain text (images dropped)."""
        text, _ = ACPClient._split_content(content)
        return text

    # ------------------------------------------------------------------
    # Internal: JSON-RPC plumbing
    # ------------------------------------------------------------------

    async def _call(
        self,
        method: str,
        params: dict,
        timeout: float = 120.0,
        *,
        count_timeout: bool = True,
    ) -> Any:
        """Send a request and await its response (used for init / session/new).

        Args:
            method: JSON-RPC method name.
            params: Method parameters.
            timeout: Seconds to await the response.
            count_timeout: Whether a timeout counts toward the consecutive-timeout
                wedge recycle (``ACP_IDLE_RECYCLE_AFTER``). ``False`` for calls
                bounded by the short ``MCP_INIT_TIMEOUT`` (a slow MCP server is
                not a wedged kiro-cli).
        """
        req_id = str(uuid.uuid4())
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = future
        try:
            await self._send(JsonRpcRequest(id=req_id, method=method, params=params))
        except BaseException:
            self._pending.pop(req_id, None)
            raise
        try:
            response: JsonRpcResponse = await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            if method != "initialize" and count_timeout:
                # A kiro-cli that stops answering requests is as wedged as one
                # that stops streaming a turn (ACP_IDLE_RECYCLE_AFTER).
                self._note_idle_timeout(source=method)
            raise ACPError(-32000, f"ACP {method} timed out after {timeout}s")
        finally:
            # Success (already popped by the reader), timeout or cancellation:
            # never leave the future behind.
            self._pending.pop(req_id, None)
        if response.error:
            raise ACPError(response.error.code, response.error.message, response.error.data)
        # Deliberately NOT resetting _consecutive_idle_timeouts here: every new
        # request answers session/new quickly, so a reset on any answered call
        # would stop a process whose turns keep stalling from ever reaching
        # ACP_IDLE_RECYCLE_AFTER. Only a naturally completed turn resets it.
        return response.result

    async def _send(self, req: JsonRpcRequest) -> None:
        await self._write_line(req.model_dump_json())

    async def _send_notification(self, method: str, params: dict) -> None:
        """Write a JSON-RPC 2.0 notification (a request with no ``id``).

        Notifications expect no response, per the JSON-RPC spec, and are how
        ACP delivers ``session/cancel``.

        Args:
            method: The JSON-RPC method name (e.g. ``session/cancel``).
            params: The method parameters.
        """
        await self._write_line(json.dumps({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))

    async def _write_line(self, line: str) -> None:
        """Write one JSON-RPC line to kiro-cli's stdin.

        Args:
            line: The serialised message (without trailing newline).

        Raises:
            ACPError: ``-32000`` when there is no live kiro-cli process (never
                started, exited, or stdin closing) or the pipe is broken —
                instead of silently dropping the write and leaving the caller
                to hang until a timeout.
        """
        async with self._write_lock:
            proc = self._proc
            stdin = proc.stdin if proc is not None else None
            if (
                proc is None
                or proc.returncode is not None
                or self._proc_eof
                or stdin is None
                or stdin.is_closing()
            ):
                raise ACPError(-32000, "kiro-cli is not running")
            try:
                stdin.write((line + "\n").encode())
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise ACPError(-32000, f"kiro-cli is not running ({exc})") from exc

    async def _read_loop(self, proc: Any = None) -> None:
        """Read JSON-RPC messages from stdout and dispatch them.

        Args:
            proc: The process to read from (defaults to the current one). A
                reader is bound to one process so EOF from a replaced process
                never affects its successor.
        """
        proc = proc or self._proc
        assert proc and proc.stdout
        while True:
            try:
                raw = await proc.stdout.readline()
                if not raw:
                    logger.warning("kiro-cli stdout closed")
                    self._on_process_exit(proc)
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                logger.debug(f"kiro-cli stdout: {line[:500]}")
                self._dispatch(line)
            except asyncio.CancelledError:
                break
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                logger.error(f"ACP read_loop parse error: {exc}")
            except OSError as exc:
                logger.error(f"ACP read_loop transport error: {exc!r}")
                self._on_process_exit(proc)
                break

    async def _stderr_loop(self, proc: Any = None) -> None:
        """Drain stderr and log it at DEBUG level.

        Args:
            proc: The process to read from (defaults to the current one).
        """
        proc = proc or self._proc
        assert proc and proc.stderr
        while True:
            try:
                raw = await proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    logger.debug(f"kiro-cli stderr: {line}")
            except asyncio.CancelledError:
                break
            except (UnicodeDecodeError, ValueError) as exc:
                logger.error(f"ACP stderr_loop error: {exc}")
            except OSError as exc:
                logger.debug(f"ACP stderr_loop closed: {exc!r}")
                break

    def _fail_all(self, message: str) -> None:
        """Propagate a fatal error to every pending future and active queue."""
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(ACPError(-32000, message))
        self._pending.clear()
        for queue in list(self._event_queues.values()):
            queue.put_nowait({"type": "error", "message": message, "code": -32000})

    def _dispatch(self, line: str) -> None:
        """Route a single JSON-RPC line to the right handler."""
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            logger.warning(f"ACP: unparseable line: {line[:200]}")
            return

        method = msg.get("method")
        has_id = msg.get("id") is not None

        if method and has_id:
            # Agent -> gateway request (e.g. session/request_permission).
            task = asyncio.create_task(self._handle_agent_request_safely(msg))
            self._agent_request_tasks.add(task)
            task.add_done_callback(self._agent_request_tasks.discard)
            return
        if method:
            # Notification (no id) such as session/update.
            self._handle_notification(msg)
            return

        # Response to one of our outstanding requests.
        msg_id = str(msg.get("id", ""))
        future = self._pending.pop(msg_id, None)
        if future and not future.done():
            future.set_result(JsonRpcResponse(**msg))
            return
        # Otherwise it may be the terminal result of a streaming prompt.
        self._finish_prompt(msg_id, msg)

    def _finish_prompt(self, req_id: str, msg: dict) -> None:
        """Translate a session/prompt response into a terminal queue event."""
        session_id = self._prompt_sessions.get(req_id)
        if not session_id:
            return
        queue = self._event_queues.get(session_id)
        if msg.get("error"):
            err = msg["error"]
            self._tool_audit.record_terminal(
                session_id, reason="error", error=True
            )
            self._session_usage.pop(session_id, None)
            self._session_metadata.pop(session_id, None)
            if queue:
                queue.put_nowait({
                    "type": "error",
                    "message": err.get("message", "ACP prompt error"),
                    "code": err.get("code"),
                    "data": err.get("data"),
                })
            return
        result = msg.get("result") or {}
        stop_reason = (
            result.get("stopReason", "end_turn")
            if isinstance(result, dict) else "end_turn"
        )
        usage = self._find_usage(result)
        # Merge anything captured from session/update notifications (result
        # wins per key when both are present).
        captured = self._session_usage.pop(session_id, {})
        if captured:
            usage = {**captured, **usage}
        done_event: dict[str, Any] = {
            "type": "done",
            "finish_reason": _STOP_REASON_MAP.get(stop_reason, "stop"),
            "usage": usage,
        }
        # Attach any captured kiro-cli usage/cost/context metadata additively
        # (credits, context %, turn duration, v3 token breakdown). Empty on
        # builds that report none, so the event shape is unchanged then.
        metadata = self._session_metadata.pop(session_id, {})
        if metadata:
            done_event["metadata"] = metadata
        self._tool_audit.record_terminal(session_id, reason=str(stop_reason))
        if queue:
            queue.put_nowait(done_event)

    @staticmethod
    def _normalize_usage_keys(usage: Any) -> dict:
        """Normalise a usage dict to ``{input,output,total}_tokens`` int keys.

        Accepts both ``snake_case`` and ``camelCase`` variants (and the OpenAI
        ``prompt``/``completion`` spellings) so usage reported in any common
        shape is surfaced verbatim. Cache-token counts
        (``cache_creation_input_tokens`` / ``cache_read_input_tokens``) are
        surfaced too when present — prompt caching is not part of the ACP path
        today, but this is forward-compatible if a future kiro-cli reports them.

        Args:
            usage: A candidate usage mapping (or anything; non-dicts yield ``{}``).

        Returns:
            A dict with any of ``input_tokens`` / ``output_tokens`` /
            ``total_tokens`` / ``cache_creation_input_tokens`` /
            ``cache_read_input_tokens`` that were present and parseable as ints.
        """
        if not isinstance(usage, dict):
            return {}

        def _pick(*keys: str) -> Optional[int]:
            for key in keys:
                value = usage.get(key)
                if value is not None:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        return None
            return None

        normalised: dict[str, int] = {}
        input_tokens = _pick("input_tokens", "inputTokens", "promptTokens", "prompt_tokens")
        output_tokens = _pick("output_tokens", "outputTokens", "completionTokens", "completion_tokens")
        total_tokens = _pick("total_tokens", "totalTokens")
        cache_creation = _pick(
            "cache_creation_input_tokens", "cacheCreationInputTokens",
            "cache_creation_tokens", "cacheCreationTokens",
        )
        cache_read = _pick(
            "cache_read_input_tokens", "cacheReadInputTokens",
            "cache_read_tokens", "cacheReadTokens",
            "cached_tokens", "cachedTokens",
        )
        if input_tokens is not None:
            normalised["input_tokens"] = input_tokens
        if output_tokens is not None:
            normalised["output_tokens"] = output_tokens
        if total_tokens is not None:
            normalised["total_tokens"] = total_tokens
        if cache_creation is not None:
            normalised["cache_creation_input_tokens"] = cache_creation
        if cache_read is not None:
            normalised["cache_read_input_tokens"] = cache_read
        return normalised

    @staticmethod
    def _find_usage(obj: Any) -> dict:
        """Locate and normalise token usage in an ACP payload.

        Looks for a ``usage`` object at the top level and, failing that, under
        the ACP ``_meta`` extension field.

        Args:
            obj: An ACP result or notification-params object.

        Returns:
            The normalised usage dict, or empty when none is present.
        """
        if not isinstance(obj, dict):
            return {}
        norm = ACPClient._normalize_usage_keys(obj.get("usage"))
        if norm:
            return norm
        meta = obj.get("_meta")
        if isinstance(meta, dict):
            return ACPClient._normalize_usage_keys(meta.get("usage"))
        return {}

    @staticmethod
    def _extract_usage(result: Any) -> dict:
        """Normalise any token usage reported on a ``session/prompt`` result.

        kiro-cli 2.x returns only ``{stopReason}`` (no usage), so this usually
        yields an empty dict and the shims fall back to a tokenizer estimate.
        It is forward-compatible: if a future kiro-cli reports usage — at the
        top level or under ``_meta`` — the counts are surfaced verbatim.

        Args:
            result: The raw ``session/prompt`` result object.

        Returns:
            A dict with any reported ``input_tokens`` / ``output_tokens`` /
            ``total_tokens``; empty when none are present.
        """
        return ACPClient._find_usage(result)

    @staticmethod
    def _parse_kiro_metadata(obj: Any) -> dict:
        """Extract kiro-cli usage/cost/context metadata from a notification.

        Handles two shapes seen on a live kiro-cli 2.12.0 probe:

        * **v2** ``_kiro.dev/metadata`` params — ``contextUsagePercentage``
          (context-window fill %), ``meteringUsage`` (a list of
          ``{value, unit}`` cost entries; the credit-unit values are summed),
          and ``turnDurationMs`` (turn latency).
        * **v3** ``session_info_update`` — ``contextUsage`` (top level or under
          ``_meta.kiro``) carrying ``usagePercentage`` and a ``breakdown`` of
          per-category token counts.

        These are surfaced additively (never mixed into the native token
        counts): v2 ``meteringUsage`` is *credits*, not tokens, and the v3
        breakdown is cumulative context composition rather than per-turn
        input/output. Only keys actually present are returned; never raises.

        Args:
            obj: A notification ``params`` or ``update`` object.

        Returns:
            A normalised metadata dict (possibly empty).
        """
        if not isinstance(obj, dict):
            return {}
        meta: dict[str, Any] = {}

        # v2 — context-window fill percentage.
        pct = obj.get("contextUsagePercentage")
        if isinstance(pct, (int, float)) and not isinstance(pct, bool):
            meta["context_usage_percentage"] = float(pct)

        # v2 — turn latency.
        dur = obj.get("turnDurationMs")
        if isinstance(dur, (int, float)) and not isinstance(dur, bool):
            meta["turn_duration_ms"] = int(dur)

        # v2 — metering cost (sum credit-unit entries).
        metering = obj.get("meteringUsage")
        if isinstance(metering, list):
            credits = 0.0
            found = False
            for item in metering:
                if not isinstance(item, dict):
                    continue
                value = item.get("value")
                unit = str(item.get("unit") or "").lower()
                if isinstance(value, (int, float)) and not isinstance(value, bool) and unit == "credit":
                    credits += float(value)
                    found = True
            if found:
                meta["credits"] = credits

        # v3 — contextUsage (top level or under _meta.kiro).
        ctx = obj.get("contextUsage")
        if not isinstance(ctx, dict):
            outer_meta = obj.get("_meta")
            if isinstance(outer_meta, dict):
                kiro = outer_meta.get("kiro")
                if isinstance(kiro, dict):
                    ctx = kiro.get("contextUsage")
        if isinstance(ctx, dict):
            upct = ctx.get("usagePercentage")
            if (
                isinstance(upct, (int, float)) and not isinstance(upct, bool)
                and "context_usage_percentage" not in meta
            ):
                meta["context_usage_percentage"] = float(upct)
            breakdown = ctx.get("breakdown")
            if isinstance(breakdown, dict):
                categories: dict[str, int] = {}
                total = 0
                for name, entry in breakdown.items():
                    if not isinstance(entry, dict):
                        continue
                    tokens = entry.get("tokens")
                    if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
                        categories[str(name)] = int(tokens)
                        total += int(tokens)
                if categories:
                    meta["context_tokens"] = total
                    meta["context_breakdown"] = categories

        return meta

    def _handle_notification(self, msg: dict) -> None:
        """Translate ``session/update`` notifications into gateway events."""
        method = msg.get("method", "")
        params = msg.get("params", {})

        if method == "_kiro.dev/metadata":
            # v2 usage/cost/context metadata (credits, context %, turn latency).
            # Not part of the OpenAI/Anthropic surface as token counts — captured
            # separately and surfaced additively on the terminal "done" event.
            meta_sid = params.get("sessionId", "") if isinstance(params, dict) else ""
            if meta_sid and meta_sid not in self._loading_sessions:
                parsed = self._parse_kiro_metadata(params)
                if parsed:
                    self._session_metadata.setdefault(meta_sid, {}).update(parsed)
            return

        if method != "session/update":
            # Other _kiro.dev/* / _kiro/* notifications, commands, etc. are not
            # part of the OpenAI/Anthropic surface — ignore them.
            logger.debug(f"ACP notification ignored: {method}")
            return

        session_id = params.get("sessionId", "")
        if session_id and session_id in self._loading_sessions:
            # History replayed by session/load: never queued, audited or
            # surfaced (the client already has this history).
            return
        update = params.get("update", {})
        kind = update.get("sessionUpdate")

        # Audit independently of the HTTP response queue. A disconnected
        # consumer may have removed that queue, but the ACP reader can still
        # observe a late tool update during the bounded drain window.
        if session_id and kind == "tool_call":
            self._tool_audit.record_tool_call(
                session_id,
                str(update.get("toolCallId") or "unknown-tool"),
                name=str(update.get("title") or update.get("kind") or "tool"),
                kind=str(update.get("kind") or ""),
                arguments=update.get("rawInput") or {},
                content=update.get("content") or [],
            )
        elif session_id and kind == "tool_call_update":
            self._tool_audit.record_tool_update(
                session_id,
                str(update.get("toolCallId") or "unknown-tool"),
                status=str(update.get("status") or ""),
                output=self._extract_tool_output(update.get("rawOutput")),
                content=update.get("content") or [],
            )

        queue = self._event_queues.get(session_id)
        if not queue:
            return

        if kind in ("tool_call", "tool_call_update") and not self._is_plan_tool(update):
            self._track_tool_run(session_id, update, kind)

        # kiro-cli may attach token usage to an update or its params/_meta
        # (this is the same data its interactive /usage view shows). Capture it
        # so the terminal "done" event can surface real counts instead of an
        # estimate. Usually absent on kiro-cli 2.x; harmless when so.
        captured = self._find_usage(update) or self._find_usage(params)
        if captured:
            self._session_usage.setdefault(session_id, {}).update(captured)

        # Capture usage/cost/context metadata carried on an update (v3
        # session_info_update contextUsage, or any _kiro metadata riding a
        # session/update). Additive; empty on kiro-cli builds that omit it.
        meta = self._parse_kiro_metadata(update) or self._parse_kiro_metadata(params)
        if meta:
            self._session_metadata.setdefault(session_id, {}).update(meta)

        if kind == "agent_message_chunk":
            text = self._extract_text(update.get("content"))
            if text:
                queue.put_nowait({"type": "text", "content": text})
        elif kind == "agent_thought_chunk":
            text = self._extract_text(update.get("content"))
            if text:
                queue.put_nowait({"type": "thinking", "content": text})
        elif kind == "tool_call":
            if self._is_plan_tool(update):
                # kiro-cli's task list arrives as its built-in todo tool. Surface
                # it as a dedicated `plan` event rather than a client-executable
                # tool call. A bookkeeping call with no entries (e.g. "complete")
                # is dropped.
                entries, description = self._plan_entries(update)
                if entries:
                    queue.put_nowait({
                        "type": "plan",
                        "entries": entries,
                        "description": description,
                    })
            else:
                queue.put_nowait({
                    "type": "tool_call",
                    "id": update.get("toolCallId", str(uuid.uuid4())),
                    "name": update.get("title") or update.get("kind") or "tool",
                    "kind": update.get("kind") or "",
                    "arguments": update.get("rawInput", {}) or {},
                    "content": update.get("content") or [],
                })
        elif kind == "tool_call_update":
            # Surface diffs (file edits) and command output (shell/execute) for
            # the activity view. Plan-tool updates are handled at tool_call time.
            if not self._is_plan_tool(update):
                queue.put_nowait({
                    "type": "tool_call_update",
                    "id": update.get("toolCallId", str(uuid.uuid4())),
                    "name": update.get("title") or update.get("kind") or "tool",
                    "kind": update.get("kind") or "",
                    "status": update.get("status") or "",
                    "output": self._extract_tool_output(update.get("rawOutput")),
                    "content": update.get("content") or [],
                })
        # available_commands_update and other kinds: not surfaced.

    def _track_tool_run(self, session_id: str, update: dict, kind: str) -> None:
        """Track running kiro-cli tool calls of a turn (idle-watchdog pause).

        A ``tool_call`` starts a run unless it already carries a terminal
        status; a ``tool_call_update`` with a terminal status ends it.

        Args:
            session_id: The prompted session.
            update: The ``session/update`` ``update`` object.
            kind: ``"tool_call"`` or ``"tool_call_update"``.
        """
        running = self._running_tools.get(session_id)
        if running is None:
            return
        tool_id = str(update.get("toolCallId") or "")
        if not tool_id:
            return
        status = str(update.get("status") or "").lower()
        if status in self._TOOL_TERMINAL_STATUSES:
            running.discard(tool_id)
        elif kind == "tool_call":
            running.add(tool_id)

    @staticmethod
    def _extract_text(content: Any) -> str:
        """Extract text from a session/update content object."""
        if isinstance(content, dict):
            return content.get("text", "")
        if isinstance(content, str):
            return content
        return ""

    @staticmethod
    def _is_plan_tool(update: dict) -> bool:
        """Whether a tool_call update is kiro-cli's built-in task-list (todo) tool.

        kiro-cli has no standard ACP ``plan`` update; its task list comes through
        the ``todo_list`` tool, whose ``rawInput`` carries ``tasks`` /
        ``task_list_description`` (create/add) or ``completed_task_ids``
        (complete). These keys are todo-specific (the file-edit tool uses
        ``path``/``content``), so they are a safe discriminator.

        Args:
            update: The ``session/update`` ``update`` object for a tool call.

        Returns:
            ``True`` when the call is the task-list tool.
        """
        raw_in = update.get("rawInput")
        if isinstance(raw_in, dict) and any(
            key in raw_in for key in ("tasks", "task_list_description", "completed_task_ids")
        ):
            return True
        return "task list" in str(update.get("title") or "").lower()

    @staticmethod
    def _plan_entries(update: dict) -> tuple[list[dict], str]:
        """Extract normalised plan entries + description from a todo tool call.

        Args:
            update: The ``session/update`` ``update`` object for a plan tool call.

        Returns:
            ``(entries, description)`` where each entry is
            ``{"content": str, "status": "pending"|"in_progress"|"completed"}``.
            ``entries`` is empty for a bookkeeping call (e.g. "complete") that
            carries no task list.
        """
        raw_in = update.get("rawInput")
        entries: list[dict] = []
        description = ""
        if isinstance(raw_in, dict):
            description = str(raw_in.get("task_list_description") or "")
            tasks = raw_in.get("tasks")
            if isinstance(tasks, list):
                for task in tasks:
                    if not isinstance(task, dict):
                        continue
                    content = task.get("task_description") or task.get("content") or ""
                    if not content:
                        continue
                    status = "completed" if task.get("completed") else "pending"
                    entries.append({"content": str(content), "status": status})
        return entries, description

    @staticmethod
    def _extract_tool_output(raw_output: Any) -> str:
        """Extract printable text from a tool call's ``rawOutput``.

        kiro-cli returns ``rawOutput`` as ``{"items": [{"Text": "..."}, {"Json": …}]}``.
        This concatenates the text items (and JSON-encodes structured items) into
        a plain string for the activity/reasoning view.

        Args:
            raw_output: The ``rawOutput`` object from a ``tool_call_update``.

        Returns:
            The concatenated output text, or ``""`` when there is none.
        """
        if not isinstance(raw_output, dict):
            return ""
        items = raw_output.get("items")
        if not isinstance(items, list):
            return ""
        parts: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("Text") is not None:
                parts.append(str(item["Text"]))
            elif "Json" in item:
                summary = _summarize_json_output(item["Json"])
                if summary:
                    parts.append(summary)
        return "\n".join(p for p in parts if p)[:8000]

    # ------------------------------------------------------------------
    # Agent -> gateway requests
    # ------------------------------------------------------------------

    async def _handle_agent_request_safely(self, msg: dict) -> None:
        """Run :meth:`_handle_agent_request`, logging transport failures.

        The response write can fail if kiro-cli exits mid-request; that must
        not surface as an unretrieved task exception.

        Args:
            msg: The agent's JSON-RPC request.
        """
        try:
            await self._handle_agent_request(msg)
        except (ACPError, OSError) as exc:
            logger.warning(
                f"Could not answer kiro-cli request {msg.get('method')!r}: {exc}"
            )

    async def _handle_agent_request(self, msg: dict) -> None:
        """Respond to a request the agent sends back to the gateway."""
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params", {})

        if method == "session/request_permission":
            tool_call = params.get("toolCall", {})
            if not isinstance(tool_call, dict):
                tool_call = {}
            session_id = str(params.get("sessionId") or "")
            tool_id = str(
                tool_call.get("toolCallId")
                or tool_call.get("id")
                or req_id
                or "unknown-tool"
            )
            if session_id:
                self._tool_audit.record_permission_request(
                    session_id,
                    tool_id,
                    name=str(tool_call.get("title") or tool_call.get("kind") or "tool"),
                    kind=str(tool_call.get("kind") or ""),
                    arguments=tool_call.get("rawInput") or {},
                )
            option_id = self._select_permission_option(
                params.get("options", []), params
            )
            option_text = str(option_id).lower()
            allowed = self._permission_option_allowed(
                params.get("options", []), option_text
            )
            if session_id:
                self._tool_audit.record_permission_result(
                    session_id,
                    tool_id,
                    allowed=allowed,
                    option_id=str(option_id),
                )
                if not allowed:
                    # A rejected tool may never get a terminal tool_call_update;
                    # stop it from pausing the idle watchdog forever.
                    running = self._running_tools.get(session_id)
                    if running is not None and tool_id in running:
                        running.discard(tool_id)
                        if not running:
                            # The turn loop may already be parked on an
                            # unbounded wait (watchdog was paused); wake it so
                            # it re-arms the idle timeout.
                            queue = self._event_queues.get(session_id)
                            if queue is not None:
                                queue.put_nowait({"type": "_watchdog_wake"})
            await self._respond(req_id, {"outcome": {"outcome": "selected", "optionId": option_id}})
            return

        # We advertise no fs/terminal capabilities, so kiro-cli should never
        # ask us to perform them. If it does, decline cleanly.
        await self._respond_error(req_id, -32601, f"{method} not supported by gateway")

    @staticmethod
    def _permission_option_allowed(options: list[dict], option_id: str) -> bool:
        """Classify the selected permission option without trusting its id alone."""
        selected = str(option_id).lower()
        for option in options or []:
            if str(option.get("optionId", "")).lower() != selected:
                continue
            descriptor = (
                f"{option.get('kind', '')} {option.get('optionId', '')}"
            ).lower()
            if "reject" in descriptor or "deny" in descriptor:
                return False
            if "allow" in descriptor:
                return True
        # Conventional fallback ids are used when the agent sends no usable
        # option. Unknown custom ids fail closed for the audit classification.
        if selected.startswith(("reject", "deny")):
            return False
        if selected.startswith("allow"):
            return True
        return False

    def _select_permission_option(self, options: list[dict],
                                  params: Optional[dict] = None) -> str:
        """Choose how to answer a ``session/request_permission`` request.

        A configured :class:`~kiro.tool_permissions.ToolPermissionPolicy` is
        consulted first, so an operator (or a harness's own rules) can allow some
        tool runs and refuse others instead of the all-or-nothing
        ``ACP_TRUST_TOOLS`` switch. Precedence is deny → allow → ``trust_tools``.

        Verified against a live kiro-cli 2.17.0 probe: a ``reject_once`` answer
        genuinely prevents the tool from running, and per-call decisions are
        honoured within a single session.

        Args:
            options: The request's ``options`` array.
            params: The full request ``params`` (carrying ``toolCall.title`` and
                ``_meta.trustOptions``). When omitted, only ``trust_tools``
                applies — preserving the previous behaviour.

        Returns:
            The ``optionId`` to answer with.
        """
        approve = self._trust_tools
        if params and self._permission_policy is not None \
                and self._permission_policy.has_rules:
            decision = self._permission_policy.decide(params)
            if decision == DECISION_DENY:
                approve = False
            elif decision == DECISION_ALLOW:
                approve = True
        return select_option_id(options, approve)

    async def _respond(self, req_id: Any, result: Any) -> None:
        await self._write_line(JsonRpcResponse(id=req_id, result=result).model_dump_json())

    async def _respond_error(self, req_id: Any, code: int, message: str) -> None:
        from kiro.acp_models import JsonRpcError
        await self._write_line(
            JsonRpcResponse(id=req_id, error=JsonRpcError(code=code, message=message)).model_dump_json()
        )

    # ------------------------------------------------------------------
    # Backward-compatible capability hooks (retained for shim_service/tests)
    # ------------------------------------------------------------------

    async def capability_requests(self, session_id: str) -> AsyncIterator[tuple[str, str, dict]]:
        """
        Deprecated: capability/permission handling now happens inside the
        read loop. Kept as an empty async generator for API compatibility.
        """
        if False:  # pragma: no cover - keeps this an async generator
            yield ("", "", {})
        return

    async def send_capability_result(self, request_id: str, result: Any) -> None:
        await self._respond(request_id, result)

    async def send_capability_error(self, request_id: str, code: int, message: str) -> None:
        await self._respond_error(request_id, code, message)
