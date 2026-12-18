# -*- coding: utf-8 -*-
"""
ShimService — shared orchestration for the OpenAI, Anthropic and ACP routes.

Responsibilities
----------------
1. Session lifecycle: create a fresh ACP session per request (via
   ``ACPClient.new_session``) so concurrent requests stay isolated — or, with
   ``ACP_SESSION_REUSE`` on, continue the kiro-cli session that already holds
   the client's conversation and send only the new messages
   (:mod:`kiro.session_store`; ``session/load`` after a kiro-cli restart).
   Anything uncertain falls back to a fresh session with the full replay.

2. Real-time streaming: ``stream_tokens`` yields the ACP client's normalised
   dict events (text / thinking / tool_call / done / error) as they arrive.
   The shim routes translate them to OpenAI or Anthropic SSE on the fly.

3. Non-streaming completion: ``complete`` aggregates the same pipeline into a
   single response dict.

Permission and tool execution are handled inside ``ACPClient`` (kiro-cli runs
its own built-in tools and asks the gateway only for permission), so this
layer no longer mediates capabilities directly.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from loguru import logger

from kiro.acp_client import (
    ACPClient,
    ACPError,
    render_tool_activity,
    render_tool_call_summary,
)
from kiro.config import settings
from kiro.error_mapping import GATEWAY_TIMEOUT_CODE
from kiro.gateway_stats import GatewayStats
from kiro.session_store import (
    ConversationEntry,
    SessionStore,
    assistant_run_matches,
    assistant_prefix,
    conversation_key,
    last_assistant_run,
    mcp_signature,
    split_conversation,
    system_hash,
)
from kiro.system_prompt_agent import split_leading_system
from kiro.acp_models import (
    PromptParams, PromptMessage,
    ToolResult,
    FilesystemRoot, TerminalCapability, GatewayCapabilities,
)


def normalize_tool_definitions(tools: Optional[list[Any]]) -> list[dict]:
    """Normalise heterogeneous tool definitions to the ACP tool-definition shape.

    Callers reach the gateway through several APIs, each with its own tool
    encoding:

    * OpenAI chat completions — ``{"type": "function", "function": {"name",
      "description", "parameters"}}`` (nested, no top-level ``name``).
    * OpenAI Responses — ``{"type": "function", "name", "description",
      "parameters"}`` (flat).
    * Anthropic — ``{"name", "description", "input_schema"}``.
    * Native ACP — :class:`ACPToolDefinition` models / equivalent dicts.

    :class:`~kiro.acp_models.PromptParams` validates ``tools`` as
    :class:`~kiro.acp_models.ACPToolDefinition`, which requires a top-level
    ``name`` and uses ``input_schema``. Passing an OpenAI-nested tool dict
    straight through therefore raises a Pydantic ``ValidationError`` ("Field
    required: tools.N.name"). This helper flattens every supported shape into
    ``{"name", "description", "input_schema"}`` so all routes share one safe
    code path.

    Args:
        tools: Tool definitions as dicts or Pydantic models, in any of the
            supported encodings, or ``None``.

    Returns:
        A list of dicts with top-level ``name``/``description``/``input_schema``
        that satisfy :class:`ACPToolDefinition`. Entries without a resolvable
        name are skipped. Returns an empty list when ``tools`` is falsy.
    """
    if not tools:
        return []

    normalized: list[dict] = []
    for tool in tools:
        # Pydantic models (e.g. ACPToolDefinition, OAITool) → plain dict.
        if hasattr(tool, "model_dump"):
            tool = tool.model_dump()
        if not isinstance(tool, dict):
            logger.debug(f"Skipping non-dict tool definition: {type(tool)!r}")
            continue

        # OpenAI chat completions nests the definition under "function".
        nested = tool.get("function")
        source = nested if isinstance(nested, dict) else tool

        name = source.get("name") or tool.get("name") or ""
        if not name:
            logger.debug("Skipping tool definition without a name")
            continue

        description = source.get("description") or tool.get("description") or ""
        input_schema = (
            source.get("input_schema")
            or source.get("parameters")
            or tool.get("input_schema")
            or tool.get("parameters")
            or {}
        )

        normalized.append({
            "name": name,
            "description": description,
            "input_schema": input_schema,
        })

        # Preserve an OpenAI "strict" tool-schema flag when present (structured
        # tool outputs, issue #35). It is inert on kiro-cli today (client tools
        # are not honored over ACP) but is forwarded under _meta.tools so the
        # wire request carries the caller's intent and a future kiro-cli can act
        # on it.
        strict = source.get("strict")
        if strict is None:
            strict = tool.get("strict")
        if strict is not None:
            normalized[-1]["strict"] = strict

    return normalized


# Canonical tool-name candidates keyed by the ACP tool ``kind``. Ordered by
# preference; the first is used as the surfaced name when the caller declared no
# matching tool. Verified against a live kiro-cli 2.12.1 probe: kiro surfaces
# its built-in tools with a prose ``title`` ("Running: echo …", "Reading
# README.md:1-5") — useless as an OpenAI/Anthropic function name — and a stable
# ``kind`` (``execute``/``read``/``edit``/``search``/``fetch``/…). ``kind`` is
# therefore the reliable signal for mapping onto a recognisable tool name.
_KIND_TO_CANONICAL: dict[str, tuple[str, ...]] = {
    "read": ("read",),
    "edit": ("edit", "write", "apply_patch"),
    "delete": ("delete", "remove"),
    "move": ("move", "rename"),
    "execute": ("bash", "shell", "execute_command", "run_command"),
    "search": ("grep", "search", "glob"),
    "fetch": ("web_fetch", "web_search", "fetch"),
    "think": ("think",),
}


def _norm_ident(name: str) -> str:
    """Reduce a tool name to lowercase alphanumerics for fuzzy comparison.

    ``WebFetch`` / ``web_fetch`` / ``web-fetch`` all normalise to ``webfetch``
    so a caller's tool name matches a canonical candidate regardless of case or
    separator style.

    Args:
        name: A tool name.

    Returns:
        The lowercase alphanumeric-only form.
    """
    import re as _re
    return _re.sub(r"[^a-z0-9]", "", name.lower())


def map_kiro_tool_call(tool_call: dict, declared_tools: Optional[list[dict]]) -> dict:
    """Map a kiro-cli built-in tool call onto the caller's declared tool schema.

    kiro-cli runs its own built-in tools and surfaces each as a tool-call event
    whose ``name`` is a prose ``title`` (e.g. ``"Reading README.md:1-5"``) and
    whose ``kind`` is a stable verb (``read``/``edit``/``execute``/``search``/
    ``fetch``/…). When the shims surface tool activity as executable
    ``tool_calls``/``tool_use`` (``ACP_SURFACE_TOOL_CALLS=true``), that prose
    title is not a name a harness recognises. This maps the call onto a clean,
    recognisable tool name — preferring the caller's own declared tool when one
    matches the call's ``kind`` (so a harness that declared ``Read``/``Bash``
    sees those names), otherwise a canonical fallback (``read``/``bash``/…).

    The internal ``__tool_use_purpose`` argument kiro-cli adds is stripped so
    the surfaced ``arguments`` match a normal tool-call payload.

    Best-effort and non-authoritative: kiro's tool taxonomy does not line up
    1:1 with an arbitrary harness's, and these calls are already executed by
    kiro-cli within the turn (the turn still finishes with
    ``finish_reason=stop`` when text follows), so this is a display/naming
    normalisation, not a client-side function-calling round-trip (issue #31).
    When the call carries no usable ``kind`` (e.g. a bare update), the original
    name is left untouched for the route's own sanitiser to handle.

    Args:
        tool_call: A normalised ``tool_call``/``tool_call_update`` event (dict).
        declared_tools: The caller's declared tools in the ``{"name", …}`` shape
            produced by :func:`normalize_tool_definitions` (may be empty/None).

    Returns:
        A shallow copy of ``tool_call`` with ``name`` remapped (when a mapping
        applies) and the internal purpose key removed from ``arguments``.
    """
    mapped = dict(tool_call)

    # Strip kiro's internal purpose key from the surfaced arguments.
    args = mapped.get("arguments")
    if isinstance(args, dict) and "__tool_use_purpose" in args:
        mapped["arguments"] = {
            key: value for key, value in args.items() if key != "__tool_use_purpose"
        }

    kind = str(mapped.get("kind") or "").strip().lower()
    candidates = _KIND_TO_CANONICAL.get(kind)
    if not candidates:
        # No stable kind to map on — leave the name for the route sanitiser.
        return mapped

    declared_norm: dict[str, str] = {}
    for tool in declared_tools or []:
        raw_name = tool.get("name") if isinstance(tool, dict) else None
        if raw_name:
            declared_norm.setdefault(_norm_ident(str(raw_name)), str(raw_name))

    # 1. Prefer an exact (normalised) match against a declared tool name.
    for cand in candidates:
        hit = declared_norm.get(_norm_ident(cand))
        if hit:
            mapped["name"] = hit
            return mapped
    # 2. Then a guarded containment match (e.g. declared "read_file" ⊇ "read").
    for cand in candidates:
        cnorm = _norm_ident(cand)
        if len(cnorm) < 3:
            continue
        for dnorm, orig in declared_norm.items():
            if cnorm in dnorm or dnorm in cnorm:
                mapped["name"] = orig
                return mapped
    # 3. No declared match: surface the canonical fallback name.
    mapped["name"] = candidates[0]
    return mapped


class UnknownPreviousResponseError(Exception):
    """A Responses ``previous_response_id`` cannot be resolved.

    Raised when the id is unknown or expired (``ACP_SESSION_TTL`` /
    ``ACP_SESSION_MAX``), was already continued, or its kiro-cli session could
    not be resumed. The Responses route maps it to a 400
    ``invalid_request_error``.
    """

    def __init__(self, response_id: str, reason: str = "unknown or expired") -> None:
        """Create the error.

        Args:
            response_id: The unresolved ``previous_response_id``.
            reason: Short explanation for logs and the error message.
        """
        super().__init__(f"previous_response_id {response_id!r} is {reason}")
        self.response_id = response_id
        self.reason = reason


# Placeholder appended to a conversation to compute the key the *next*
# request will look up (assistant text is never hashed — see
# kiro.session_store.conversation_key).
_ASSISTANT_PLACEHOLDER: dict[str, Any] = {"role": "assistant", "content": ""}

_UNSET: Any = object()


def build_session_store() -> Optional[SessionStore]:
    """Build the conversation store from settings.

    Returns:
        A :class:`SessionStore` when ``ACP_SESSION_REUSE`` is on, else ``None``.
    """
    if not settings.ACP_SESSION_REUSE:
        return None
    return SessionStore(
        max_entries=settings.ACP_SESSION_MAX,
        ttl_seconds=settings.ACP_SESSION_TTL,
    )


@dataclass
class _SessionLease:
    """The ACP session a request runs in, and how it was obtained.

    Attributes:
        session_id: The ACP session id.
        prompt_messages: What to send on ``session/prompt`` (the full
            conversation for a fresh session, only the new turn when reused).
        mode: ``off`` (reuse disabled/not applicable), ``miss`` (fresh
            session), ``hit`` (reused session in the current process) or
            ``load`` (session resumed with ``session/load``).
        generation: kiro-cli generation the session lives in (``None`` when
            reuse is off).
        cwd: Session working directory.
        system_text: Leading system prompt of the request.
        system_hash: Its hash.
        mcp_sig: MCP signature of the request.
        model: Model the session runs on after this request.
        conversation: Non-system messages of the request (history + new turn),
            from which the next request's key is computed.
        storable: Whether the conversation may be stored under a key after a
            natural completion.
        can_fallback: Whether a failure of a reused session may be retried on a
            fresh session with the full conversation (``False`` for Responses
            chains, whose request carries no history).
    """

    session_id: str
    prompt_messages: list[Any]
    mode: str
    generation: Any = None
    cwd: str = ""
    system_text: str = ""
    system_hash: str = ""
    mcp_sig: str = ""
    model: Optional[str] = None
    conversation: list[Any] = field(default_factory=list)
    storable: bool = False
    can_fallback: bool = True


class _RequestTimer:
    """Collects per-request timings and emits one INFO summary line.

    Cheap by design: a few ``perf_counter`` reads and one log call per request.
    """

    def __init__(
        self,
        mode: str,
        messages: list[PromptMessage],
        mcp_servers: Optional[list[dict]],
        stats: Optional[GatewayStats] = None,
    ) -> None:
        self._mode = mode
        self._stats = stats
        if stats is not None:
            stats.turn_started()
        self._start = time.perf_counter()
        self._messages = len(messages or [])
        self._prompt_chars = self._count_chars(messages)
        self._sent_chars = self._prompt_chars
        self._mcp = "default" if mcp_servers is None else str(len(mcp_servers))
        self._session_new_ms: float = 0.0
        self._first_event_ms: Optional[float] = None
        self._first_text_ms: Optional[float] = None
        self._events = 0
        self.outcome = "aborted"
        # True once a terminal ``done``/``error`` event was recorded, so a
        # consumer closing the stream afterwards is not logged as an abort.
        self.terminal_seen = False
        self.reuse = "off"
        # kiro-cli metadata of the terminal ``done`` (credits, context %).
        self.metadata: Optional[dict[str, Any]] = None
    @staticmethod
    def _count_chars(messages: list[PromptMessage]) -> int:
        """Sum the characters of message text (str or ``text`` parts).

        Accepts both :class:`PromptMessage` models and plain dicts.
        """
        total = 0
        for msg in messages or []:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if isinstance(content, str):
                total += len(content)
            else:
                for part in content or []:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str):
                            total += len(text)
        return total

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000

    def session_done(self, started: float) -> None:
        """Record the time spent acquiring the session (``started`` = perf_counter)."""
        self._session_new_ms += (time.perf_counter() - started) * 1000

    def lease(self, lease: _SessionLease) -> None:
        """Record how the session was obtained and what is actually sent."""
        self.reuse = lease.mode
        self._sent_chars = self._count_chars(lease.prompt_messages)

    def event(self, event: dict[str, Any]) -> None:
        """Record a streamed event (first-event / first-text / outcome)."""
        self._events += 1
        if self._first_event_ms is None:
            self._first_event_ms = self._elapsed_ms()
        etype = event.get("type")
        if etype == "text" and self._first_text_ms is None:
            self._first_text_ms = self._elapsed_ms()
        if etype == "done":
            self.outcome = "done"
            self.terminal_seen = True
            metadata = event.get("metadata")
            if isinstance(metadata, dict):
                self.metadata = metadata
        elif etype == "error":
            self.outcome = "error"
            self.terminal_seen = True

    def emit(self) -> None:
        """Log the single summary line and record the turn in the stats."""
        if self._stats is not None:
            stats, self._stats = self._stats, None
            stats.record_turn(self.outcome, self.metadata)

        def fmt(v: Optional[float]) -> str:
            return "-" if v is None else f"{v:.0f}"

        logger.info(
            f"request timing: mode={self._mode} "
            f"session_new_ms={self._session_new_ms:.0f} "
            f"first_event_ms={fmt(self._first_event_ms)} "
            f"first_text_ms={fmt(self._first_text_ms)} "
            f"total_ms={self._elapsed_ms():.0f} "
            f"prompt_chars={self._prompt_chars} sent_chars={self._sent_chars} "
            f"messages={self._messages} "
            f"mcp_servers={self._mcp} events={self._events} "
            f"reuse={self.reuse} outcome={self.outcome}"
        )


async def _aclose_quietly(stream: Any) -> None:
    """Close an async iterator if it supports ``aclose`` (mocks may not)."""
    aclose = getattr(stream, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except RuntimeError:
        # "aclose(): asynchronous generator is already running" — the
        # iterator is being torn down elsewhere; nothing left to do here.
        pass


class ShimService:
    """Orchestration layer shared by all route families.

    Stateless by default. With ``ACP_SESSION_REUSE`` on, it keeps one kiro-cli
    session per client conversation (see :mod:`kiro.session_store`) and sends
    only the new messages of each turn.
    """

    def __init__(
        self,
        acp_client: ACPClient,
        filesystem_roots: Optional[list[FilesystemRoot]] = None,
        terminal: Optional[TerminalCapability] = None,
        session_store: Optional[SessionStore] = _UNSET,
    ):
        """Create the service.

        Args:
            acp_client: The shared ACP client.
            filesystem_roots: Default filesystem roots for sessions.
            terminal: Default terminal capability.
            session_store: Conversation store enabling session reuse. Omitted:
                built from settings (only when ``ACP_SESSION_REUSE`` is on).
                ``None``: reuse disabled.
        """
        self._acp = acp_client
        self._default_fs_roots = filesystem_roots or []
        self._default_terminal = terminal
        self._stats = GatewayStats()
        if session_store is _UNSET:
            session_store = build_session_store()
        self._store: Optional[SessionStore] = session_store
        if self._store is not None:
            add_listener = getattr(acp_client, "add_restart_listener", None)
            if callable(add_listener):
                try:
                    result = add_listener(self._on_acp_restart)
                    if inspect.isawaitable(result):
                        # A mock's coroutine: close it so it is never "never awaited".
                        close = getattr(result, "close", None)
                        if callable(close):
                            close()
                except Exception as exc:  # noqa: BLE001 - optional hook
                    logger.debug(f"Could not register ACP restart listener: {exc!r}")

    @property
    def session_reuse_enabled(self) -> bool:
        """Whether conversation session reuse is active."""
        return self._store is not None

    @property
    def session_store(self) -> Optional[SessionStore]:
        """The conversation store (``None`` when reuse is disabled)."""
        return self._store

    @property
    def stats(self) -> GatewayStats:
        """Turn and credit counters since this service was created."""
        return self._stats

    def knows_response(self, response_id: str) -> bool:
        """Whether a Responses ``previous_response_id`` can currently be chained.

        A cheap pre-check for the streaming route, which must answer an unknown
        id with a 400 before the SSE response starts.

        Args:
            response_id: The ``previous_response_id``.

        Returns:
            ``True`` when reuse is on and the id is stored and unexpired.
        """
        return self._store is not None and self._store.has_response(response_id)

    def carry_response(self, previous_response_id: str, response_id: str) -> bool:
        """Re-key a chained session to a response produced without an ACP turn.

        Used when the Responses route answers a request itself (an echo of
        already-executed tool calls): the conversation's session did not move,
        so a client chaining from the new response must reach the same session.

        Args:
            previous_response_id: The id the session is stored under.
            response_id: The id of the response the route produced.

        Returns:
            ``True`` when the session was re-keyed.
        """
        if self._store is None:
            return False
        return self._store.rename_response(previous_response_id, response_id)

    def _on_acp_restart(self, generation: int) -> None:
        """Note a kiro-cli restart; stored sessions resume via ``session/load``.

        Args:
            generation: The new process generation.
        """
        count = len(self._store) if self._store is not None else 0
        logger.info(
            f"kiro-cli generation {generation}: {count} remembered "
            "conversation(s) will be resumed with session/load on their next turn"
        )

    # ------------------------------------------------------------------
    # Non-streaming completion
    # ------------------------------------------------------------------

    async def complete(
        self,
        messages: list[PromptMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop: Optional[list[str]] = None,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        tool_choice: Optional[Any] = None,
        filesystem_roots: Optional[list[FilesystemRoot]] = None,
        terminal: Optional[TerminalCapability] = None,
        surface_tool_calls: bool = True,
        surface_thinking: bool = True,
        mcp_servers: Optional[list[dict]] = None,
        previous_response_id: Optional[str] = None,
        response_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Run a full non-streaming completion.

        Args:
            response_format: Optional structured-output control (OpenAI JSON
                mode / json_schema; inert on kiro-cli today, forwarded under
                _meta — see issue #35).
            tool_choice: Optional tool-selection control (inert on kiro-cli
                today, forwarded under _meta — see issue #35).
            surface_tool_calls: When ``True``, kiro-cli's built-in tool calls are
                returned in ``tool_calls`` for the caller to present as
                executable calls. When ``False`` (the shim default) they are not
                returned as executable calls; instead, when ``surface_thinking``
                is set, each is folded into ``reasoning`` as a one-line activity
                label so the agent's tool activity is visible (like kiro-cli)
                without a call the harness cannot run. kiro-cli executes the
                tools internally regardless; the final ``content`` is unchanged.
            surface_thinking: Whether the reasoning channel (thinking + folded
                tool activity) is surfaced.
            previous_response_id: Responses API chaining: continue the session
                that produced this response id, sending ``messages`` (minus the
                leading system prompt) as the new turn. Requires session reuse.
            response_id: Responses API id of the response being produced; on
                natural completion the session is remembered under it.

        Returns:
            {"content": str, "reasoning": str, "tool_calls": list[dict],
             "finish_reason": str, "usage": dict}

        Raises:
            UnknownPreviousResponseError: ``previous_response_id`` cannot be
                resolved.
        """
        timer = _RequestTimer("complete", messages, mcp_servers, self._stats)
        try:
            t_session = time.perf_counter()
            lease = await self._acquire_session(
                messages, filesystem_roots, terminal, model, mcp_servers, stop,
                previous_response_id,
            )
            timer.session_done(t_session)
            timer.lease(lease)

            def build_params(current: _SessionLease) -> PromptParams:
                return PromptParams(
                    session_id=current.session_id,
                    messages=current.prompt_messages,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    stop=stop,
                    enforce_max_tokens=settings.ENFORCE_MAX_TOKENS,
                    tools=normalize_tool_definitions(tools),
                    response_format=response_format,
                    tool_choice=tool_choice,
                    stream=False,
                )

            try:
                result = await self._acp.prompt(build_params(lease))
            except ACPError as exc:
                # Same rule as streaming: only a failure before kiro-cli produced
                # anything may be retried, or the replay would re-run tools that
                # already ran. ``events_seen`` is set by ACPClient.prompt().
                if not (
                    getattr(exc, "events_seen", None) == 0
                    and self._can_retry_fresh(lease, exc.code)
                ):
                    raise
                logger.warning(
                    f"Reused session {lease.session_id} failed ({exc}); retrying "
                    "on a fresh session with the full conversation"
                )
                t_session = time.perf_counter()
                lease = await self._fresh_lease(
                    messages, filesystem_roots, terminal, model, mcp_servers, lease
                )
                timer.session_done(t_session)
                timer.lease(lease)
                result = await self._acp.prompt(build_params(lease))
            timer.outcome = "done"
            if isinstance(result, dict) and isinstance(result.get("metadata"), dict):
                timer.metadata = result["metadata"]
        except asyncio.CancelledError:
            timer.outcome = "aborted"
            raise
        except BaseException:
            timer.outcome = "error"
            raise
        finally:
            timer.emit()
        normalized = self._normalize_result(result)
        if not (isinstance(result, dict) and result.get("truncated_by_gateway")):
            self._remember(lease, normalized.get("content") or "", response_id)
        if not surface_tool_calls:
            tool_calls = normalized.get("tool_calls") or []
            if surface_thinking and tool_calls:
                labels = "".join(
                    render_tool_call_summary(tc) for tc in tool_calls
                )
                if labels:
                    normalized["reasoning"] = (normalized.get("reasoning") or "") + labels
            normalized["tool_calls"] = []
        else:
            # Surfacing on: map kiro-cli's built-in tool calls onto the caller's
            # declared tool schema (or a canonical name) so a harness sees a
            # recognisable name instead of kiro's prose title.
            declared = normalize_tool_definitions(tools)
            normalized["tool_calls"] = [
                map_kiro_tool_call(tc, declared)
                for tc in (normalized.get("tool_calls") or [])
            ]
        return normalized

    # ------------------------------------------------------------------
    # Streaming completion
    # ------------------------------------------------------------------

    async def stream_tokens(
        self,
        messages: list[PromptMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop: Optional[list[str]] = None,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        tool_choice: Optional[Any] = None,
        filesystem_roots: Optional[list[FilesystemRoot]] = None,
        terminal: Optional[TerminalCapability] = None,
        surface_tool_calls: bool = True,
        surface_thinking: bool = True,
        mcp_servers: Optional[list[dict]] = None,
        previous_response_id: Optional[str] = None,
        response_id: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream normalised ACP events to the caller as they arrive.

        Each yielded item is a plain dict with a ``type`` of ``text``,
        ``thinking``, ``tool_call``, ``plan``, ``done`` or ``error``.

        Args:
            response_format: Optional structured-output control (OpenAI JSON
                mode / json_schema; inert on kiro-cli today, forwarded under
                _meta — see issue #35).
            tool_choice: Optional tool-selection control (inert on kiro-cli
                today, forwarded under _meta — see issue #35).
            surface_tool_calls: When ``True``, kiro-cli's built-in ``tool_call``
                events pass through so the caller can present them as
                executable ``tool_calls``/``tool_use`` (or, on the ACP route, a
                structured ``acp_tool_call``). When ``False`` (the shim default),
                they are **not** passed through as executable calls — instead,
                when ``surface_thinking`` is set, each is converted into an inline
                ``thinking`` event (a one-line activity label) so harnesses see
                the agent's tool activity interleaved with its reasoning, like
                kiro-cli, without a tool call they cannot execute. Dropped when
                both are ``False``.
            surface_thinking: Whether kiro-cli's reasoning channel (thinking +
                folded tool activity) is surfaced.
            previous_response_id: Responses API chaining (see :meth:`complete`).
            response_id: Responses API id of the response being produced.

        Raises:
            UnknownPreviousResponseError: ``previous_response_id`` cannot be
                resolved (raised before the first event).
        """
        timer = _RequestTimer("stream", messages, mcp_servers, self._stats)
        try:
            t_session = time.perf_counter()
            lease = await self._acquire_session(
                messages, filesystem_roots, terminal, model, mcp_servers, stop,
                previous_response_id,
            )
            timer.session_done(t_session)
            timer.lease(lease)
            declared_tools = normalize_tool_definitions(tools)
            while True:
                params = PromptParams(
                    session_id=lease.session_id,
                    messages=lease.prompt_messages,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    stop=stop,
                    enforce_max_tokens=settings.ENFORCE_MAX_TOKENS,
                    tools=normalize_tool_definitions(tools),
                    response_format=response_format,
                    tool_choice=tool_choice,
                    stream=True,
                )
                produced: list[str] = []
                first_event = True
                retry = False
                inner = self._acp.prompt_stream(params)
                try:
                    async for event in inner:
                        etype = event.get("type")
                        if (
                            first_event
                            and etype == "error"
                            and self._can_retry_fresh(lease, event.get("code"))
                        ):
                            # The reused session failed before doing anything
                            # (e.g. kiro-cli no longer knows it): fall back.
                            retry = True
                            logger.warning(
                                f"Reused session {lease.session_id} failed "
                                f"({event.get('message')}); retrying on a fresh "
                                "session with the full conversation"
                            )
                            break
                        first_event = False
                        timer.event(event)
                        if etype == "text":
                            produced.append(str(event.get("content") or ""))
                        elif etype == "done" and not event.get("truncated_by_gateway"):
                            # Remember before yielding: a consumer may stop
                            # right after the terminal event. A done the gateway
                            # synthesised after cutting the reply short (stop
                            # sequence / max_tokens) leaves kiro-cli's history out
                            # of step with the client's, so it is never stored.
                            self._remember(lease, "".join(produced), response_id)
                        if etype in ("tool_call", "tool_call_update") and not surface_tool_calls:
                            if surface_thinking:
                                label = render_tool_activity(event)
                                if label:
                                    yield {"type": "thinking", "content": label}
                            continue
                        if etype in ("tool_call", "tool_call_update") and surface_tool_calls:
                            # Map kiro-cli's built-in tool call onto the caller's declared
                            # tool schema (or a canonical name) before surfacing it.
                            yield map_kiro_tool_call(event, declared_tools)
                            continue
                        yield event
                except ACPError as exc:
                    # e.g. the write failed because kiro-cli is being replaced.
                    if not (first_event and self._can_retry_fresh(lease, exc.code)):
                        raise
                    retry = True
                    logger.warning(
                        f"Reused session {lease.session_id} failed ({exc}); "
                        "retrying on a fresh session with the full conversation"
                    )
                finally:
                    await _aclose_quietly(inner)
                if not retry:
                    break
                t_session = time.perf_counter()
                lease = await self._fresh_lease(
                    messages, filesystem_roots, terminal, model, mcp_servers, lease
                )
                timer.session_done(t_session)
                timer.lease(lease)
            if timer.outcome == "aborted":
                timer.outcome = "done"  # stream ended cleanly without a done event
        except (asyncio.CancelledError, GeneratorExit):
            # Routes close the stream right after the terminal event; keep a
            # final outcome already recorded from that event.
            if not timer.terminal_seen:
                timer.outcome = "aborted"
            raise
        except BaseException:
            timer.outcome = "error"
            raise
        finally:
            timer.emit()

    # ------------------------------------------------------------------
    # Tool-result round-trip (non-streaming)
    # ------------------------------------------------------------------

    async def complete_with_tools(
        self,
        messages: list[PromptMessage],
        tool_results: list[ToolResult],
        session_id: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop: Optional[list[str]] = None,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        tool_choice: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Submit tool results to an existing session and get the follow-up."""
        params = PromptParams(
            session_id=session_id,
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
            enforce_max_tokens=settings.ENFORCE_MAX_TOKENS,
            tools=normalize_tool_definitions(tools),
            response_format=response_format,
            tool_choice=tool_choice,
            tool_results=tool_results,
            stream=False,
        )
        result = await self._acp.prompt(params)
        return self._normalize_result(result)

    # ------------------------------------------------------------------
    # Session acquisition (reuse)
    # ------------------------------------------------------------------

    def _current_generation(self) -> Any:
        """The ACP client's current process generation (0 when unknown)."""
        return getattr(self._acp, "generation", 0)

    def _reuse_allowed(self, stop: Optional[list[str]]) -> bool:
        """Whether this request may use (and populate) the conversation store.

        Stop sequences and ``ENFORCE_MAX_TOKENS`` end turns gateway-side by
        cancelling kiro-cli mid-reply, which leaves the session's history out of
        step with what the client saw, so they disable reuse.
        """
        return (
            self._store is not None
            and not stop
            and not settings.ENFORCE_MAX_TOKENS
        )

    def _caps(
        self,
        fs_roots: Optional[list[FilesystemRoot]],
        terminal: Optional[TerminalCapability],
    ) -> GatewayCapabilities:
        """Build the capabilities a new session is opened with."""
        return GatewayCapabilities(
            filesystem=fs_roots or self._default_fs_roots or [],
            terminal=terminal or self._default_terminal,
        )

    @staticmethod
    def _can_retry_fresh(lease: _SessionLease, code: Any) -> bool:
        """Whether a failed reused-session turn may be retried from scratch.

        Args:
            lease: The lease the turn ran on.
            code: The error's JSON-RPC code.

        Returns:
            ``True`` for a reused (``hit``/``load``) session whose full
            conversation is available, unless the failure was a turn watchdog
            timeout (retrying would double the wait).
        """
        return (
            lease.mode in ("hit", "load")
            and lease.can_fallback
            and code != GATEWAY_TIMEOUT_CODE
        )

    async def _acquire_session(
        self,
        messages: list[PromptMessage],
        fs_roots: Optional[list[FilesystemRoot]],
        terminal: Optional[TerminalCapability],
        model: Optional[str],
        mcp_servers: Optional[list[dict]],
        stop: Optional[list[str]],
        previous_response_id: Optional[str] = None,
    ) -> _SessionLease:
        """Pick the session for a request: reused, resumed, or fresh.

        Args:
            messages: The full request conversation.
            fs_roots: Request filesystem roots.
            terminal: Request terminal capability.
            model: Requested model.
            mcp_servers: Request MCP servers (``None`` = configured default).
            stop: Stop sequences (disable reuse).
            previous_response_id: Responses chaining id, if any.

        Returns:
            The lease describing the session and what to send.

        Raises:
            UnknownPreviousResponseError: ``previous_response_id`` cannot be
                resolved.
        """
        if previous_response_id:
            return await self._acquire_chained(
                messages, fs_roots, terminal, model, mcp_servers,
                previous_response_id, stop,
            )
        if not self._reuse_allowed(stop):
            session_id = await self._new_session(
                fs_roots, terminal, model, mcp_servers, messages
            )
            return _SessionLease(session_id, messages, "off")

        assert self._store is not None
        system_text, history, new_turn = split_conversation(messages)
        cwd = ACPClient.resolve_cwd(self._caps(fs_roots, terminal))
        s_hash = system_hash(system_text)
        m_sig = mcp_signature(mcp_servers)
        conversation = list(history) + list(new_turn)

        def lease(
            session_id: str, prompt: list[Any], mode: str, lease_model: Optional[str]
        ) -> _SessionLease:
            return _SessionLease(
                session_id, prompt, mode,
                generation=self._current_generation(),
                cwd=cwd,
                system_text=system_text,
                system_hash=s_hash,
                mcp_sig=m_sig,
                model=lease_model,
                conversation=conversation,
                # A request ending with an assistant message (prefill) has no
                # new turn; what the next request looks like is uncertain.
                storable=bool(new_turn),
            )

        if history and new_turn:
            key = conversation_key(cwd, s_hash, m_sig, history)
            entry = self._store.take(key)
            if entry is not None:
                echoed = last_assistant_run(history)
                if assistant_run_matches(entry.assistant_prefix, echoed):
                    mode = await self._resume(
                        entry, cwd, model, mcp_servers, system_text
                    )
                    if mode is not None:
                        return lease(
                            entry.session_id, list(new_turn), mode,
                            model or entry.model,
                        )
                else:
                    logger.info(
                        f"Session reuse: conversation key matched session "
                        f"{entry.session_id} but the echoed assistant reply did "
                        "not; using a fresh session"
                    )

        session_id = await self._new_session(
            fs_roots, terminal, model, mcp_servers, messages
        )
        return lease(session_id, list(messages), "miss", model)

    async def _acquire_chained(
        self,
        messages: list[PromptMessage],
        fs_roots: Optional[list[FilesystemRoot]],
        terminal: Optional[TerminalCapability],
        model: Optional[str],
        mcp_servers: Optional[list[dict]],
        previous_response_id: str,
        stop: Optional[list[str]] = None,
    ) -> _SessionLease:
        """Continue the session behind a Responses ``previous_response_id``.

        The client sends only the new input when chaining, so every message
        after the leading system prompt is the delta. There is no history to
        fall back to: an unresolvable id raises instead.

        Raises:
            UnknownPreviousResponseError: Reuse is disabled or not allowed for
                this request (stop sequences / ``ENFORCE_MAX_TOKENS``), the id
                is unknown, expired or already continued, the instructions or
                MCP servers differ from the stored session's, or the session
                cannot be resumed.
        """
        if self._store is None:
            raise UnknownPreviousResponseError(
                previous_response_id, "unsupported (session reuse is disabled)"
            )
        if not self._reuse_allowed(stop):
            raise UnknownPreviousResponseError(
                previous_response_id,
                "not chainable with stop sequences or ENFORCE_MAX_TOKENS "
                "(the gateway cuts those replies short)",
            )
        entry = self._store.take_response(previous_response_id)
        if entry is None:
            raise UnknownPreviousResponseError(previous_response_id)
        system_text, delta = split_leading_system(list(messages or []))
        mismatch = ""
        if system_hash(system_text) != entry.system_hash:
            mismatch = "not chainable: the instructions/system prompt changed"
        elif mcp_signature(mcp_servers) != entry.mcp_signature:
            mismatch = "not chainable: the MCP servers changed"
        if mismatch:
            # Nothing was sent: leave the chain usable for a matching request.
            self._store.put_response(previous_response_id, entry)
            raise UnknownPreviousResponseError(previous_response_id, mismatch)
        mode = await self._resume(entry, entry.cwd, model, mcp_servers, system_text)
        if mode is None:
            raise UnknownPreviousResponseError(
                previous_response_id, "no longer resumable"
            )
        return _SessionLease(
            entry.session_id, delta, mode,
            generation=self._current_generation(),
            cwd=entry.cwd,
            system_text=system_text,
            system_hash=entry.system_hash,
            mcp_sig=mcp_signature(mcp_servers),
            model=model or entry.model,
            # Only the delta is known, so no conversation key is stored (it
            # could collide with an unrelated conversation that starts with
            # the same message); the response id is stored instead.
            storable=False,
            can_fallback=False,
        )

    async def _resume(
        self,
        entry: ConversationEntry,
        cwd: str,
        model: Optional[str],
        mcp_servers: Optional[list[dict]],
        system_text: str,
    ) -> Optional[str]:
        """Make a stored session usable for the next turn.

        Args:
            entry: The stored conversation.
            cwd: Session working directory.
            model: Requested model.
            mcp_servers: Request MCP servers.
            system_text: The request's leading system prompt.

        Returns:
            ``"hit"`` (same process), ``"load"`` (resumed with
            ``session/load``), or ``None`` when the session cannot be resumed.
        """
        generation = self._current_generation()
        # While a restart/recycle is pending the current process is about to be
        # replaced; load_session waits for it and resumes in the new process.
        ready = getattr(self._acp, "ready", True) is not False
        if entry.generation == generation and ready:
            if model and model != entry.model:
                await self._acp.set_model(entry.session_id, model)
            if (
                self._current_generation() == generation
                and getattr(self._acp, "ready", True) is not False
            ):
                return "hit"
            # kiro-cli was (or is being) replaced while switching models:
            # resume instead (load_session waits for the new process).
        try:
            await self._acp.load_session(
                entry.session_id, cwd, mcp_servers,
                model=model or entry.model,
                # Re-install the agent only if the session originally had one;
                # an inline system prompt is already in the loaded history.
                system_prompt=(system_text or None) if entry.agent_prompt else None,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - any failure means "fresh session"
            logger.warning(
                f"Session reuse: session/load of {entry.session_id} failed "
                f"({exc!r}); using a fresh session"
            )
            return None
        return "load"

    async def _fresh_lease(
        self,
        messages: list[PromptMessage],
        fs_roots: Optional[list[FilesystemRoot]],
        terminal: Optional[TerminalCapability],
        model: Optional[str],
        mcp_servers: Optional[list[dict]],
        failed: _SessionLease,
    ) -> _SessionLease:
        """Open a fresh session for the full conversation after a reuse failure.

        Args:
            messages: The full request conversation.
            fs_roots: Request filesystem roots.
            terminal: Request terminal capability.
            model: Requested model.
            mcp_servers: Request MCP servers.
            failed: The lease whose reused session failed.

        Returns:
            A ``miss`` lease carrying the full conversation.
        """
        session_id = await self._new_session(
            fs_roots, terminal, model, mcp_servers, messages
        )
        return _SessionLease(
            session_id, messages, "miss",
            generation=self._current_generation(),
            cwd=failed.cwd,
            system_text=failed.system_text,
            system_hash=failed.system_hash,
            mcp_sig=failed.mcp_sig,
            model=model,
            conversation=failed.conversation,
            storable=failed.storable,
        )

    def _has_agent_prompt(self, session_id: str) -> bool:
        """Ask the ACP client whether a session's system prompt is an agent prompt.

        Args:
            session_id: The ACP session id.

        Returns:
            ``True`` only on an explicit ``True`` (mocks and older clients
            without the method count as inline).
        """
        checker = getattr(self._acp, "has_agent_prompt", None)
        if not callable(checker):
            return False
        try:
            return checker(session_id) is True
        except Exception:  # noqa: BLE001 - informational only
            return False

    def _remember(
        self, lease: _SessionLease, produced_text: str, response_id: Optional[str]
    ) -> None:
        """Store the session after a naturally completed turn.

        Args:
            lease: The lease the turn ran on.
            produced_text: The reply text the client received.
            response_id: Responses API id to store the session under, if any.
        """
        if self._store is None or lease.mode == "off":
            return
        generation = self._current_generation()
        if lease.generation is not None and generation != lease.generation:
            # kiro-cli was replaced during the turn: its state is uncertain.
            return
        entry = ConversationEntry(
            session_id=lease.session_id,
            generation=generation,
            cwd=lease.cwd,
            model=lease.model,
            system_hash=lease.system_hash,
            mcp_signature=lease.mcp_sig,
            assistant_prefix=assistant_prefix(produced_text),
            agent_prompt=self._has_agent_prompt(lease.session_id),
            created_at=self._store.now(),
            last_used=self._store.now(),
        )
        if lease.storable:
            next_key = conversation_key(
                lease.cwd, lease.system_hash, lease.mcp_sig,
                list(lease.conversation) + [_ASSISTANT_PLACEHOLDER],
            )
            self._store.put(next_key, entry)
        if response_id:
            self._store.put_response(response_id, entry)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _new_session(
        self,
        fs_roots: Optional[list[FilesystemRoot]] = None,
        terminal: Optional[TerminalCapability] = None,
        model: Optional[str] = None,
        mcp_servers: Optional[list[dict]] = None,
        messages: list[PromptMessage] | None = None,
    ) -> str:
        caps = self._caps(fs_roots, terminal)
        extra: dict[str, Any] = {}
        system_prompt, rest = split_leading_system(messages or [])
        if system_prompt and rest:
            # Lets ACPClient install it as the session's agent prompt instead
            # of a ``System:`` label (kiro.system_prompt_agent). Only passed when
            # present, and only when a turn remains to send, so ACP clients
            # without the parameter keep working.
            extra["system_prompt"] = system_prompt
        return await self._acp.new_session(
            caps, model=model, mcp_servers=mcp_servers, **extra
        )

    def available_models(self) -> list[dict]:
        """Return the live model catalogue discovered from kiro-cli sessions.

        Returns:
            A list of ``{"id", "name", "description"}`` dicts, or an empty list
            if no session has been created yet (callers fall back to the
            configured default model list in that case).
        """
        return self._acp.available_models

    @staticmethod
    def _normalize_result(result: Any) -> dict[str, Any]:
        """Coerce an ACP prompt result into the standard internal shape."""
        if isinstance(result, dict):
            return {
                "content": result.get("content", ""),
                "reasoning": result.get("reasoning", ""),
                "tool_calls": result.get("tool_calls", []),
                "finish_reason": result.get("finish_reason", "stop"),
                "usage": result.get("usage", {}),
                "metadata": result.get("metadata", {}),
            }
        return {"content": str(result), "reasoning": "", "tool_calls": [], "finish_reason": "stop", "usage": {}, "metadata": {}}
