"""
Conversation → kiro-cli session mapping for session reuse (``ACP_SESSION_REUSE``).

Clients of the OpenAI/Anthropic shims are stateless: every request carries the
whole conversation. Without reuse the gateway opens a fresh ACP session per
request and replays that conversation as one labelled transcript. With reuse,
the gateway remembers which kiro-cli session holds a conversation and, on the
next request, sends only the messages that are new since the last assistant
reply.

Matching (see :func:`conversation_key`):

* The key hashes the session ``cwd``, the leading system prompt, the MCP server
  list and the ordered *non-assistant* messages of the history. Each run of
  consecutive assistant messages contributes only a placeholder token: clients
  reformat assistant text (drop reasoning, split items), so it is not hashed.
* As an extra guard the stored entry remembers the first ~200 normalised
  characters of the reply the gateway produced; the echoed assistant message
  must contain them (:func:`assistant_matches`).
* :meth:`SessionStore.take` *removes* the entry. The removal is the lease: a
  concurrent request with the same key misses and gets a fresh session, so
  two turns never run in one kiro-cli session at once.

Anything uncertain falls back to the stateless path (fresh session + full
replay). Sending a delta into the wrong conversation is the one unacceptable
failure, so every check errs towards a miss.

All operations are synchronous and run on the single asyncio event loop, so no
locking is needed.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kiro.system_prompt_agent import split_leading_system

# Characters of the produced reply remembered for the assistant-echo guard.
ASSISTANT_PREFIX_CHARS = 200
# How far into the echoed assistant message the remembered prefix may appear.
ASSISTANT_MATCH_WINDOW = 4000

_ASSISTANT_TOKEN = "A"


@dataclass
class ConversationEntry:
    """A kiro-cli session that holds a client conversation.

    Attributes:
        session_id: The ACP session id.
        generation: The kiro-cli process generation the session lives in
            (:attr:`kiro.acp_client.ACPClient.generation`). An older generation
            means the session must be resumed with ``session/load``.
        cwd: The session working directory.
        model: The model the session was last prompted with (``None`` = the
            kiro-cli default).
        system_hash: Hash of the leading system prompt.
        mcp_signature: :func:`mcp_signature` of the session's MCP servers.
        assistant_prefix: Whitespace-normalised start of the last reply.
        agent_prompt: Whether the system prompt lives in an agent prompt (it
            must be re-installed after ``session/load``) rather than inline in
            the session history.
        created_at: Store-clock time the conversation was first stored.
        last_used: Store-clock time of the last store/lookup.
    """

    session_id: str
    generation: int
    cwd: str
    model: str | None
    system_hash: str
    mcp_signature: str
    assistant_prefix: str = ""
    agent_prompt: bool = False
    created_at: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _role_and_content(message: Any) -> tuple[str, Any]:
    """Read ``role``/``content`` from a ``PromptMessage`` or a plain dict."""
    if isinstance(message, dict):
        return str(message.get("role") or ""), message.get("content")
    return str(getattr(message, "role", "") or ""), getattr(message, "content", None)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _canonical_content(content: Any) -> str:
    """Render message content as a stable string for hashing.

    ``str`` content is used verbatim. For a block list, text parts are joined
    and each image contributes the sha256 of its base64 ``data`` (so two
    different images never collide and the fingerprint stays small).

    Args:
        content: ``str``, a list of content blocks, or ``None``.

    Returns:
        The canonical string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "image":
                    data = str(part.get("data") or part.get("url") or "")
                    parts.append(f"[image sha256={_sha256(data)}]")
                else:
                    parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content)


def content_text(content: Any) -> str:
    """Flatten message content to its text (images omitted).

    Args:
        content: ``str``, a list of content blocks, or ``None``.

    Returns:
        The joined text parts.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "image":
                    continue
                texts.append(str(part.get("text") or part.get("content") or ""))
            else:
                texts.append(str(part))
        return "\n".join(t for t in texts if t)
    return str(content)


def message_fingerprint(message: Any) -> str:
    """Return a stable hash of a message's role and canonical content.

    Args:
        message: A ``PromptMessage`` or ``{"role", "content"}`` dict.

    Returns:
        A hex sha256 digest.
    """
    role, content = _role_and_content(message)
    return _sha256(json.dumps([role, _canonical_content(content)], ensure_ascii=False))


def system_hash(system_text: str) -> str:
    """Hash the leading system prompt (``""`` hashes too).

    Args:
        system_text: The joined leading system/developer text.

    Returns:
        A hex sha256 digest.
    """
    return _sha256(system_text or "")


def split_conversation(messages: list[Any]) -> tuple[str, list[Any], list[Any]]:
    """Split a conversation into system prompt, history and the new turn.

    Args:
        messages: The full conversation as sent by the client.

    Returns:
        ``(system_text, history, new_turn)``: ``system_text`` is the leading
        contiguous system/developer text (see
        :func:`kiro.system_prompt_agent.split_leading_system`); ``history`` is
        everything after it up to and including the **last** assistant message;
        ``new_turn`` is what follows that message (user input, tool results, a
        mid-conversation system reminder, …). Without any assistant message
        ``history`` is empty and ``new_turn`` holds every non-leading-system
        message.
    """
    system_text, rest = split_leading_system(list(messages or []))
    last_assistant = -1
    for index, message in enumerate(rest):
        role, _ = _role_and_content(message)
        if role == "assistant":
            last_assistant = index
    if last_assistant < 0:
        return system_text, [], rest
    return system_text, rest[: last_assistant + 1], rest[last_assistant + 1:]


def last_assistant_run(history: list[Any]) -> list[Any]:
    """Return the trailing run of consecutive assistant messages in ``history``.

    Args:
        history: Messages ending with an assistant message.

    Returns:
        The trailing assistant messages (empty if the last one is not an
        assistant message).
    """
    run: list[Any] = []
    for message in reversed(history):
        role, _ = _role_and_content(message)
        if role != "assistant":
            break
        run.append(message)
    run.reverse()
    return run


def conversation_key(
    cwd: str, system_hash_value: str, mcp_sig: str, history: list[Any]
) -> str:
    """Compute the lookup key for a conversation history.

    Non-assistant messages contribute their :func:`message_fingerprint`; each
    run of consecutive assistant messages contributes only a placeholder token
    (assistant text is not hashed — clients reformat it, drop reasoning or
    split one reply into several items).

    Args:
        cwd: The session working directory.
        system_hash_value: :func:`system_hash` of the leading system prompt.
        mcp_sig: :func:`mcp_signature` of the session's MCP servers.
        history: The ordered conversation (without the leading system prompt).

    Returns:
        A hex sha256 digest.
    """
    sequence: list[str] = []
    for message in history:
        role, _ = _role_and_content(message)
        if role == "assistant":
            if not sequence or sequence[-1] != _ASSISTANT_TOKEN:
                sequence.append(_ASSISTANT_TOKEN)
            continue
        sequence.append(message_fingerprint(message))
    payload = json.dumps(
        {"cwd": cwd, "system": system_hash_value, "mcp": mcp_sig, "seq": sequence},
        sort_keys=True,
    )
    return _sha256(payload)


def normalize_whitespace(text: str) -> str:
    """Collapse every whitespace run to one space and strip the ends."""
    return " ".join((text or "").split())


def assistant_prefix(text: str, limit: int = ASSISTANT_PREFIX_CHARS) -> str:
    """Return the normalised start of a produced reply, for later matching.

    Args:
        text: The reply text the client received.
        limit: Maximum characters to keep.

    Returns:
        The whitespace-normalised first ``limit`` characters.
    """
    return normalize_whitespace(text)[:limit]


def assistant_matches(stored_prefix: str, echoed_content: Any) -> bool:
    """Check that an echoed assistant message is the reply the gateway produced.

    Args:
        stored_prefix: :func:`assistant_prefix` of the produced reply.
        echoed_content: The assistant message content the client sent back
            (``str`` or a block list).

    Returns:
        When ``stored_prefix`` (whitespace-normalised) is empty — the produced
        reply had no text (tool-only / reasoning-only) — ``True`` only if the
        echoed text is empty too. Otherwise ``True`` when the prefix occurs
        within the first :data:`ASSISTANT_MATCH_WINDOW` characters of the
        whitespace-normalised echoed text.
    """
    prefix = normalize_whitespace(stored_prefix)
    echoed = normalize_whitespace(content_text(echoed_content))
    if not prefix:
        return not echoed
    return prefix in echoed[:ASSISTANT_MATCH_WINDOW]


def assistant_run_matches(stored_prefix: str, echoed_run: list[Any]) -> bool:
    """Check the trailing assistant run a client echoed against a stored reply.

    A client may split one reply into several assistant messages (e.g. a
    reasoning item plus the message item). With a non-empty stored prefix, any
    message of the run containing it is enough. With an empty stored prefix
    (the reply had no text), *every* message of the run must be empty, so an
    empty reply never matches an unrelated conversation's text.

    Args:
        stored_prefix: :func:`assistant_prefix` of the produced reply.
        echoed_run: The trailing assistant messages (see
            :func:`last_assistant_run`).

    Returns:
        Whether the run is the reply the gateway produced.
    """
    if not echoed_run:
        return False
    contents = [_role_and_content(message)[1] for message in echoed_run]
    if not normalize_whitespace(stored_prefix):
        return all(assistant_matches("", content) for content in contents)
    return any(assistant_matches(stored_prefix, content) for content in contents)


def mcp_signature(servers: list[dict] | None) -> str:
    """Return a stable hash of a session's MCP server list.

    Args:
        servers: The per-request MCP servers, or ``None`` for the configured
            default.

    Returns:
        ``"default"`` for ``None``, otherwise a hex sha256 digest of the
        canonical JSON list.
    """
    if servers is None:
        return "default"
    return _sha256(json.dumps(servers, sort_keys=True, default=str))


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class SessionStore:
    """LRU + TTL map of conversation keys (and Responses ids) to sessions.

    **Collisions.** Two different conversations can produce the same next key
    (same cwd, system prompt, MCP list and user messages so far). Storing the
    second one does not overwrite the first: the key is *poisoned* instead —
    both sessions' entries are dropped and the key stays unusable (every
    :meth:`take` misses, every :meth:`put` is ignored) for ``ttl_seconds``, so
    neither conversation can ever be continued in the other's session. Both
    simply fall back to a fresh session on their next turn.

    Two namespaces share one capacity/TTL policy: conversation keys
    (:meth:`take` / :meth:`put`) and Responses API response ids
    (:meth:`take_response` / :meth:`put_response`). Taking an entry from either
    namespace also drops every other entry that points at the same kiro-cli
    session, because the session is about to move on: an older position in it
    must never be resumed again.
    """

    def __init__(
        self,
        max_entries: int = 200,
        ttl_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an empty store.

        Args:
            max_entries: Maximum entries per namespace (oldest evicted first).
                ``<= 0`` keeps nothing.
            ttl_seconds: Seconds since last use after which an entry expires.
                ``<= 0`` disables expiry.
            clock: Monotonic time source (injectable for tests).
        """
        self._max = int(max_entries)
        self._ttl = float(ttl_seconds)
        self._clock = clock
        self._entries: OrderedDict[str, ConversationEntry] = OrderedDict()
        self._responses: OrderedDict[str, ConversationEntry] = OrderedDict()
        # Poisoned keys per namespace: key -> store-clock expiry time.
        self._poisoned: dict[int, OrderedDict[str, float]] = {
            id(self._entries): OrderedDict(),
            id(self._responses): OrderedDict(),
        }

    def now(self) -> float:
        """Return the store clock's current time."""
        return self._clock()

    def _expired(self, entry: ConversationEntry, now: float) -> bool:
        return self._ttl > 0 and now - entry.last_used > self._ttl

    def _purge(self, table: OrderedDict[str, ConversationEntry]) -> None:
        """Drop expired entries (LRU order means the oldest come first)."""
        now = self._clock()
        while table:
            key, entry = next(iter(table.items()))
            if not self._expired(entry, now):
                break
            del table[key]

    def _poison_table(
        self, table: OrderedDict[str, ConversationEntry]
    ) -> OrderedDict[str, float]:
        return self._poisoned[id(table)]

    def _is_poisoned(
        self, table: OrderedDict[str, ConversationEntry], key: str
    ) -> bool:
        poisoned = self._poison_table(table)
        expiry = poisoned.get(key)
        if expiry is None:
            return False
        if self._clock() >= expiry:
            del poisoned[key]
            return False
        return True

    def _poison(self, table: OrderedDict[str, ConversationEntry], key: str) -> None:
        """Mark ``key`` ambiguous for ``ttl_seconds`` (forever when TTL <= 0)."""
        poisoned = self._poison_table(table)
        expiry = self._clock() + self._ttl if self._ttl > 0 else float("inf")
        poisoned.pop(key, None)
        poisoned[key] = expiry
        # Bound memory generously: evicting a poison early only re-opens a
        # key, which the assistant-echo guard still protects.
        limit = max(self._max, 1) * 4 + 16
        while len(poisoned) > limit:
            poisoned.popitem(last=False)

    def poisoned_count(self) -> int:
        """Number of currently poisoned keys (both namespaces)."""
        now = self._clock()
        return sum(
            1 for poisoned in self._poisoned.values()
            for expiry in poisoned.values() if now < expiry
        )

    def _drop_session(self, session_id: str) -> None:
        """Remove every entry (both namespaces) that points at ``session_id``."""
        for table in (self._entries, self._responses):
            for key in [k for k, e in table.items() if e.session_id == session_id]:
                del table[key]

    def _take(
        self, table: OrderedDict[str, ConversationEntry], key: str
    ) -> ConversationEntry | None:
        self._purge(table)
        if self._is_poisoned(table, key):
            return None
        entry = table.pop(key, None)
        if entry is None:
            return None
        if self._expired(entry, self._clock()):
            return None
        self._drop_session(entry.session_id)
        entry.last_used = self._clock()
        return entry

    def _put(
        self, table: OrderedDict[str, ConversationEntry], key: str,
        entry: ConversationEntry,
    ) -> None:
        if self._max <= 0:
            return
        self._purge(table)
        if self._is_poisoned(table, key):
            # Still ambiguous: keep refusing it while collisions continue.
            self._poison(table, key)
            return
        existing = table.get(key)
        if existing is not None and existing.session_id != entry.session_id:
            # Two conversations share this key: neither may be resumed by it.
            del table[key]
            self._drop_session(existing.session_id)
            self._poison(table, key)
            return
        entry.last_used = self._clock()
        table.pop(key, None)
        table[key] = entry
        while len(table) > self._max:
            table.popitem(last=False)
        self._purge(table)

    def take(self, key: str) -> ConversationEntry | None:
        """Remove and return the entry for a conversation key (the lease).

        Args:
            key: A :func:`conversation_key`.

        Returns:
            The entry, or ``None`` when absent or expired.
        """
        return self._take(self._entries, key)

    def put(self, key: str, entry: ConversationEntry) -> None:
        """Store (or replace) the entry for a conversation key.

        Args:
            key: The key the *next* request of the conversation will compute.
            entry: The session holding the conversation.
        """
        self._put(self._entries, key, entry)

    def take_response(self, response_id: str) -> ConversationEntry | None:
        """Remove and return the entry for a Responses API response id.

        Args:
            response_id: The ``previous_response_id`` a client chains from.

        Returns:
            The entry, or ``None`` when unknown or expired.
        """
        return self._take(self._responses, response_id)

    def put_response(self, response_id: str, entry: ConversationEntry) -> None:
        """Store the entry for a Responses API response id.

        Args:
            response_id: The id of the response the gateway just produced.
            entry: The session holding the conversation.
        """
        self._put(self._responses, response_id, entry)

    def has_response(self, response_id: str) -> bool:
        """Whether a live entry exists for a response id (does not take it).

        Args:
            response_id: A Responses API response id.

        Returns:
            ``True`` when :meth:`take_response` would currently succeed.
        """
        self._purge(self._responses)
        if self._is_poisoned(self._responses, response_id):
            return False
        entry = self._responses.get(response_id)
        return entry is not None and not self._expired(entry, self._clock())

    def rename_response(self, old_id: str, new_id: str) -> bool:
        """Move a response-id entry to a new id (no session state changes).

        Args:
            old_id: The current response id.
            new_id: The id the entry is stored under afterwards.

        Returns:
            ``True`` when an entry was moved.
        """
        self._purge(self._responses)
        entry = self._responses.pop(old_id, None)
        if entry is None or self._expired(entry, self._clock()):
            return False
        self._put(self._responses, new_id, entry)
        return True

    def clear(self) -> None:
        """Forget every entry (and poisoned key) in both namespaces."""
        self._entries.clear()
        self._responses.clear()
        for poisoned in self._poisoned.values():
            poisoned.clear()

    def __len__(self) -> int:
        """Number of live conversation-key entries (response ids excluded)."""
        self._purge(self._entries)
        return len(self._entries)

    def response_count(self) -> int:
        """Number of live response-id entries."""
        self._purge(self._responses)
        return len(self._responses)
