"""The LLM usage of the turn being handled, reported to the editor as ``llmUsage``.

Every LLM call records its tokens through ``TokenTracker.record``; while a
turn is open in the current context, that also adds them to the turn's
:class:`TurnUsage`. A turn is opened per incoming event object
(``session_helpers.begin_turn_usage``, from the first transition hook and the
state preamble; matched by identity, see :class:`TurnUsage`) in the context
BAF runs that event's transitions and state body in; the thread pool of a parallel plan copies that context, so its calls
count too. The reply choke point (``session_helpers._send_to_session``) stamps
the running totals on the turn's terminal replies.

Totals are only as exact as what is recorded: a call through BAF's RAG
engine has no usage, so its tokens are the tracker's estimate
(``TokenTracker.record_estimate``). Not counted at all: Whisper
speech-to-text (``user_voice``) and the RAG engine's query embedding.
"""

import contextvars
import threading
import weakref
from typing import Any

from llm.byok_config import get_current

# The provider of a call on the server's shared client (the one SDK it uses).
SERVER_PROVIDER = "openai"


class TurnUsage:
    """Token totals of one turn's LLM calls, per (provider, model).

    *event* is the turn's key, compared by identity (``is``), never by
    ``id()``: CPython reuses the id of a freed object, so the next event
    could inherit a finished turn's totals. A weak reference is held when the
    object takes one, so the turn never keeps its event alive; a freed event
    then matches nothing."""

    def __init__(self, event: Any) -> None:
        try:
            self._event = weakref.ref(event)
        except TypeError:  # str, int, ... (tests): no weak reference, held as is
            self._event = lambda: event
        self._lock = threading.Lock()
        # (provider, model) -> [input, output, cached tokens, cost USD or None
        # once a call had no price], in first-call order.
        self._per_model: dict[tuple[str, str], list] = {}

    def belongs_to(self, event: Any) -> bool:
        """True when this is the turn of *event* (the same object)."""
        return self._event() is event

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        model: str,
        provider: str,
        cached_tokens: int = 0,
        cost_usd: float | None = None,
    ) -> None:
        """Add one call; *cost_usd* None means the model has no price."""
        with self._lock:
            totals = self._per_model.setdefault((provider, model), [0, 0, 0, 0.0])
            totals[0] += max(int(input_tokens or 0), 0)
            totals[1] += max(int(output_tokens or 0), 0)
            totals[2] += max(int(cached_tokens or 0), 0)
            totals[3] = None if cost_usd is None or totals[3] is None else totals[3] + cost_usd

    def snapshot(self) -> dict[str, Any] | None:
        """``{"model", "provider", "inputTokens", "outputTokens", "cachedTokens",
        "costUsd"}``: the totals of every call so far, named after the model
        that used the most tokens (the first one on a tie); None before the
        turn's first call. ``costUsd`` is absent when a call had no price, and
        ``models`` lists each model's own totals when more than one served."""
        with self._lock:
            if not self._per_model:
                return None
            (provider, model), _ = max(
                self._per_model.items(),
                key=lambda item: item[1][0] + item[1][1],
            )
            rows = [_usage(p, m, t) for (p, m), t in self._per_model.items()]
            costs = [t[3] for t in self._per_model.values()]
            totals = [sum(t[i] for t in self._per_model.values()) for i in range(3)]
            snapshot = _usage(provider, model, totals + [None if None in costs else sum(costs)])
            if len(rows) > 1:
                snapshot["models"] = rows
            return snapshot


def _usage(provider: str, model: str, totals: list) -> dict[str, Any]:
    usage = {
        "model": model,
        "provider": provider,
        "inputTokens": totals[0],
        "outputTokens": totals[1],
        "cachedTokens": totals[2],
    }
    if totals[3] is not None:
        usage["costUsd"] = round(totals[3], 6)
    return usage


_current: "contextvars.ContextVar[TurnUsage | None]" = contextvars.ContextVar(
    "turn_usage",
    default=None,
)


def begin_turn(event: Any) -> TurnUsage:
    """Open the turn of *event* (the incoming event object) in the current
    context, or return it when it is already the open one (the hook and the
    state body of one event)."""
    usage = _current.get()
    if usage is None or not usage.belongs_to(event):
        usage = TurnUsage(event)
        _current.set(usage)
    return usage


def current_turn() -> TurnUsage | None:
    return _current.get()


def end_turn() -> None:
    """Close the open turn in the current context (tests)."""
    _current.set(None)


def record_call(
    input_tokens: int,
    output_tokens: int,
    model: str,
    *,
    provider: str | None = None,
    cached_tokens: int = 0,
    cost_usd: float | None = None,
) -> None:
    """Add one call to the open turn, if any: on *provider* when given, else
    on the user's provider when a BYOK key is active, else on the server's.
    *cost_usd* is None for a model with no price."""
    usage = _current.get()
    if usage is None:
        return
    if provider is None:
        cfg = get_current()
        provider = cfg.provider if cfg is not None else SERVER_PROVIDER
    usage.add(
        input_tokens, output_tokens, model=model, provider=provider, cached_tokens=cached_tokens, cost_usd=cost_usd
    )
