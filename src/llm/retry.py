"""
LLM Retry
---------
Retry-with-exponential-backoff for the *shared* server LLM's raw SDK call.

Under load, transient upstream failures (429 rate-limits, connect timeouts, 5xx)
otherwise surface to the user as "AI service temporarily unavailable". This
module lets the SDK call retry a transient failure a bounded number of times
before any handler ever sees it.

Used by ``app.agent_setup``, which patches the shared OpenAI client's
``chat.completions.create`` / ``beta.chat.completions.parse`` methods with
:func:`with_retry` right after BAF's ``LLM.initialize()`` creates the
client. Every call on the shared client goes through it: BAF's own
``predict`` / ``chat`` / intent classification and every ``llm.provider``
call that does not run on a user's key.

Deliberately NOT retried here:
  * Auth errors (401) / bad request (400) / other 4xx — permanent for the
    current request; retrying would only burn the backoff budget and
    delay the (correct) error.
  * Permanent *billing/quota* failures that masquerade as a 429 —
    ``insufficient_quota`` (a depleted account), ``invalid_api_key``,
    ``account_deactivated``, ``billing_hard_limit_reached``. These arrive
    as ``openai.RateLimitError`` (HTTP 429), so without an explicit code
    check the "429 is transient" rule below would spin on a doomed request
    and, under concurrency, park every worker on a hopeless backoff. Failing
    fast gives an instant, correct "out of quota" error instead.
  * BYOK's per-user client (``byok.BYOKClient``) — a different client
    object entirely, never patched by this module. A user's own key
    failing (or the shared key's retries being exhausted) must still
    reach ``model_operations.py``'s existing rate_limit/auth_error
    handling untouched, so the intentional "add your API key" BYOK
    messaging keeps working.
"""

from __future__ import annotations

import functools
import logging
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------------------
# Backoff schedule — bounded so a live chat never stalls for long.
# ---------------------------------------------------------------------------
MAX_ATTEMPTS = 4  # 1 initial try + up to 3 retries
BASE_DELAY_SECONDS = 0.6  # first retry wait
MAX_DELAY_SECONDS = 6.0  # per-attempt delay cap
JITTER_SECONDS = 0.3  # +/- random jitter to avoid a synchronized thundering herd
# Worst case added latency: 0.6 + 1.2 + 2.4 (+ up to 0.9 jitter) ≈ 5s.


def _retryable_status_code(status_code: Any) -> bool:
    """429 (rate limit) and any 5xx are transient; other 4xx are permanent."""
    try:
        code = int(status_code)
    except (TypeError, ValueError):
        return False
    return code == 429 or code >= 500


def _sdk_exception_types() -> tuple[type[BaseException], ...]:
    """Best-effort import of the OpenAI/Anthropic SDK's transient exception
    classes. Imported lazily/defensively — neither SDK is guaranteed to be
    importable, and this module must not break on import if one is missing.
    """
    exc_types = []
    try:
        import openai

        exc_types += [
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ]
    except Exception:  # pragma: no cover - defensive, SDK optional
        pass
    try:
        import anthropic

        exc_types += [
            anthropic.RateLimitError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
        ]
    except Exception:  # pragma: no cover - defensive, SDK optional
        pass
    return tuple(exc_types)


# OpenAI/Anthropic error codes that are PERMANENT for the current key/account.
# The dangerous one is ``insufficient_quota``: the SDK delivers it as a 429
# ``RateLimitError``, so the "any RateLimitError is transient" rule in
# :func:`is_transient` would otherwise retry a depleted key — and under
# concurrency, every in-flight request parking a worker on a backoff that can
# never succeed is what wedged the box.
_PERMANENT_ERROR_CODES = frozenset(
    {
        "insufficient_quota",
        "invalid_api_key",
        "account_deactivated",
        "billing_hard_limit_reached",
    }
)


def _permanent_error_code(exc: BaseException) -> str | None:
    """Return the permanent OpenAI/Anthropic error *code* carried by *exc*, else None.

    The SDK exposes the structured code on ``exc.code`` or nested in
    ``exc.body['error']['code' | 'type']``; a lowercase substring scan of the
    message is the final fallback so a depleted-quota 429 is still caught if the
    SDK's error shape shifts.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in _PERMANENT_ERROR_CODES:
        return code
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            bcode = err.get("code") or err.get("type")
            if isinstance(bcode, str) and bcode in _PERMANENT_ERROR_CODES:
                return bcode
    msg = str(exc).lower()
    for permanent in _PERMANENT_ERROR_CODES:
        if permanent in msg:
            return permanent
    return None


def _waited_for_reply(exc: BaseException) -> bool:
    """Whether *exc* is a timeout after the connection was made: the upstream
    already had the full read budget, so a retry would wait it out again. A
    connect timeout (``httpx.ConnectTimeout`` as the cause) is cheap and is retried."""
    if "timeout" not in type(exc).__name__.lower():
        return False
    return "ConnectTimeout" not in {type(exc).__name__, type(exc.__cause__).__name__}


def is_transient(exc: BaseException) -> bool:
    """True when *exc* looks like a transient upstream failure worth retrying.

    Retries: rate-limit (429 / ``RateLimitError``), connect timeouts,
    connection errors, and 5xx / ``InternalServerError``.
    Never retries: permanent billing/quota codes (``insufficient_quota`` &c.,
    checked first because they arrive as a 429), a read timeout, auth errors
    (401), bad-request (400), or any other 4xx — and never a successful call,
    since this is only consulted on exception.
    """
    # Permanent billing/quota/auth codes first — these can arrive AS a 429
    # RateLimitError, so they must short-circuit the transient rule below.
    if _permanent_error_code(exc) is not None:
        return False
    # Before the SDK types: APITimeoutError subclasses APIConnectionError.
    if _waited_for_reply(exc):
        return False

    if isinstance(exc, _sdk_exception_types()):
        return True

    # Generic APIStatusError (either SDK) not covered by the explicit list
    # above (e.g. a future subclass): fall back to the HTTP status code.
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        return _retryable_status_code(status_code)

    # Bare socket/timeout errors that don't subclass the SDK hierarchy
    # (e.g. raw httpx/requests errors bubbling through).
    err_name = type(exc).__name__.lower()
    if "timeout" in err_name or "connection" in err_name:
        return True

    return False


def with_retry(func: F, *, label: str = "llm_call") -> F:
    """Wrap *func* so transient upstream failures retry with backoff.

    Returns a new callable with the same signature that behaves exactly
    like *func* on success or on a non-transient error (raised immediately,
    first attempt) — the only difference is observable on a transient
    failure, where it is retried up to :data:`MAX_ATTEMPTS` times.
    """

    @functools.wraps(func)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        attempt = 0
        while True:
            attempt += 1
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                permanent = _permanent_error_code(exc)
                if permanent is not None:
                    # Fail fast: retrying a depleted/invalid key only burns the
                    # backoff budget and, under load, wedges the service.
                    logger.error(
                        "%s: permanent LLM error '%s' — failing fast (no retry): %s",
                        label,
                        permanent,
                        exc,
                    )
                    raise
                if attempt >= MAX_ATTEMPTS or not is_transient(exc):
                    raise
                delay = min(MAX_DELAY_SECONDS, BASE_DELAY_SECONDS * (2 ** (attempt - 1)))
                delay += random.uniform(0, JITTER_SECONDS)
                logger.warning(
                    "%s: transient %s on attempt %d/%d (%s) — retrying in %.2fs",
                    label,
                    type(exc).__name__,
                    attempt,
                    MAX_ATTEMPTS,
                    exc,
                    delay,
                )
                time.sleep(delay)

    return _wrapped  # type: ignore[return-value]


def patch_openai_client_for_retry(client: Any, *, label: str = "llm") -> None:
    """Patch an OpenAI-SDK-compatible ``client``'s network-call methods
    in place so every caller sharing this client benefits transparently.

    Patches ``client.chat.completions.create`` (BAF's calls and
    ``llm.provider``'s ``complete`` / ``stream`` / ``vision``) and
    ``client.beta.chat.completions.parse`` (``llm.provider``'s ``parse``),
    when present.

    Idempotent: safe to call more than once on the same client (e.g. if
    the framework re-initializes the LLM) — already-wrapped methods are
    left alone instead of being wrapped again.
    """
    completions = getattr(getattr(client, "chat", None), "completions", None)
    if completions is not None and hasattr(completions, "create"):
        if not getattr(completions.create, "_llm_retry_wrapped", False):
            wrapped = with_retry(completions.create, label=f"{label}.chat.completions.create")
            wrapped._llm_retry_wrapped = True
            completions.create = wrapped

    beta_completions = getattr(getattr(getattr(client, "beta", None), "chat", None), "completions", None)
    if beta_completions is not None and hasattr(beta_completions, "parse"):
        if not getattr(beta_completions.parse, "_llm_retry_wrapped", False):
            wrapped_parse = with_retry(beta_completions.parse, label=f"{label}.beta.chat.completions.parse")
            wrapped_parse._llm_retry_wrapped = True
            beta_completions.parse = wrapped_parse
