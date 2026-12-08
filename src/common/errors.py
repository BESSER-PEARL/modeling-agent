"""Unified error handling for the modeling agent.

Consolidates error classification, recovery hints, and response building
that was previously split between base_handler.py and execution.py.
"""

import logging
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class LLMPredictionError(Exception):
    """Raised when the LLM fails to produce a usable response after retries."""

    pass


class OutputTruncated(LLMPredictionError):
    """A structured or JSON-mode reply hit the completion cap (the call is
    still billed). From ``parse()`` the SDK's ``LengthFinishReasonError`` is
    the ``__cause__``."""


class ModelRefusal(LLMPredictionError):
    """The model declined the request (safety refusal or content filter).

    It arrives as a successful response, so no retry layer sees an error, and
    the same prompt is declined again: callers must not retry it.
    """

    def __init__(
        self,
        provider: str,
        category: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.provider = provider
        self.category = category
        self.detail = detail
        super().__init__(f"{provider} model declined the request (category={category or 'unspecified'})")

    def user_message(self) -> str:
        """Polite, user-facing explanation (no raw model output)."""
        reason = f" (safety category: {self.category.replace('_', ' ')})" if self.category else ""
        return (
            f"The AI model declined this request{reason}. Please try rephrasing "
            "it, or switch to a different model in the assistant settings."
        )


class ImagesNotSupported(LLMPredictionError):
    """The provider rejected the image input (an HTTP 400 about the image),
    most often because the model cannot read images. ``reason`` is the
    provider's error text."""

    def __init__(self, model: str, reason: str = "") -> None:
        self.model = model
        self.reason = reason
        super().__init__(f"{model} rejected the image request" + (f": {reason}" if reason else ""))

    def user_message(self) -> str:
        return (
            f"The AI model ({self.model}) can't read this image: the provider "
            "rejected the image input. Try a smaller PNG or JPEG, or describe "
            "the diagram in text."
        )


class EngineError(LLMPredictionError):
    """The assistant engine (the user's installed AI command-line tool,
    ``llm.cli_engine``) could not answer. ``user_message`` says what to do;
    the tool's own output stays in ``detail`` (logs only)."""

    # Machine-readable state for the editor (``engineStatus`` on the reply),
    # in the desktop app's engine-state vocabulary; None: no user action helps.
    status: str | None = None

    def __init__(self, label: str, detail: str = "", *, hint: str = "", engine: str = "") -> None:
        self.label = label
        self.detail = detail
        self.hint = hint
        self.engine = engine
        super().__init__(f"{label}: {type(self).__name__}" + (f": {detail[:500]}" if detail else ""))

    def user_message(self) -> str:
        return f"{self.label} could not answer. {self.hint}".strip()


class EngineNotInstalled(EngineError):
    """The engine's command was not found or cannot be run."""

    status = "not-installed"

    def user_message(self) -> str:
        return (f"The assistant is set to use {self.label}, but it was not found on this computer. {self.hint}").strip()


class EngineNotSignedIn(EngineError):
    """The engine's command runs but is not signed in (or its key was refused)."""

    status = "needs-sign-in"

    def user_message(self) -> str:
        return f"{self.label} is not signed in. {self.hint}".strip()


class EngineRateLimited(EngineError):
    """The account behind the engine hit a rate or usage limit."""

    status = "rate-limited"

    def user_message(self) -> str:
        return (
            f"{self.label} reached a usage or rate limit of your account. Wait a while "
            "and send your message again, or choose another assistant engine in Settings."
        )


class EngineTimeout(EngineError):
    """The engine's command did not answer in time (it was stopped)."""


class EngineFailed(EngineError):
    """The engine's command failed for another reason (see ``detail``)."""


# Engine errors the user has to act on: a retry cannot fix them.
_ENGINE_FAULTS = (EngineNotInstalled, EngineNotSignedIn, EngineRateLimited)


def engine_fault(error: BaseException | None) -> EngineError | None:
    """The engine error in *error*'s cause/context chain that needs the user
    (not installed, not signed in, rate-limited), else None."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, _ENGINE_FAULTS):
            return error
        error = error.__cause__ or error.__context__
    return None


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def raise_if_anthropic_refusal(message: Any) -> None:
    """Raise :class:`ModelRefusal` when an Anthropic message has ``stop_reason == "refusal"``."""
    if _field(message, "stop_reason") != "refusal":
        return
    details = _field(message, "stop_details")
    raise ModelRefusal(
        "anthropic",
        _field(details, "category"),
        _field(details, "explanation"),
    )


def raise_if_openai_refusal(choice: Any) -> None:
    """Raise :class:`ModelRefusal` for an OpenAI choice carrying ``message.refusal``
    or stopped by the content filter (``finish_reason == "content_filter"``)."""
    refusal = _field(_field(choice, "message"), "refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise ModelRefusal("openai", detail=refusal.strip())
    if _field(choice, "finish_reason") == "content_filter":
        raise ModelRefusal("openai", category="content_filter")


# Provider errors that a retry or a degraded re-generation cannot fix: the
# same request fails again, so they must reach the user instead. A timeout
# reaches here only after the client's own retries, so another call waits again.
_NON_RECOVERABLE_ERRORS = frozenset(
    {
        "RateLimitError",
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "LengthFinishReasonError",
        "EngineNotInstalled",
        "EngineNotSignedIn",
        "EngineRateLimited",
        "APITimeoutError",
    }
)


def non_recoverable_cause(error: BaseException | None) -> BaseException | None:
    """The provider error in *error*'s cause/context chain listed in
    ``_NON_RECOVERABLE_ERRORS`` (it may be wrapped in LLMPredictionError), else None."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ in _NON_RECOVERABLE_ERRORS:
            return error
        error = error.__cause__ or error.__context__
    return None


def is_key_rejection(error: BaseException | None) -> bool:
    """Whether *error*'s cause/context chain holds a provider refusing the
    credentials (HTTP 401 or 403)."""
    return type(non_recoverable_cause(error)).__name__ in {
        "AuthenticationError",
        "PermissionDeniedError",
    }


def ran_on_server_key(error: BaseException | None) -> bool:
    """Whether *error*'s cause/context chain holds a call the server key made in
    place of the user's key (``LLMProvider``'s image fallback marks it)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(error, "server_key_fallback", False):
            return True
        error = error.__cause__ or error.__context__
    return False


SERVER_IMAGE_FALLBACK_MESSAGE = (
    "Your AI provider can't read images, so this request went to the shared AI "
    "service, which is unavailable right now. Try again later, or describe the "
    "image in text."
)
REJECTED_KEY_MESSAGE = (
    "The AI provider rejected your API key. Open the key icon in the assistant "
    "to check or replace it, then send your message again."
)
RATE_LIMITED_KEY_MESSAGE = (
    "Your API key hit its rate limit at the AI provider. Wait a minute and send your "
    "message again, or open the key icon in the assistant to use a different key."
)
EXHAUSTED_KEY_MESSAGE = (
    "Your API key has run out of credit or reached its spending limit at the AI "
    "provider. Add credit in your provider account, or open the key icon in the "
    "assistant to use a different key, then send your message again."
)


class ErrorCode(str, Enum):
    """Error taxonomy for the modeling agent."""

    GENERATION_ERROR = "generation_error"
    PARSE_ERROR = "parse_error"
    LLM_FAILURE = "llm_failure"
    VALIDATION_ERROR = "validation_error"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    AUTH_ERROR = "auth_error"
    CONTEXT_ERROR = "context_error"
    SCHEMA_ERROR = "schema_error"
    UNSUPPORTED = "unsupported"
    PREREQUISITE_MISSING = "prerequisite_missing"
    HANDLER_MISSING = "handler_missing"
    GENERATION_HANDLER_ERROR = "generation_handler_error"
    MODEL_REFUSAL = "model_refusal"
    OUTPUT_TRUNCATED = "output_truncated"
    INPUT_TOO_LONG = "input_too_long"
    USAGE_CAP = "usage_cap"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Unified recovery hints
# ---------------------------------------------------------------------------
# Merged from base_handler._ERROR_RECOVERY and execution._get_recovery_hint.
# Each entry carries a user-facing message, a recovery suggestion, and a
# retryable flag.

_RECOVERY_HINTS: dict[str, dict[str, Any]] = {
    # --- from base_handler._ERROR_RECOVERY ---
    "llm_failure": {
        "message": "The AI service is temporarily unavailable.",
        "recovery": "try again",
        "retryable": True,
    },
    "parse_error": {
        "message": "I had trouble structuring that response.",
        "recovery": "try rephrasing your request more specifically",
        "retryable": True,
    },
    "validation_error": {
        "message": "The generated model had structural issues.",
        "recovery": "try simplifying your request",
        "retryable": True,
    },
    "timeout": {
        "message": "That request was too complex to process in time.",
        "recovery": "try breaking it into smaller steps",
        "retryable": True,
    },
    "schema_error": {
        "message": "The response format was unexpected.",
        "recovery": "try again with a simpler description",
        "retryable": True,
    },
    "context_error": {
        "message": "I couldn't find the diagram or element you're referring to.",
        "recovery": "make sure you have an active diagram open",
        "retryable": False,
    },
    "generation_error": {
        "message": "Something went wrong during generation.",
        "recovery": "try rephrasing your request",
        "retryable": True,
    },
    "unsupported": {
        "message": "This operation is not supported for this diagram type.",
        "recovery": "check the documentation for supported operations",
        "retryable": False,
    },
    "rate_limit": {
        "message": "The AI service is currently busy.",
        "recovery": "wait a moment and try again",
        "retryable": True,
    },
    "auth_error": {
        "message": "The AI service is temporarily unavailable.",
        "recovery": "try again later",
        "retryable": False,
    },
    # --- from execution._get_recovery_hint (additions not in base_handler) ---
    "prerequisite_missing": {
        "message": "A required diagram is missing.",
        "recovery": "create the required diagram first",
        "retryable": False,
    },
    "handler_missing": {
        "message": "This diagram type is not yet supported.",
        "recovery": "this diagram type is not yet supported",
        "retryable": False,
    },
    "generation_handler_error": {
        "message": "Code generation encountered an error.",
        "recovery": "try regenerating — if it persists, check the model for issues",
        "retryable": True,
    },
    "model_refusal": {
        "message": "The AI model declined this request.",
        "recovery": "try rephrasing it, or switch to a different model",
        "retryable": False,
    },
    "output_truncated": {
        "message": "The AI model's answer was too long and got cut off.",
        "recovery": "try breaking it into smaller steps",
        "retryable": True,
    },
    "input_too_long": {
        "message": "The request was too long for the AI model.",
        "recovery": "try a shorter request, or split a large model into smaller parts",
        "retryable": False,
    },
    "usage_cap": {
        "message": "This chat has reached its usage limit on the shared AI service for now.",
        "recovery": "wait and try again later",
        "retryable": True,
    },
    "unknown": {
        "message": "Something went wrong.",
        "recovery": "try rephrasing your request",
        "retryable": True,
    },
}


def get_recovery_hint(error_code: ErrorCode) -> dict[str, Any]:
    """Get the recovery hint for a given error code."""
    return _RECOVERY_HINTS.get(error_code.value, _RECOVERY_HINTS["unknown"])


_TRUNCATION_ERRORS = frozenset({"OutputTruncated", "LengthFinishReasonError"})
# How OpenAI, Anthropic and Mistral word a prompt over the model's context window.
_INPUT_TOO_LONG_TEXTS = ("context_length_exceeded", "prompt is too long", "maximum context length")


def _provider_error_code(error: BaseException | None) -> ErrorCode | None:
    """The code of a provider failure in *error*'s cause/context chain, read
    from the SDK class name and HTTP status (``common`` cannot import the SDKs)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        name = type(error).__name__
        if name in _TRUNCATION_ERRORS:
            return ErrorCode.OUTPUT_TRUNCATED
        if name == "APITimeoutError":
            return ErrorCode.TIMEOUT
        status = getattr(error, "status_code", None)
        if name in {"APIConnectionError", "InternalServerError"} or (isinstance(status, int) and status >= 500):
            return ErrorCode.LLM_FAILURE
        if name == "BadRequestError" and any(t in str(error).lower() for t in _INPUT_TOO_LONG_TEXTS):
            return ErrorCode.INPUT_TOO_LONG
        error = error.__cause__ or error.__context__
    return None


def classify_error(error: Exception) -> ErrorCode:
    """Classify an exception into an ErrorCode.

    Consolidates _classify_error from both base_handler.py and execution.py.

    Classification priority:
    1. A provider failure in the cause chain (outage, timeout, truncation,
       over-long prompt), by SDK class name and HTTP status
    2. Exception class name matching
    3. Error message string matching (fallback)
    """
    if isinstance(error, ModelRefusal):
        return ErrorCode.MODEL_REFUSAL
    fault = engine_fault(error)
    if fault is not None:
        return ErrorCode.RATE_LIMIT if isinstance(fault, EngineRateLimited) else ErrorCode.AUTH_ERROR
    if is_key_rejection(error):
        return ErrorCode.AUTH_ERROR
    provider_code = _provider_error_code(error)
    if provider_code is not None:
        return provider_code

    err_name = type(error).__name__.lower()
    err_msg = str(error).lower()

    # SDK class names first: provider messages mention "api" / "openai"
    # and would otherwise be read as a generic LLM failure.
    if "rate" in err_name and "limit" in err_name:
        return ErrorCode.RATE_LIMIT
    if "auth" in err_name:
        return ErrorCode.AUTH_ERROR

    # Timeout detection (both files check this)
    if "timeout" in err_name or "timeout" in err_msg or "timed out" in err_msg:
        return ErrorCode.TIMEOUT

    # Parse / JSON errors (both files check this)
    if "parse" in err_name or "json" in err_name or "parse" in err_msg or "decode" in err_msg:
        return ErrorCode.PARSE_ERROR

    # Validation / schema errors (base_handler also checks "schema")
    if "validation" in err_name or "validation" in err_msg or "invalid" in err_msg or "schema" in err_msg:
        return ErrorCode.VALIDATION_ERROR

    # LLM-specific exception class (base_handler checks isinstance)
    if isinstance(error, LLMPredictionError):
        return ErrorCode.LLM_FAILURE

    # LLM / API errors detected by message content (execution checks this)
    if any(kw in err_msg for kw in ("openai", "llm", "rate limit", "api")):
        return ErrorCode.LLM_FAILURE

    # Auth errors
    if "unauthorized" in err_msg or "forbidden" in err_msg or "api_key" in err_msg or "invalid_api_key" in err_msg:
        return ErrorCode.AUTH_ERROR

    # Default: base_handler used generation_error, execution used unknown.
    # Use UNKNOWN for the unified version — callers can override if needed.
    return ErrorCode.UNKNOWN


# Why a generation fell back to a partial result, in words for the user; never
# the raw error, which can carry provider details.
_PARTIAL_REASONS: dict[ErrorCode, str] = {
    ErrorCode.TIMEOUT: "the AI model took too long to answer",
    ErrorCode.PARSE_ERROR: "the AI model's answer was incomplete or malformed",
    ErrorCode.VALIDATION_ERROR: "the AI model's answer was incomplete or malformed",
    ErrorCode.SCHEMA_ERROR: "the AI model's answer was incomplete or malformed",
    ErrorCode.LLM_FAILURE: "I couldn't get a complete answer from the AI service",
}
_TRUNCATED_REASON = "the AI model's answer was cut off before it was complete"
_PARTIAL_REASON_DEFAULT = "something went wrong while I was putting the full diagram together"


def partial_result_reason(error: BaseException | None) -> str:
    """Why the full generation failed, as a clause that follows "because"."""
    seen = set()
    cause = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if type(cause).__name__ in _TRUNCATION_ERRORS:
            return _TRUNCATED_REASON
        cause = cause.__cause__ or cause.__context__
    if not isinstance(error, Exception):
        return _PARTIAL_REASON_DEFAULT
    return _PARTIAL_REASONS.get(classify_error(error), _PARTIAL_REASON_DEFAULT)


def build_error_response(
    error_code: ErrorCode,
    message: str = "",
    *,
    diagram_type: str = "",
    details: str = "",
    retryable: bool | None = None,
    operation: dict | None = None,
) -> dict[str, Any]:
    """Build a standardized error response payload.

    Replaces both:
    - base_handler._error_response()
    - execution._build_error_payload()

    The response uses ``"action": "assistant_message"`` to match what the
    frontend expects.
    """
    recovery = _RECOVERY_HINTS.get(error_code.value, _RECOVERY_HINTS["unknown"])

    if retryable is None:
        retryable = recovery.get("retryable", True)

    effective_message = message or recovery.get("message", "Something went wrong. Please try again.")
    if details:
        effective_message = f"{effective_message} {details}".strip()

    payload: dict[str, Any] = {
        "action": "assistant_message",
        "error": True,
        "errorCode": error_code.value,
        "message": effective_message,
        "suggestedRecovery": recovery.get("recovery", "Try rephrasing your request."),
        "retryable": retryable,
        "diagramType": diagram_type,
    }

    if operation is not None:
        payload["operation"] = {
            "type": operation.get("type"),
            "diagramType": operation.get("diagramType"),
            "mode": operation.get("mode"),
        }

    return payload
