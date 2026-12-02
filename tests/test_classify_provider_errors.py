"""Provider outages, timeouts, truncation and an over-long prompt get the right advice.

classify_error read only the message text, so a network outage or a 500 told
the user to "try rephrasing your request" (and the Try again chip resent it into
the same outage), a context-length 400 said "the generated model had structural
issues", and a truncated reply said the service was unavailable.
"""

import httpx
import openai
import pytest

from common.errors import (
    ErrorCode,
    LLMPredictionError,
    OutputTruncated,
    classify_error,
    get_recovery_hint,
)

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _status(sdk_class, status, message, body=None):
    return sdk_class(message, response=httpx.Response(status, request=_REQUEST), body=body)


def _wrapped(error):
    """As the handlers raise it: an LLMPredictionError with the SDK error as cause."""
    try:
        raise LLMPredictionError(f"LLM call failed: {error}") from error
    except LLMPredictionError as exc:
        return exc


_CONTEXT_BODY = {"error": {
    "message": "This model's maximum context length is 128000 tokens. However, your "
               "messages resulted in 130512 tokens. Please reduce the length of the messages.",
    "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
}}

CASES = [
    ("connection", openai.APIConnectionError(request=_REQUEST), ErrorCode.LLM_FAILURE),
    ("server_500", _status(openai.InternalServerError, 500, "Error code: 500 - upstream"), ErrorCode.LLM_FAILURE),
    ("gateway_502", _status(openai.APIStatusError, 502, "Error code: 502 - bad gateway"), ErrorCode.LLM_FAILURE),
    ("timeout", openai.APITimeoutError(request=_REQUEST), ErrorCode.TIMEOUT),
    ("truncated", OutputTruncated("JSON reply truncated at max_tokens=8192"), ErrorCode.OUTPUT_TRUNCATED),
    ("context_length", _status(openai.BadRequestError, 400, f"Error code: 400 - {_CONTEXT_BODY}",
                               body=_CONTEXT_BODY), ErrorCode.INPUT_TOO_LONG),
]


@pytest.mark.parametrize("error, expected", [(e, c) for _, e, c in CASES], ids=[n for n, _, _ in CASES])
def test_provider_error_gets_its_own_code(error, expected):
    assert classify_error(error) == expected


@pytest.mark.parametrize("error, expected", [(e, c) for _, e, c in CASES], ids=[n for n, _, _ in CASES])
def test_a_wrapped_provider_error_keeps_its_code(error, expected):
    assert classify_error(_wrapped(error)) == expected


@pytest.mark.parametrize("error", [e for _, e, _ in CASES], ids=[n for n, _, _ in CASES])
def test_the_advice_never_asks_to_rephrase(error):
    hint = get_recovery_hint(classify_error(error))
    assert "rephras" not in hint["recovery"]
    assert "structural" not in hint["message"]


def test_a_plain_bad_request_keeps_its_old_code():
    error = _status(openai.BadRequestError, 400, "Error code: 400 - Invalid value for 'temperature'")
    assert classify_error(error) == ErrorCode.VALIDATION_ERROR
