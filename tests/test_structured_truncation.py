"""Truncated structured output: retry once with the concise instruction.

``beta.chat.completions.parse`` raises ``openai.LengthFinishReasonError`` on
``finish_reason == "length"`` instead of returning the completion. Before the
fix the concise-retry branch never ran, the retry re-sent the same prompt and
the truncated call's (billed) usage was never recorded.
"""

from types import SimpleNamespace

import openai
import pytest
from openai.types import CompletionUsage
from pydantic import BaseModel

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from common.errors import LLMPredictionError, non_recoverable_cause
from llm import tracking


class _Spec(BaseModel):
    name: str


def _truncation():
    usage = CompletionUsage(prompt_tokens=1000, completion_tokens=4000, total_tokens=5000)
    return openai.LengthFinishReasonError(completion=SimpleNamespace(usage=usage))


def _ok():
    message = SimpleNamespace(parsed=_Spec(name="Book"), content='{"name":"Book"}', refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=1000, completion_tokens=10, total_tokens=1010),
    )


class _LLM:
    name = "gpt-4o-mini"

    def __init__(self, outcomes):
        self.requests = []
        outcomes = list(outcomes)

        def parse(**kwargs):
            self.requests.append(kwargs)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        self.client = SimpleNamespace(
            beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))),
        )


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    tracker = tracking.TokenTracker()
    monkeypatch.setattr(tracking, "get_tracker", lambda: tracker)
    return tracker


def test_truncation_retries_with_concise_instruction_and_records_usage(_isolated):
    llm = _LLM([_truncation(), _ok()])
    handler = ClassDiagramHandler(llm)

    result = handler.predict_structured("Create a Book class", _Spec)

    assert result.name == "Book"
    assert len(llm.requests) == 2
    assert "Be CONCISE" not in llm.requests[0]["messages"][-1]["content"]
    assert "Be CONCISE" in llm.requests[1]["messages"][-1]["content"]
    # Both calls are billed: the truncated one included.
    assert _isolated.summary()["completion_tokens"] == 4010
    assert _isolated.summary()["call_count"] == 2


def test_repeated_truncation_fails_fast_with_cause():
    llm = _LLM([_truncation(), _truncation(), _ok()])
    handler = ClassDiagramHandler(llm)

    with pytest.raises(LLMPredictionError) as info:
        handler.predict_structured("Create a Book class", _Spec, max_retries=2)

    assert len(llm.requests) == 2
    # The cause stays attached so complete-system generation skips its fallback.
    assert isinstance(non_recoverable_cause(info.value), openai.LengthFinishReasonError)


# ---------------------------------------------------------------------------
# A key without Structured Outputs: the JSON-mode fallback
# ---------------------------------------------------------------------------
# An Anthropic or Mistral user's diagram hit the token cap: the cut-off JSON
# failed validation as "malformed", and the concise retry an OpenAI user gets
# never ran.

_CUT_OFF = '{"name": "Bo'


def _anthropic_reply(text, stop_reason):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=4000,
                            cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                           usage=usage, stop_reason=stop_reason)


def _openai_reply(text, finish_reason):
    message = SimpleNamespace(content=text, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=CompletionUsage(prompt_tokens=1000, completion_tokens=4000, total_tokens=5000),
    )


@pytest.fixture
def byok_replies(monkeypatch):
    """Activate a user's key whose provider answers with the queued replies."""
    import anthropic

    from llm import byok

    requests, tokens = [], []

    def _activate(provider, replies):
        replies = list(replies)

        def create(**kwargs):
            requests.append(kwargs)
            return replies.pop(0)

        completions = SimpleNamespace(create=create)
        monkeypatch.setattr(anthropic, "Anthropic", lambda **_: SimpleNamespace(
            messages=SimpleNamespace(create=create)))
        monkeypatch.setattr(openai, "OpenAI", lambda **_: SimpleNamespace(
            chat=SimpleNamespace(completions=completions)))
        tokens.append(byok.set_current(provider, "user-key"))
        return requests

    yield _activate
    for token in reversed(tokens):
        byok.reset_current(token)


def _user_text(request):
    content = request["messages"][-1]["content"]
    return content if isinstance(content, str) else content[0]["text"]


@pytest.mark.parametrize("provider, cut_off, ok", [
    ("anthropic", _anthropic_reply(_CUT_OFF, "max_tokens"), _anthropic_reply('{"name": "Book"}', "end_turn")),
    ("mistral", _openai_reply(_CUT_OFF, "length"), _openai_reply('{"name": "Book"}', "stop")),
])
def test_fallback_truncation_retries_with_concise_instruction(_isolated, byok_replies, provider, cut_off, ok):
    requests = byok_replies(provider, [cut_off, ok])
    handler = ClassDiagramHandler(SimpleNamespace(name="gpt-4o-mini", client=None))

    result = handler.predict_structured("Create a Book class", _Spec, model="gpt-4o-mini")

    assert result.name == "Book"
    assert len(requests) == 2
    assert "Be CONCISE" not in _user_text(requests[0])
    assert "Be CONCISE" in _user_text(requests[1])
    assert _isolated.summary()["call_count"] == 2


def test_fallback_repeated_truncation_says_it_was_cut_off(_isolated, byok_replies):
    from common.errors import partial_result_reason

    requests = byok_replies("anthropic", [_anthropic_reply(_CUT_OFF, "max_tokens")] * 3)
    handler = ClassDiagramHandler(SimpleNamespace(name="gpt-4o-mini", client=None))

    with pytest.raises(LLMPredictionError) as info:
        handler.predict_structured("Create a Book class", _Spec, model="gpt-4o-mini")

    assert len(requests) == 2
    assert "cut off" in partial_result_reason(info.value)


def test_free_text_reply_at_the_cap_is_still_returned(_isolated, byok_replies):
    # A reasoning pass or chat answer cut short is still usable text.
    from llm.provider import LLMProvider

    byok_replies("anthropic", [_anthropic_reply("A long design rationale", "max_tokens")])

    text = LLMProvider(SimpleNamespace(name="gpt-4o-mini", client=None)).complete(
        "Plan it", model="gpt-4o-mini",
    )

    assert text == "A long design rationale"


def _server_llm_answering(reply):
    completions = SimpleNamespace(create=lambda **_: reply)
    return SimpleNamespace(name="gpt-4o-mini", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))


@pytest.mark.parametrize("filename, content", [
    ("big.png", b"\x89PNG\r\n\x1a\n"),
    ("big.puml", b"@startuml\nclass Book\n@enduml\n"),
])
def test_file_conversion_cut_off_at_the_cap_asks_for_a_smaller_part(filename, content):
    """A large diagram file whose JSON hit the token cap was answered with
    'make sure the image contains a clear UML diagram' or 'the AI model
    encountered an error', which cannot help: the file was too big for one answer."""
    import base64

    from ingestion.file_conversion_handler import convert_file_to_diagram_spec
    from llm.provider import LLMProvider

    provider = LLMProvider(_server_llm_answering(_openai_reply(_CUT_OFF, "length")))

    result = convert_file_to_diagram_spec(
        base64.b64encode(content).decode(),
        filename,
        llm_predict=lambda prompt: provider.complete(prompt, model="gpt-4o-mini", json_mode=True),
        llm_vision_predict=provider.vision,
    )

    assert result["action"] == "agent_error"
    assert "smaller" in result["message"]
