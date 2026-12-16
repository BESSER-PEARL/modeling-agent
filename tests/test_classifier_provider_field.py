"""The Spec-Driven run's provider comes from the session, not from the classifier.

``UnifiedClassification.provider`` asked the model to fill a field it was told
to leave at its default ("Leave at the default."), and the generation code then
sent that value as the run's provider: a stray ``"openai"`` from the model
changed the run's suggested provider, and an armed OpenAI key was ignored. The
field also cost schema and output tokens on every classified message.
"""

import pytest

from llm import byok
from tests.conftest import FakeSession
from tests.test_smart_generation_handler_gate import _baf_stub, _gen_handler, _make_request  # noqa: F401


def test_the_classifier_schema_has_no_provider_field():
    from routing.unified_classifier import UnifiedClassification

    assert "provider" not in UnifiedClassification.model_json_schema()["properties"]


def _run_trigger(monkeypatch, verdict_fields):
    gen_mod = _gen_handler()
    from routing.unified_classifier import UnifiedClassification

    verdict = UnifiedClassification.model_validate({
        "intent": "generation_intent",
        "generation_route": "smart",
        "refined_instructions": "Build a Rails 7 API for the Library domain.",
        "reason": "user named rails",
        **verdict_fields,
    })

    class _FakeProvider:
        def parse(self, *, messages, schema, temperature, max_tokens):
            return verdict

    monkeypatch.setattr(gen_mod, "_get_llm_provider", lambda: _FakeProvider(), raising=False)
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))
    trigger = gen_mod.handle_generation_request(session, _make_request("continue with the generation"))
    assert trigger["action"] == "trigger_smart_generator"
    return trigger


def test_a_provider_the_model_writes_does_not_reach_the_run(monkeypatch):
    # A JSON-mode answer that fills the old field anyway.
    trigger = _run_trigger(monkeypatch, {"provider": "openai"})

    assert trigger["provider"] == "anthropic"


@pytest.mark.parametrize("key_provider, suggested", [
    ("openai", "openai"),
    ("anthropic", "anthropic"),
    ("mistral", "anthropic"),  # not a provider the run's suggestion takes
])
def test_the_run_suggests_the_provider_of_the_users_key(monkeypatch, key_provider, suggested):
    token = byok.set_current(key_provider, "sk-test-not-a-real-key")
    try:
        trigger = _run_trigger(monkeypatch, {})
    finally:
        byok.reset_current(token)

    assert trigger["provider"] == suggested
