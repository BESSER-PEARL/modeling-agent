"""Reply translation: failures on one user's own key stay with that user."""
import pytest

from conversation import reply_language
from llm import byok_config


@pytest.fixture(autouse=True)
def _clean_state():
    reply_language._reset_state()
    yield
    reply_language._reset_state()


def test_a_failing_own_key_does_not_pause_translation_for_shared_users(monkeypatch):
    """A student whose own key had run out of credit made every user on the
    server's key get English replies for the next 60 seconds."""
    calls = []

    def predict(prompt):
        calls.append(byok_config.get_current())
        if byok_config.get_current() is not None:
            raise RuntimeError("401 invalid api key")
        return '{"texts": ["Hola"]}'

    monkeypatch.setattr(reply_language, "_predict_json", predict)
    token = byok_config.current_byok.set(byok_config.BYOKConfig(provider="openai", api_key="sk-bad"))
    try:
        assert reply_language.translate_texts(["Hello"], "es") == ["Hello"]
    finally:
        byok_config.current_byok.reset(token)

    assert reply_language.translate_texts(["Hello"], "es") == ["Hola"]
    assert len(calls) == 2
