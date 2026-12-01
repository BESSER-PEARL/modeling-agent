"""A voice message is transcribed whatever BESSER_AGENT_STT_LANGUAGE holds."""

import baf
import pytest
from baf.core.agent import Agent
from baf.nlp.speech2text.openai_speech2text import OpenAISpeech2Text

from app import agent_setup


class _Session:
    id = "s"

    def get(self, key, default=None):
        return default


@pytest.mark.parametrize("pin", [None, "fr"])
def test_voice_message_is_transcribed_with_language_pin(monkeypatch, pin):
    """With BESSER_AGENT_STT_LANGUAGE=fr every voice message came out as
    'Error transcribing audio message' and was answered as if the user said it."""
    if pin:
        monkeypatch.setenv("BESSER_AGENT_STT_LANGUAGE", pin)
    else:
        monkeypatch.delenv("BESSER_AGENT_STT_LANGUAGE", raising=False)
    monkeypatch.setattr(OpenAISpeech2Text, "speech2text", lambda self, speech: "bonjour, crée un diagramme")
    agent = Agent(f"stt_{pin}")
    agent.set_property(baf.nlp.OPENAI_API_KEY, "sk-test")

    agent_setup.init_stt(agent)

    assert agent.nlp_engine.speech2text(_Session(), b"audio") == "bonjour, crée un diagramme"
