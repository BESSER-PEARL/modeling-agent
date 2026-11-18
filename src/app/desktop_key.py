"""The desktop app's LLM key, as a supported input of the agent.

The BESSER desktop app keeps the user's key in its own encrypted store and
starts the agent with it in ``BESSER_DESKTOP_LLM_KEY`` (and the provider in
``BESSER_DESKTOP_LLM_PROVIDER``: ``openai`` when empty, else one of
``llm.byok.SUPPORTED_PROVIDERS``). :func:`install` runs once at startup, right
after ``config.yaml`` is loaded:

* it removes both variables from ``os.environ`` first, so no child process
  (an assistant-engine CLI, a Spec-Driven subprocess) inherits them;
* an OpenAI key becomes the agent's server key (``nlp.openai.api_key``; never
  written to ``config.yaml``);
* any other provider's key becomes the default bring-your-own-key of every
  request that brings none (``llm.byok.set_process_default``); a key typed in
  the assistant's own dialog still wins for its session.

Unset (the hosted deployment): nothing happens. The key is never logged.
This replaces the desktop launcher's monkeypatches of ``Agent.load_properties``
and ``llm.byok.set_current`` (review finding V14); a launcher that still pops
the variables itself leaves nothing here to do.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from common.settings import AgentSettings
from llm import byok

logger = logging.getLogger(__name__)

KEY_VARIABLE = "BESSER_DESKTOP_LLM_KEY"
PROVIDER_VARIABLE = "BESSER_DESKTOP_LLM_PROVIDER"


def install(agent: Any) -> str | None:
    """Apply the desktop key to *agent*; returns the provider used, or None."""
    settings = AgentSettings()
    key = settings.desktop_llm_key.get_secret_value().strip()
    provider = settings.desktop_llm_provider or "openai"
    os.environ.pop(KEY_VARIABLE, None)
    os.environ.pop(PROVIDER_VARIABLE, None)
    if not key:
        return None
    if provider == "openai":
        from baf import nlp

        agent.set_property(nlp.OPENAI_API_KEY, key)
    elif not byok.set_process_default(provider, key):
        logger.warning("Desktop LLM key ignored: unsupported provider %r", provider)
        return None
    logger.info("Desktop LLM key in use (provider %s, key redacted)", provider)
    return provider
