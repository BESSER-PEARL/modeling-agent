"""BYOK routes each call by the model_config tier it requests.

Before the fix ``_tier_of`` bucketed any reasoning-model id as "large", so a
small edit (MODEL_GENERATION_SMALL = gpt-6-luna) ran on the provider's top
model: gpt-5.5 or claude-sonnet-5 instead of gpt-4o-mini or claude-haiku-4-5.
"""

import pytest

from llm import byok
from llm.model_config import (
    MODEL_CLASSIFIER,
    MODEL_GENERATION_GUI,
    MODEL_GENERATION_SMALL,
)

CHEAP = {"openai": "gpt-6-luna", "anthropic": "claude-haiku-5-5", "mistral": "mistral-small-latest"}
STRONG = {"openai": "gpt-6-sol", "anthropic": "claude-sonnet-5-5", "mistral": "mistral-large-latest"}


@pytest.mark.parametrize("provider", sorted(CHEAP))
@pytest.mark.parametrize("requested", [MODEL_GENERATION_SMALL, MODEL_CLASSIFIER, None])
def test_small_edits_and_classifier_calls_use_the_cheap_sibling(provider, requested):
    assert byok.resolve_model(provider, requested, None) == CHEAP[provider]


@pytest.mark.parametrize("provider", sorted(STRONG))
def test_gui_generation_stays_on_the_strong_model(provider):
    assert byok.resolve_model(provider, MODEL_GENERATION_GUI, None) == STRONG[provider]


@pytest.mark.parametrize("provider", sorted(STRONG))
@pytest.mark.parametrize("tier", ["MODEL_GENERATION_LARGE", "MODEL_REASONING"])
def test_a_large_tier_on_its_own_model_uses_the_strong_model(monkeypatch, provider, tier):
    # A name no tier has by default: only the patched tier can make it large.
    own_model = "large-only-model"
    assert byok.resolve_model(provider, own_model, None) == CHEAP[provider]
    monkeypatch.setattr(byok, tier, own_model)
    assert byok.resolve_model(provider, own_model, None) == STRONG[provider]


@pytest.mark.parametrize("provider", sorted(CHEAP))
def test_a_model_shared_with_the_classifier_tier_counts_as_small(monkeypatch, provider):
    # 2026-12-11: the hosts moved GENERATION_LARGE and REASONING onto the
    # classifier's gpt-6-luna; "large wins" sent every classifier call and
    # small edit on a user's key to their strong model.
    monkeypatch.setattr(byok, "MODEL_GENERATION_LARGE", MODEL_CLASSIFIER)
    monkeypatch.setattr(byok, "MODEL_REASONING", MODEL_CLASSIFIER)
    assert byok.resolve_model(provider, MODEL_CLASSIFIER, None) == CHEAP[provider]


def test_a_chosen_model_still_wins_for_small_edits():
    assert byok.resolve_model("anthropic", MODEL_GENERATION_SMALL, "claude-opus-5") == "claude-opus-5"
