"""Tests for the confirm-before-smart gate.

The Spec-Driven Agent runs on the USER'S OWN API key, so no code
path may emit ``trigger_smart_generator`` without an explicit user
confirmation. The gate stashes the payload (+ timestamp), replies with
run/cancel quick actions, and the confirm handler rejects stale stashes.

``codegen.generation_handler`` imports ``baf.core.session`` at module
level; the stub is installed at test RUN time (autouse fixture) and the
handler is imported lazily so the pre-existing collection errors of
baf-dependent test modules stay untouched.
"""

import sys
import types

import pytest

from tests.conftest import FakeSession
from common import pending_dialogs


def _ensure_baf_stub():
    if "baf.core.session" in sys.modules:
        return
    baf = sys.modules.get("baf") or types.ModuleType("baf")
    baf_core = types.ModuleType("baf.core")
    baf_session = types.ModuleType("baf.core.session")

    class _StubSession:  # pragma: no cover - placeholder type only
        pass

    baf_session.Session = _StubSession
    baf_core.session = baf_session
    baf.core = baf_core
    sys.modules.setdefault("baf", baf)
    sys.modules["baf.core"] = baf_core
    sys.modules["baf.core.session"] = baf_session


@pytest.fixture(autouse=True)
def _baf_stub():
    _ensure_baf_stub()
    yield


def _gen_handler():
    import codegen.generation_handler as gen_mod
    return gen_mod


def _make_request(message: str):
    from protocol.types import AssistantRequest, WorkspaceContext
    return AssistantRequest(
        message=message,
        context=WorkspaceContext(active_diagram_type="ClassDiagram"),
    )


def _smart_classification():
    from codegen.smart_generation_handler import GenerationClassification
    return GenerationClassification(
        route="smart",
        refined_instructions="Build a Rails 7 API for the Library domain.",
        provider="anthropic",
        reason="user named rails",
    )


def _patch_provider(monkeypatch, decision):
    gen_mod = _gen_handler()
    from routing.unified_classifier import UnifiedClassification

    unified = UnifiedClassification(
        intent="generation_intent",
        generation_route=decision.route,
        generator_type=decision.generator_type,
        refined_instructions=decision.refined_instructions,
        provider=decision.provider,
        reason=decision.reason,
    )

    class _FakeProvider:
        def parse(self, *, messages, schema, temperature, max_tokens):
            return unified

    monkeypatch.setattr(gen_mod, "_get_llm_provider", lambda: _FakeProvider(), raising=False)


# ---------------------------------------------------------------------
# Gate payload shape
# ---------------------------------------------------------------------


def test_smart_route_stashes_and_asks_instead_of_firing(monkeypatch):
    gen_mod = _gen_handler()
    from common.pending_dialogs import (
        PENDING_SMART_GEN_INSTRUCTIONS,
        PENDING_SMART_GEN_PROVIDER,
        PENDING_SMART_GEN_TIMESTAMP,
    )

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    result = gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    # Never trigger_smart_generator on first contact
    assert result["action"] == "assistant_message"
    assert "API key" in result["message"]
    # The refined instructions are deliberately NOT echoed into the message
    # (they read as fabricated requirements). The new confirmation copy
    # describes the spec-driven flow instead; the instructions live in the
    # stash (asserted below).
    assert "built-in generators" in result["message"]
    assert "Rails" not in result["message"]

    actions = result["suggestedActions"]
    assert all(isinstance(a, dict) and {"label", "prompt"} <= set(a) for a in actions)
    prompts = [a["prompt"] for a in actions]
    assert prompts == ["continue with the generation"]
    # Cancel button removed (product decision) — only Run is offered.
    assert "cancel the generation" not in prompts

    # Stash is set with a numeric timestamp
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS).startswith("Build a Rails 7 API")
    assert pending_dialogs.get(session, PENDING_SMART_GEN_PROVIDER) == "anthropic"
    assert isinstance(pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP), float)


def test_confirm_fires_trigger_and_clears_stash(monkeypatch):
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    confirm = gen_mod.handle_generation_request(
        session, _make_request("continue with the generation"),
    )
    assert confirm["action"] == "trigger_smart_generator"
    assert "Rails" in confirm["instructions"]
    assert confirm["provider"] == "anthropic"
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


@pytest.mark.parametrize("reply", [
    "continue with the generation",
    "Continue with the generation.",
    # Saved conversations still post the earlier chip sentence.
    "generate anyway with my current model",
])
def test_chip_sentences_confirm_and_never_become_a_requirement(monkeypatch, reply):
    gen_mod = _gen_handler()
    from utilities.original_request import remember_original_request

    _patch_provider(monkeypatch, _smart_classification())
    # Looked up where the Spec-Driven dialogs live (codegen.generation_dialogs).
    from codegen import generation_dialogs

    monkeypatch.setattr(generation_dialogs, "_active_project_id", lambda s: "proj-1")
    session = FakeSession()
    remember_original_request(session, "A library lends books to members.", "proj-1")
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    result = gen_mod.handle_generation_request(session, _make_request(reply))

    assert result["action"] == "trigger_smart_generator"
    assert "A library lends books to members." in result["instructions"]
    assert reply.rstrip(".").lower() not in result["instructions"].lower()


def test_mismatch_dialog_keeps_its_generate_anyway_sentence():
    gen_mod = _gen_handler()
    session = FakeSession()
    payload = gen_mod._build_mismatch_confirmation(
        session, _smart_classification(), "a recipe app", user_message="build a recipe app",
    )
    by_label = {a["label"]: a["prompt"] for a in payload["suggestedActions"]}
    assert by_label["Generate anyway"] == "generate anyway with my current model"


@pytest.mark.parametrize("reply", ["yes", "Yes, please!", "run it now"])
def test_natural_confirmation_fires_trigger(monkeypatch, reply):
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    result = gen_mod.handle_generation_request(session, _make_request(reply))

    assert result["action"] == "trigger_smart_generator"
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


def test_cancel_clears_stash_without_firing(monkeypatch):
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    cancel = gen_mod.handle_generation_request(
        session, _make_request("cancel the generation"),
    )
    assert cancel["action"] == "assistant_message"
    assert "unchanged" in cancel["message"]
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


@pytest.mark.parametrize("reply", ["no", "No, thanks!", "cancel"])
def test_natural_cancellation_never_fires(monkeypatch, reply):
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    result = gen_mod.handle_generation_request(session, _make_request(reply))

    assert result["action"] == "assistant_message"
    assert "cancel" in result["message"].lower()
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


@pytest.mark.parametrize(
    "reply",
    ["yes, but cancel", "no, actually run it", "do not cancel the generation"],
)
def test_mixed_or_qualified_confirmation_is_not_interpreted(reply):
    gen_mod = _gen_handler()

    assert gen_mod._smart_gen_confirmation_decision(reply) is None


def test_pending_smart_confirmation_routes_to_generation_handler():
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    session = FakeSession()
    pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "Build a Rails API.")

    assert gen_mod.should_route_to_generation(session, _make_request("yes")) is True


# ---------------------------------------------------------------------
# 30-minute expiry
# ---------------------------------------------------------------------


def test_confirm_rejects_stash_older_than_30_minutes(monkeypatch):
    gen_mod = _gen_handler()
    from common.pending_dialogs import (
        PENDING_SMART_GEN_INSTRUCTIONS,
        PENDING_SMART_GEN_TIMESTAMP,
    )

    _patch_provider(monkeypatch, _smart_classification())
    session = FakeSession()
    gen_mod.handle_generation_request(session, _make_request("build me a rails api"))

    # Mock time: jump 30 minutes + 1 second past the stash timestamp.
    stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
    monkeypatch.setattr(
        gen_mod.time, "time", lambda: stashed_ts + gen_mod._SMART_GEN_STASH_TTL_SECONDS + 1,
    )

    result = gen_mod.handle_generation_request(
        session, _make_request("continue with the generation"),
    )
    assert result["action"] == "assistant_message"
    assert "expired" in result["message"].lower()
    # Stale stash is cleared so it can never hijack a later flow
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


def test_confirm_with_legacy_stash_without_timestamp_is_rejected(monkeypatch):
    """Stashes written before the timestamp key existed are of unknown
    age — they must not fire."""
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    session = FakeSession()
    pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "Build something old.")

    result = gen_mod.handle_generation_request(
        session, _make_request("generate anyway with my current model"),
    )
    assert result["action"] == "assistant_message"
    assert "expired" in result["message"].lower()
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) is None


def test_stash_freshness_helper():
    gen_mod = _gen_handler()
    import time as _time

    assert gen_mod._smart_gen_stash_is_fresh(_time.time()) is True
    assert gen_mod._smart_gen_stash_is_fresh(
        _time.time() - gen_mod._SMART_GEN_STASH_TTL_SECONDS - 1
    ) is False
    assert gen_mod._smart_gen_stash_is_fresh(None) is False
    assert gen_mod._smart_gen_stash_is_fresh("yesterday") is False
    assert gen_mod._smart_gen_stash_is_fresh(True) is False
