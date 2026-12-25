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

import json
import sys
import types

import pytest

from tests.conftest import FakeSession
from common import pending_dialogs


def _ensure_baf_stub():
    try:
        import baf.core.session  # noqa: F401  # the real BAF wins; the stub stands in without it
        return
    except ImportError:
        pass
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
    assert "BESSER will build your application" in result["message"]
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
    monkeypatch.setattr(gen_mod, "_active_project_id", lambda s: "proj-1")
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


@pytest.mark.parametrize("reply", ["yes", "Yes, please!", "run it now", "okay", "Oui !", "ja", "sí", "Jo."])
def test_natural_confirmation_fires_trigger(monkeypatch, reply):
    """Only English phrases confirmed: a bare "oui" or "okay" dropped the prepared run."""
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


# ---------------------------------------------------------------------
# A prepared run the user walked away from
# ---------------------------------------------------------------------


def _turn(session, message, intent, *, flow_action=None, flow_answer=None, **verdict):
    """A new message with its verdict, then the preamble's resume_pending."""
    from app.confirmation import resume_pending
    from common.session_keys import UNIFIED_CLASSIFICATION
    from routing.unified_classifier import UnifiedClassification
    from tests.conftest import _FakeEvent, make_v2_payload

    session.event = _FakeEvent(make_v2_payload(message))
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent=intent, pending_flow_action=flow_action, pending_flow_answer=flow_answer, reason="t",
        **verdict,
    ))
    return resume_pending(session)


def _armed_session(rebuild_prompt=None):
    gen_mod = _gen_handler()
    from common.pending_dialogs import MISMATCH_REGEN_PENDING

    session = FakeSession()
    gen_mod._stash_smart_gen(session, "Build a Rails API for the Library.", "anthropic",
                             original_request="build me a rails app")
    if rebuild_prompt:
        pending_dialogs.put(session, MISMATCH_REGEN_PENDING, rebuild_prompt)
    return session


def _fired(session):
    return any('"trigger_smart_generator"' in reply for reply in session.replies)


def test_a_new_request_abandons_the_prepared_run():
    """The user ignored the Continue card, edited the model, and a later bare
    'ok' started a Spec-Driven run on their key with the old instructions."""
    session = _armed_session()

    assert _turn(session, "add a Payment class with amount", "modify_model_intent",
                 flow_action="new_request") is False
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)

    _turn(session, "ok", "generation_intent", flow_action="answer", flow_answer="confirm")
    assert not _fired(session)


@pytest.mark.parametrize("message", ["create a class diagram for a recipe app", "Update model + generate"])
def test_the_mismatch_rebuild_keeps_the_prepared_run(message):
    """'Update model + generate' rebuilds the model first; the run it prepared
    must survive that create so it is offered right after."""
    session = _armed_session(rebuild_prompt="create a class diagram for a recipe app")

    assert _turn(session, message, "create_complete_system_intent", flow_action="new_request") is False
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


def test_an_off_topic_interjection_keeps_the_prepared_run():
    session = _armed_session()

    _turn(session, "draw me a cat", "out_of_scope_intent", flow_action="new_request")
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


def test_an_expired_run_stops_being_the_open_question(monkeypatch):
    """Past its 30 minutes the run can no longer start, but the classifier was
    still shown 'run the Spec-Driven generator?' on every later message."""
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_TIMESTAMP

    session = _armed_session()
    stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
    monkeypatch.setattr(gen_mod.time, "time", lambda: stashed_ts + gen_mod._SMART_GEN_STASH_TTL_SECONDS + 1)

    assert _turn(session, "what does the Book class hold?", "describe_model_intent",
                 flow_action="answer", flow_answer="other_answer") is False
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


@pytest.mark.parametrize("intent", [
    "generation_intent", "hello_intent", "fallback_intent",
    "create_complete_system_intent", "modify_model_intent",
])
def test_a_yes_off_the_phrase_list_asks_again_and_keeps_the_run(intent):
    """'yes, do it' at the Continue card is a confirm for the classifier but not
    an exact phrase: it got the generator menu (or a replace/keep question, or a
    model edit), the prepared run was dropped and a following 'yes' started nothing."""
    session = _armed_session()

    assert _turn(session, "yes, do it", intent, flow_action="answer", flow_answer="confirm") is True

    assert not _fired(session)
    [reply] = session.replies
    assert [a["prompt"] for a in json.loads(reply)["suggestedActions"]] == ["continue with the generation"]

    _turn(session, "yes", "generation_intent", flow_action="answer", flow_answer="confirm")
    assert _fired(session)


@pytest.mark.parametrize("rebuild_prompt", [None, "create a class diagram for a recipe app"])
def test_a_yes_that_adds_a_requirement_rebuilds_the_card(monkeypatch, rebuild_prompt):
    """'yes, and customers must be able to log in' was only asked for a clear yes, and
    the next 'yes' started the paid run without the login."""
    gen_mod = _gen_handler()
    monkeypatch.setattr(gen_mod, "_active_project_id", lambda s: "proj-1")
    session = _armed_session(rebuild_prompt)
    message = "yes, and customers must be able to log in"

    assert _turn(session, message, "generation_intent", flow_action="answer", flow_answer="confirm",
                 generation_route="smart", refined_instructions="A shop where customers log in") is False
    card = gen_mod.handle_generation_request(session, _make_request(message))
    assert card["action"] == "assistant_message"
    assert "Do you want to continue?" in card["message"]

    assert _turn(session, "yes", "generation_intent", flow_action="answer", flow_answer="confirm") is True
    run = session.last_reply_json()
    assert run["action"] == "trigger_smart_generator"
    assert "customers must be able to log in" in json.dumps(run)


def test_a_yes_that_states_nothing_new_keeps_the_prepared_run():
    session = _armed_session()

    assert _turn(session, "yes, do it", "generation_intent", flow_action="answer", flow_answer="confirm",
                 generation_route="smart", refined_instructions="Build it", states_requirements=False) is True
    assert not _fired(session)
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


def test_a_yes_off_the_phrase_list_does_not_reopen_an_expired_run(monkeypatch):
    gen_mod = _gen_handler()
    from common.pending_dialogs import PENDING_SMART_GEN_TIMESTAMP

    session = _armed_session()
    stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
    monkeypatch.setattr(gen_mod.time, "time", lambda: stashed_ts + gen_mod._SMART_GEN_STASH_TTL_SECONDS + 1)

    assert _turn(session, "yes, do it", "generation_intent", flow_action="answer", flow_answer="confirm") is True
    assert "expired" in session.last_reply_json()["message"]
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


# ---------------------------------------------------------------------
# A cancelled request is not remembered
# ---------------------------------------------------------------------

_HOTEL = "A hotel booking app where guests reserve rooms."


def _project_session(monkeypatch):
    gen_mod = _gen_handler()
    from utilities.original_request import remember_original_request

    _patch_provider(monkeypatch, _smart_classification())
    monkeypatch.setattr(gen_mod, "_active_project_id", lambda s: "proj-1")
    session = FakeSession()
    remember_original_request(session, _HOTEL, "proj-1")
    return gen_mod, session


def test_a_cancelled_follow_up_is_not_remembered(monkeypatch):
    """'also add a spa module' was remembered when the card was shown, so after
    'cancel' the next run still built the spa as a stated requirement."""
    from utilities.original_request import original_request_for_project

    gen_mod, session = _project_session(monkeypatch)
    gen_mod.handle_generation_request(session, _make_request("also add a spa booking module with therapists"))
    gen_mod.handle_generation_request(session, _make_request("cancel"))

    assert original_request_for_project(session, "proj-1") == _HOTEL


def test_a_cancelled_mismatch_card_keeps_the_original_request(monkeypatch):
    """Cancelling the domain-mismatch card left the rejected request as the
    project's original one, and the hotel spec was gone."""
    from utilities.original_request import original_request_for_project

    gen_mod, session = _project_session(monkeypatch)
    gen_mod._build_mismatch_confirmation(
        session, _smart_classification(), "a pet grooming salon",
        user_message="build me a pet grooming salon app in rails",
    )
    gen_mod.handle_generation_request(session, _make_request("cancel the generation"))

    assert original_request_for_project(session, "proj-1") == _HOTEL


def test_the_mismatch_rebuild_keeps_the_new_request(monkeypatch):
    """After 'Update model + generate' rebuilt the model, the new domain is the
    project's request even if the run itself is then cancelled."""
    from utilities.original_request import original_request_for_project

    gen_mod, session = _project_session(monkeypatch)
    gen_mod._build_mismatch_confirmation(
        session, _smart_classification(), "a pet grooming salon",
        user_message="build me a pet grooming salon app in rails",
    )
    gen_mod._build_smart_gen_confirmation(
        session, "Build a pet grooming app.", "anthropic", reason_prefix="Model rebuilt and ready.",
    )
    gen_mod.handle_generation_request(session, _make_request("cancel"))

    assert original_request_for_project(session, "proj-1") == "build me a pet grooming salon app in rails"


def test_a_confirmed_follow_up_is_remembered(monkeypatch):
    from utilities.original_request import original_request_for_project

    gen_mod, session = _project_session(monkeypatch)
    gen_mod.handle_generation_request(session, _make_request("also add a spa booking module with therapists"))
    result = gen_mod.handle_generation_request(session, _make_request("continue with the generation"))

    assert result["action"] == "trigger_smart_generator"
    assert "spa booking module" in original_request_for_project(session, "proj-1")


# ---------------------------------------------------------------------
# The three-choice mismatch card takes only its own answers
# ---------------------------------------------------------------------

def _mismatch_card(monkeypatch):
    gen_mod, session = _project_session(monkeypatch)
    gen_mod._build_mismatch_confirmation(
        session, _smart_classification(), "a pet grooming salon",
        user_message="build me a pet grooming salon app in rails",
    )
    return gen_mod, session


@pytest.mark.parametrize("answer", ["ok", "yes", "continue", "go ahead"])
def test_a_bare_yes_at_the_mismatch_card_starts_nothing(monkeypatch, answer):
    """At 'Your class diagram doesn't match ... Pick one', a typed 'ok' (meant as
    'update the model') started 'Generate anyway' on the old model."""
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    gen_mod, session = _mismatch_card(monkeypatch)
    result = gen_mod.handle_generation_request(session, _make_request(answer))

    assert result["action"] == "assistant_message"
    assert "Generate anyway" in result["message"]
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)


def test_a_bare_yes_at_the_mismatch_card_is_asked_back_before_routing(monkeypatch):
    """The same 'ok' through the preamble (resume_pending) fired the run too."""
    from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS

    _, session = _mismatch_card(monkeypatch)
    assert _turn(session, "ok", "generation_intent", flow_action="answer", flow_answer="confirm") is True

    replies = " ".join(json.dumps(r) if not isinstance(r, str) else r for r in session._replies)
    assert "trigger_smart_generator" not in replies
    assert "Generate anyway" in replies
    assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)


def test_a_yes_off_the_phrase_list_at_the_mismatch_card_asks_which_one():
    session = _armed_session(rebuild_prompt="create a class diagram for a recipe app")

    assert _turn(session, "yes, do it", "generation_intent", flow_action="answer", flow_answer="confirm") is True
    assert "Update model + generate" in session.last_reply_json()["message"]
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


@pytest.mark.parametrize("message", ["create a class diagram for a recipe app", "Update model + generate"])
def test_the_mismatch_rebuild_read_as_a_confirm_is_not_asked_back(message):
    session = _armed_session(rebuild_prompt="create a class diagram for a recipe app")

    assert _turn(session, message, "generation_intent", flow_action="answer", flow_answer="confirm") is False
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


@pytest.mark.parametrize("answer", ["generate anyway", "generate anyway with my current model"])
def test_the_cards_own_generate_anyway_still_starts_the_run(monkeypatch, answer):
    gen_mod, session = _mismatch_card(monkeypatch)
    result = gen_mod.handle_generation_request(session, _make_request(answer))

    assert result["action"] == "trigger_smart_generator"
