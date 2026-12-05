"""The run's plan handed to BESSER with ``trigger_smart_generator`` (S33).

BESSER re-derived the generator with its own ``routing`` / ``routing_target``
calls, although the assistant already knew the target. The confirmed payload now
carries ``primaryKindOverride`` / ``targetGeneratorOverride`` (the editor sends
them as ``primary_kind_override`` / ``target_generator_override``), only where
facts settle them: BESSER treats them as a narrowing choice, never as a check.
Each test records the payloads the confirm gate sends (the request log).
"""

import pytest

from common.session_keys import UNIFIED_CLASSIFICATION
from routing.unified_classifier import UnifiedClassification
from tests.conftest import FakeSession, make_v2_payload
from utilities.original_request import remember_target

_CLASS = {"elements": {"c1": {"type": "Class", "name": "Product", "owner": None}}, "relationships": {}}
_GUI = {"pages": [{"id": "p1", "name": "Home"}]}
_CLASS_ONLY = {"id": "shop-1", "name": "Shop", "diagrams": {"ClassDiagram": [{"model": _CLASS}]}}
_CLASS_AND_GUI = {"id": "shop-1", "name": "Shop", "diagrams": {
    "ClassDiagram": [{"model": _CLASS}], "GUINoCodeDiagram": [{"model": _GUI}]}}
_EMPTY = {"id": "shop-1", "name": "Shop", "diagrams": {}}

# What BESSER's request model accepts (``backend/models/spec_driven.py``); a
# value outside it is ignored there with a warning.
_BESSER_PRIMARY_KINDS = {"class", "gui", "agent", "state_machine", "object", "bpmn", "nn", "quantum"}


def _uc(**fields):
    return UnifiedClassification(**{"intent": "generation_intent", "reason": "stub", **fields})


def _set_message(session, message, snapshot):
    session.event = FakeSession(make_v2_payload(message, project_snapshot=snapshot)).event


def _confirmed_payload(monkeypatch, snapshot, *, remembered=None, **target):
    """Arm a run with the given target, confirm it, and return the payload sent."""
    import codegen.generation_handler as generation

    monkeypatch.setattr(generation, "_active_project_id", lambda s: "shop-1")
    session = FakeSession()
    _set_message(session, "build a web shop for my products", snapshot)
    if remembered:
        remember_target(session, "shop-1", **remembered)
    verdict = _uc(generation_route="smart", **target)
    # As the classifier does with every verdict (``_remember_stated_target_and_language``).
    remember_target(session, "shop-1", kind=verdict.target_kind, description=verdict.target_description,
                    architecture=verdict.architecture)
    session.set(UNIFIED_CLASSIFICATION, verdict)
    generation._build_smart_gen_confirmation(
        session, "Build the shop application.", "anthropic", user_message="build a web shop for my products")
    _set_message(session, "continue with the generation", snapshot)
    session.set(UNIFIED_CLASSIFICATION, _uc(pending_flow_action="answer", pending_flow_answer="confirm"))
    payload = generation._answer_pending_smart_gen(session, "continue with the generation")
    assert isinstance(payload, dict) and payload["action"] == "trigger_smart_generator"
    return payload


def test_a_web_app_with_class_and_gui_models_names_the_web_app_generator(monkeypatch):
    payload = _confirmed_payload(monkeypatch, _CLASS_AND_GUI, target_kind="web_app", target_description="web shop")
    assert payload["targetGeneratorOverride"] == "generate_web_app"
    assert payload["primaryKindOverride"] == "class"
    assert payload["primaryKindOverride"] in _BESSER_PRIMARY_KINDS


def test_a_remembered_web_target_is_used_when_the_confirmation_names_none(monkeypatch):
    payload = _confirmed_payload(monkeypatch, _CLASS_AND_GUI,
                                 remembered={"kind": "web_app", "description": "web shop"})
    assert payload["targetGeneratorOverride"] == "generate_web_app"


def test_a_web_app_without_a_gui_model_leaves_the_generator_to_besser(monkeypatch):
    payload = _confirmed_payload(monkeypatch, _CLASS_ONLY, target_kind="web_app", target_description="web shop")
    assert "targetGeneratorOverride" not in payload
    assert payload["primaryKindOverride"] == "class"


@pytest.mark.parametrize("target", [
    {},  # no platform named: BESSER decides the target
    {"target_kind": "backend", "target_description": "REST API"},
    {"target_kind": "other", "target_description": "native Android app"},
    # An asked-for architecture is BESSER's to weigh against its generators.
    {"target_kind": "web_app", "target_description": "web shop", "architecture": "hexagonal"},
])
def test_any_other_target_leaves_the_generator_to_besser(monkeypatch, target):
    payload = _confirmed_payload(monkeypatch, _CLASS_AND_GUI, **target)
    assert "targetGeneratorOverride" not in payload
    assert payload["primaryKindOverride"] == "class"


def test_a_project_without_a_class_model_sends_no_plan(monkeypatch):
    payload = _confirmed_payload(monkeypatch, _EMPTY, target_kind="web_app", target_description="web shop")
    assert "targetGeneratorOverride" not in payload
    assert "primaryKindOverride" not in payload


def test_the_payload_builder_sends_only_the_fields_it_is_given():
    from codegen.smart_generation_handler import GenerationClassification, build_trigger_smart_generator_payload

    classification = GenerationClassification(route="smart", refined_instructions="Build it.", reason="stub")
    assert not {"primaryKindOverride", "targetGeneratorOverride"} & set(
        build_trigger_smart_generator_payload(classification))
    payload = build_trigger_smart_generator_payload(
        classification, primary_kind="class", target_generator="generate_web_app")
    assert (payload["primaryKindOverride"], payload["targetGeneratorOverride"]) == ("class", "generate_web_app")
