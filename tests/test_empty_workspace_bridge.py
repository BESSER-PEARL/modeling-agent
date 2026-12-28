"""Tests for same-turn create→generate prerequisite bridging.

Repro: one prompt ("create a web app with a map and biking routes") is planned
into [create ClassDiagram, create GUINoCodeDiagram, generate web_app]. The
create ops push their models straight to the frontend but never write them back
into the backend request context, so the Phase-2 generate step read the original
EMPTY snapshot and wrongly replied "Your workspace looks empty — there's no
model to turn into web_app code yet."

The bridge records canonical in-turn creations in the working project snapshot
so generator-specific prerequisites see them. A GUI must be represented by
``pages`` (not a generic ``elements`` marker), and a genuinely empty workspace
still gets guidance.
"""

import pytest

from execution.model_operations import (
    _record_created_model_in_snapshot,
    _elements_from_result,
)
from codegen.generation_handler import (
    _missing_generator_prerequisites,
    _project_has_any_model,
    handle_generation_request,
)
from codegen.smart_generation_handler import GenerationClassification
from protocol.types import AssistantRequest, WorkspaceContext

from tests.conftest import FakeSession


def _ctx(snapshot):
    return WorkspaceContext(project_snapshot=snapshot)


_CLASS_CREATE_PAYLOAD = {
    "action": "inject_complete_system",
    "systemSpec": {"classes": [{"className": "Book"}, {"className": "Member"}]},
    "diagramType": "ClassDiagram",
}

_GUI_CREATE_PAYLOAD = {
    "action": "inject_complete_system",
    "diagramType": "GUINoCodeDiagram",
    "model": {
        "pages": [{"id": "home", "name": "Home", "frames": []}],
        "styles": [],
    },
}

_AGENT_CREATE_PAYLOAD = {
    "action": "inject_complete_system",
    "diagramType": "AgentDiagram",
    "systemSpec": {
        "states": [{"stateName": "welcome"}],
        "intents": [{"intentName": "Greeting"}],
    },
}


# ---------------------------------------------------------------------------
# Snapshot-bridge helper + empty-workspace guard
# ---------------------------------------------------------------------------

class TestSnapshotBridgeHelper:
    def test_empty_snapshot_reads_as_empty(self):
        ctx = _ctx({"name": "P", "diagrams": {}})
        assert _project_has_any_model(ctx) is False

    def test_bridge_makes_created_class_diagram_visible(self):
        """After a create bridges its model in, the guard must return True."""
        ctx = _ctx({"name": "P", "diagrams": {}})
        assert _project_has_any_model(ctx) is False
        assert _record_created_model_in_snapshot(ctx, "ClassDiagram", _CLASS_CREATE_PAYLOAD) is True
        assert _project_has_any_model(ctx) is True

    def test_zero_class_create_does_not_bridge(self):
        """A create that produced nothing must NOT fake a non-empty workspace."""
        ctx = _ctx({"name": "P", "diagrams": {}})
        payload = {"action": "inject_complete_system", "systemSpec": {"classes": []}}
        assert _record_created_model_in_snapshot(ctx, "ClassDiagram", payload) is False
        assert _project_has_any_model(ctx) is False

    def test_existing_nonempty_model_left_untouched(self):
        snap = {
            "name": "P",
            "diagrams": {
                "ClassDiagram": [
                    {"model": {"elements": {"x": {"type": "Class", "name": "X"}}}}
                ]
            },
        }
        ctx = _ctx(snap)
        # Already visible → no-op, and the real entry is preserved.
        assert _record_created_model_in_snapshot(ctx, "ClassDiagram", _CLASS_CREATE_PAYLOAD) is False
        assert snap["diagrams"]["ClassDiagram"][0]["model"]["elements"]["x"]["name"] == "X"

    def test_unrecognized_gui_payload_does_not_fake_a_usable_gui(self):
        ctx = _ctx({"name": "P", "diagrams": {}})
        assert _record_created_model_in_snapshot(
            ctx, "GUINoCodeDiagram", {"action": "inject_complete_system"}
        ) is False
        assert _project_has_any_model(ctx) is False
        assert _missing_generator_prerequisites(ctx, "web_app") == [
            "ClassDiagram", "GUINoCodeDiagram",
        ]

    def test_canonical_gui_pages_are_visible_without_elements_map(self):
        ctx = _ctx({"name": "P", "diagrams": {}})

        assert _record_created_model_in_snapshot(
            ctx, "GUINoCodeDiagram", _GUI_CREATE_PAYLOAD,
        ) is True
        assert _project_has_any_model(ctx) is True

    def test_agent_system_spec_satisfies_agent_generator_prerequisite(self):
        ctx = _ctx({"name": "P", "diagrams": {}})

        assert _record_created_model_in_snapshot(
            ctx, "AgentDiagram", _AGENT_CREATE_PAYLOAD,
        ) is True
        assert _missing_generator_prerequisites(ctx, "agent") == []

    def test_elements_from_result_shapes(self):
        # systemSpec (class diagram)
        assert _elements_from_result(_CLASS_CREATE_PAYLOAD)
        # empty systemSpec → empty
        assert _elements_from_result({"systemSpec": {"classes": []}}) == {}
        # editor-model style
        assert _elements_from_result({"model": {"elements": {"a": {}}}}) == {"a": {}}


# ---------------------------------------------------------------------------
# handle_generation_request end-to-end (classifier stubbed like the existing
# generation-handler tests)
# ---------------------------------------------------------------------------

def _patch_classifier(monkeypatch, decision: GenerationClassification):
    import codegen.generation_handler as gen_mod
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

    monkeypatch.setattr(
        gen_mod, "_get_llm_provider", lambda: _FakeProvider(), raising=False,
    )


class TestGenerateAfterInTurnCreate:
    def test_generate_after_create_is_not_refused_as_empty(self, monkeypatch):
        """Create ran earlier in the same plan → generate proceeds (no "empty")."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="python", reason="python",
        ))
        ctx = _ctx({"name": "P", "diagrams": {}})
        _record_created_model_in_snapshot(ctx, "ClassDiagram", _CLASS_CREATE_PAYLOAD)
        request = AssistantRequest(message="generate python", context=ctx)
        result = handle_generation_request(FakeSession(), request)
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "python"
        assert "looks empty" not in (result.get("message") or "").lower()

    def test_generate_only_on_empty_workspace_still_refused(self, monkeypatch):
        """Generate-only on a genuinely empty workspace still gets guidance."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="python", reason="python",
        ))
        ctx = _ctx({"name": "P", "diagrams": {}})
        request = AssistantRequest(message="generate python", context=ctx)
        result = handle_generation_request(FakeSession(), request)
        assert result["action"] == "assistant_message"
        assert "looks empty" in result["message"].lower()


# ---------------------------------------------------------------------------
# Screens designed in the same turn bind to the classes the editor will have
# ---------------------------------------------------------------------------

_LIBRARY_SPEC_REPLY = {
    "action": "inject_complete_system",
    "message": "Built the library model.",
    "systemSpec": {
        "classes": [
            {"className": "Book", "attributes": [{"name": "title", "type": "str"},
                                                 {"name": "pages", "type": "int"}],
             "methods": [{"name": "borrow", "returnType": "bool", "parameters": []}]},
            {"className": "Member", "attributes": [{"name": "email", "type": "str"}]},
        ],
        "relationships": [{"type": "Association", "source": "Book",
                           "target": "Member", "name": "borrowedBy"}],
    },
}


def test_listed_screens_bind_to_the_ids_and_fields_the_editor_keeps(monkeypatch):
    """'A library app with a books page and a members page' designed its screens
    in the same turn against stand-in ids ('created-0-Book') with no attributes,
    so tables and forms bound to no class on the canvas."""
    import json
    from unittest.mock import patch

    from conversation import agent_context as ctx
    from execution import planning
    from execution.model_operations import SCREENS_LISTED_OP_KEY

    seen = {}

    class _Handler:
        def __init__(self, dtype):
            self.dtype = dtype

        def generate_complete_system(self, prompt, **kw):
            if self.dtype == "ClassDiagram":
                return json.loads(json.dumps(_LIBRARY_SPEC_REPLY))
            seen["class_metadata"] = kw.get("class_metadata")
            return {"action": "inject_complete_system", "message": "Screens.",
                    "model": {"pages": [{"id": "home", "name": "Home", "frames": []}]}}

    class _Factory:
        def get_handler(self, dtype):
            return _Handler(dtype)

    monkeypatch.setattr(ctx, "diagram_factory", _Factory())
    session = FakeSession()
    request = AssistantRequest(message="A library app with a books page and a members page",
                               context=_ctx({"id": "p1", "diagrams": {}}))
    plan = [
        {"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system", "request": "library"},
        {"type": "model", "diagramType": "GUINoCodeDiagram", "mode": "complete_system",
         "request": "books and members pages", SCREENS_LISTED_OP_KEY: True},
    ]
    with patch.object(planning, "plan_assistant_operations", return_value=plan):
        planning.execute_planned_operations(session, request, "complete_system", None)

    sent = next(json.loads(r)["systemSpec"] for r in session.replies
                if json.loads(r).get("diagramType") == "ClassDiagram"
                and json.loads(r).get("action") == "inject_complete_system")
    metadata = {c["name"]: c for c in seen["class_metadata"]}
    for spec_class in sent["classes"]:
        bound = metadata[spec_class["className"]]
        assert bound["id"] == spec_class["id"]
        assert [(a["id"], a["name"]) for a in bound["attributes"]] == [
            (a["id"], a["name"]) for a in spec_class["attributes"]]
    assert [m["id"] for m in metadata["Book"]["methods"]] == [sent["classes"][0]["methods"][0]["id"]]
    assert metadata["Book"]["associationEnds"][0]["relationshipId"] == sent["relationships"][0]["id"]
    assert metadata["Book"]["associationEnds"][0]["targetClassId"] == sent["classes"][1]["id"]


def test_screens_of_the_same_message_see_the_ends_of_the_new_links():
    """Match with a home team and an away team, screens listed in the same message: the
    copy of the new model had no end names and no multiplicities, so the screen step saw
    "Team, Team", every link as "one", and both table columns showed the away team."""
    from utilities.class_metadata import extract_class_metadata

    payload = {"action": "inject_complete_system", "systemSpec": {
        "classes": [
            {"className": "Match", "attributes": [{"name": "playedOn", "type": "date"}]},
            {"className": "Team", "attributes": [{"name": "name", "type": "str"}]},
        ],
        "relationships": [
            {"type": "Association", "source": "Match", "target": "Team", "name": "homeTeam",
             "sourceRole": "homeMatches", "sourceMultiplicity": "0..*", "targetMultiplicity": "1"},
            {"type": "Association", "source": "Match", "target": "Team", "name": "awayTeam",
             "sourceRole": "awayMatches", "sourceMultiplicity": "0..*", "targetMultiplicity": "1"},
        ],
    }}
    ctx = _ctx({"diagrams": {"ClassDiagram": [{"id": "d1", "title": "Class Diagram", "model": None}]}})
    assert _record_created_model_in_snapshot(ctx, "ClassDiagram", payload) is True
    model = ctx.project_snapshot["diagrams"]["ClassDiagram"][0]["model"]
    classes = {c["name"]: c for c in extract_class_metadata(model)}

    match_ends = {e["role"]: e["isMany"] for e in classes["Match"]["associationEnds"]}
    team_ends = {e["role"]: e["isMany"] for e in classes["Team"]["associationEnds"]}
    assert match_ends == {"homeTeam": False, "awayTeam": False}
    assert team_ends == {"homeMatches": True, "awayMatches": True}
