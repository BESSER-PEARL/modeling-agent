"""Tests for the request planner (orchestrator/request_planner.py).

The classifier names the diagrams (``targets``) and the follow-up generator
(``then_generate``); the planner adds only what follows from facts.
"""

import copy
import json
from pathlib import Path

import pytest
from orchestrator.request_planner import (
    ALLOWED_GENERATORS,
    plan_assistant_operations,
    _get_workspace_diagram_types,
    _tab_has_content,
)
from protocol.types import AssistantRequest, WorkspaceContext


def _make_request(message: str, active_diagram_type: str = "ClassDiagram") -> AssistantRequest:
    return AssistantRequest(
        message=message,
        diagram_type=active_diagram_type,
        context=WorkspaceContext(active_diagram_type=active_diagram_type),
    )


# What the editor sends as ``projectSnapshot`` for a new project
# (``createDefaultProject``): every diagram type has one tab whose model is a
# non-empty dict with no content.
_EDITOR_DEFAULT_PROJECT = json.loads(
    (Path(__file__).parent / "fixtures" / "editor_default_project.json").read_text(encoding="utf-8")
)

_BOOK_CLASS = {"id": "c1", "name": "Book", "type": "Class", "owner": None}


def _editor_request(
    message: str,
    active_diagram_type: str = "ClassDiagram",
    *,
    classes: bool = False,
    screens: bool = False,
) -> AssistantRequest:
    """A request as the editor sends it: the whole project snapshot, optionally
    with a class and a designed screen in it."""
    snapshot = copy.deepcopy(_EDITOR_DEFAULT_PROJECT)
    if classes:
        snapshot["diagrams"]["ClassDiagram"][0]["model"]["elements"] = {"c1": dict(_BOOK_CLASS)}
    if screens:
        wrapper = snapshot["diagrams"]["GUINoCodeDiagram"][0]["model"]["pages"][0]["frames"][0]["component"]
        wrapper["components"] = [{"type": "text", "content": "Books"}]
    return AssistantRequest(
        message=message,
        diagram_type=active_diagram_type,
        context=WorkspaceContext(
            active_diagram_type=active_diagram_type,
            project_snapshot=snapshot,
            current_diagram_indices=snapshot["currentDiagramIndices"],
        ),
    )


def _plan(request, mode="complete_system", targets=None, then_generate=None, kind=None):
    return plan_assistant_operations(
        request, mode, targets=targets, then_generate=then_generate, app_target_kind=kind,
    )


def _plan_shape(ops):
    return [(o["type"], o.get("diagramType") or o.get("generatorType")) for o in ops or []]


_WEB_APP_PLAN = [
    ("model", "ClassDiagram"),
    ("model", "GUINoCodeDiagram"),
    ("generation", "web_app"),
]

_WEB_APP_MSG = "Build a library management platform with models and UI"


# ---------------------------------------------------------------------------
# The classifier's targets drive the plan
# ---------------------------------------------------------------------------

class TestTargetsDriveThePlan:
    def test_one_target_is_one_step_with_the_whole_message(self):
        ops = _plan(_make_request("  model a bookshop  "), targets=["ClassDiagram"])
        assert ops == [{
            "type": "model", "diagramType": "ClassDiagram",
            "mode": "complete_system", "request": "model a bookshop",
        }]

    def test_the_mode_is_passed_to_every_step(self):
        ops = _plan(_make_request("rename the states"), "modify_model",
                    targets=["StateMachineDiagram", "BPMN"])
        assert {op["mode"] for op in ops} == {"modify_model"}

    def test_targets_keep_their_order(self):
        ops = _plan(_make_request("a refund process and its states"),
                    targets=["BPMN", "StateMachineDiagram", "AgentDiagram"])
        assert _plan_shape(ops) == [
            ("model", "BPMN"), ("model", "StateMachineDiagram"), ("model", "AgentDiagram"),
        ]

    def test_the_class_diagram_is_built_first(self):
        ops = _plan(_make_request("an order and its lifecycle"),
                    targets=["StateMachineDiagram", "ObjectDiagram", "ClassDiagram"])
        assert _plan_shape(ops) == [
            ("model", "ClassDiagram"), ("model", "StateMachineDiagram"), ("model", "ObjectDiagram"),
        ]

    def test_duplicate_and_unknown_targets_are_ignored(self):
        ops = _plan(_make_request("a shop"),
                    targets=["ClassDiagram", "FooDiagram", None, "ClassDiagram", "BPMN", "BPMN"])
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "BPMN")]

    @pytest.mark.parametrize("active", ["GUINoCodeDiagram", "BPMN", "StateMachineDiagram"])
    @pytest.mark.parametrize("targets", [None, [], ["FooDiagram"]])
    def test_no_target_create_starts_with_the_class_diagram(self, active, targets):
        """A create on a GUI tab left from an earlier flow builds a new model."""
        ops = _plan(_make_request("create a model about a library", active), targets=targets)
        assert _plan_shape(ops) == [("model", "ClassDiagram")]

    @pytest.mark.parametrize("active", ["StateMachineDiagram", "BPMN", "ObjectDiagram"])
    def test_no_target_modify_stays_on_the_open_tab(self, active):
        ops = _plan(_make_request("rename it to Order", active), "modify_model")
        assert ops == [{
            "type": "model", "diagramType": active,
            "mode": "modify_model", "request": "rename it to Order",
        }]

    def test_an_empty_message_still_gets_a_step(self):
        assert _plan_shape(_plan(_make_request(""))) == [("model", "ClassDiagram")]


class TestThePlannerDoesNotReadTheWording:
    """Each message holds words the deleted keyword layer acted on; the plan
    follows the classifier's targets alone."""

    @pytest.mark.parametrize("message", [
        "model a travel agency where an agent books trips",
        "a shop with a checkout page and a product screen",
        "Model the lifecycle of a support ticket from the login screen to closing",
        "Model the system architecture of a library with classes Book and Author",
        "create a class diagram and a state machine for the orders",
        "a user profile for each customer, and generate django code",
        "the business process of a warehouse with a quantum of stock",
    ])
    def test_only_the_named_class_diagram_is_planned(self, message):
        for request in (_make_request(message), _editor_request(message)):
            ops = _plan(request, targets=["ClassDiagram"])
            assert ops == [{
                "type": "model", "diagramType": "ClassDiagram",
                "mode": "complete_system", "request": message,
            }]


# ---------------------------------------------------------------------------
# The from-scratch web-app route
# ---------------------------------------------------------------------------

class TestWebAppRoute:
    @pytest.mark.parametrize("make_request", [_make_request, _editor_request])
    @pytest.mark.parametrize("targets", [
        ["ClassDiagram", "GUINoCodeDiagram"],
        ["GUINoCodeDiagram", "ClassDiagram"],
    ])
    def test_class_and_gui_on_an_empty_project_build_model_screens_and_app(self, targets, make_request):
        ops = _plan(make_request(_WEB_APP_MSG), targets=targets)
        assert _plan_shape(ops) == _WEB_APP_PLAN
        assert ops[0]["request"] == (
            f"create a class diagram for: {_WEB_APP_MSG}\n"
            "Model the domain data only. The screens are built in the next "
            "step, so add no UI, screen or view classes."
        )
        assert ops[1]["request"] == f"create a GUI for: {_WEB_APP_MSG}"
        assert ops[2] == {"type": "generation", "generatorType": "web_app", "config": {}}
        assert {op["mode"] for op in ops[:2]} == {"complete_system"}

    @pytest.mark.parametrize("classes, screens", [(True, False), (False, True), (True, True)])
    def test_not_on_a_started_project(self, classes, screens):
        request = _editor_request(_WEB_APP_MSG, classes=classes, screens=screens)
        ops = _plan(request, targets=["ClassDiagram", "GUINoCodeDiagram"])
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "GUINoCodeDiagram")]
        assert all("This step covers only" in op["request"] for op in ops)

    def test_not_when_a_legacy_snapshot_holds_classes(self):
        request = _make_request(_WEB_APP_MSG)
        request.context.project_snapshot = {
            "diagrams": {"ClassDiagram": [{"model": {"elements": {"c1": dict(_BOOK_CLASS)}}}]},
        }
        ops = _plan(request, targets=["ClassDiagram", "GUINoCodeDiagram"])
        assert ("generation", "web_app") not in _plan_shape(ops)

    @pytest.mark.parametrize("make_request", [_make_request, _editor_request])
    def test_not_in_modify_mode(self, make_request):
        ops = _plan(make_request(_WEB_APP_MSG), "modify_model",
                    targets=["ClassDiagram", "GUINoCodeDiagram"])
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "GUINoCodeDiagram")]

    def test_not_with_a_third_diagram(self):
        ops = _plan(_editor_request(_WEB_APP_MSG),
                    targets=["ClassDiagram", "GUINoCodeDiagram", "StateMachineDiagram"])
        assert ("generation", "web_app") not in _plan_shape(ops)

    @pytest.mark.parametrize("make_request", [_make_request, _editor_request])
    def test_a_lone_gui_target_on_an_empty_project_gets_the_class_diagram_first(self, make_request):
        """Live report: a lone GUI step invented 9 screens with no class diagram."""
        ops = _plan(make_request(_WEB_APP_MSG), targets=["GUINoCodeDiagram"])
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "GUINoCodeDiagram")]
        assert ops[0]["request"] == f"create ClassDiagram for: {_WEB_APP_MSG}"
        assert ops[1]["request"] == _WEB_APP_MSG

    def test_an_existing_class_diagram_is_not_rebuilt(self):
        request = _editor_request("create a GUI for my model", classes=True)
        assert _plan_shape(_plan(request, targets=["GUINoCodeDiagram"])) == [("model", "GUINoCodeDiagram")]

    @pytest.mark.parametrize("make_request", [_make_request, _editor_request])
    def test_a_gui_modify_does_not_add_the_class_diagram(self, make_request):
        request = make_request("add a footer to the home page", "GUINoCodeDiagram")
        ops = _plan(request, "modify_model", targets=["GUINoCodeDiagram"])
        assert _plan_shape(ops) == [("model", "GUINoCodeDiagram")]


# ---------------------------------------------------------------------------
# then_generate: the generator the same message asks for
# ---------------------------------------------------------------------------

class TestThenGenerate:
    def test_the_generation_step_comes_last(self):
        ops = _plan(_editor_request("a bookshop, then generate django"),
                    targets=["StateMachineDiagram", "ClassDiagram"], then_generate="django")
        assert _plan_shape(ops) == [
            ("model", "ClassDiagram"), ("model", "StateMachineDiagram"), ("generation", "django"),
        ]
        assert ops[-1] == {"type": "generation", "generatorType": "django", "config": {}}

    @pytest.mark.parametrize("generator, added", [
        ("qiskit", ["QuantumCircuitDiagram"]),
        ("agent", ["AgentDiagram"]),
        ("web_app", ["GUINoCodeDiagram"]),
    ])
    def test_a_missing_prerequisite_is_added_after_the_class_diagram(self, generator, added):
        message = "a lab notebook and its code"
        ops = _plan(_editor_request(message), targets=["ClassDiagram"], then_generate=generator)
        assert _plan_shape(ops) == (
            [("model", "ClassDiagram")] + [("model", t) for t in added] + [("generation", generator)]
        )
        for op in ops[1:-1]:
            assert op == {
                "type": "model", "diagramType": op["diagramType"], "mode": "complete_system",
                "request": f"create {op['diagramType']} for: {message}",
            }

    @pytest.mark.parametrize("generator", ["rest_api", "rdf", "django", "sql"])
    def test_a_class_diagram_generator_pulls_in_the_class_diagram(self, generator):
        ops = _plan(_editor_request("model the states, then generate"), "modify_model",
                    targets=["StateMachineDiagram"], then_generate=generator)
        assert _plan_shape(ops) == [
            ("model", "ClassDiagram"), ("model", "StateMachineDiagram"), ("generation", generator),
        ]
        assert ops[0]["mode"] == "complete_system"

    def test_web_app_pulls_in_class_and_gui_before_the_named_target(self):
        ops = _plan(_editor_request("add an intent", "AgentDiagram"), "modify_model",
                    targets=["AgentDiagram"], then_generate="web_app")
        assert _plan_shape(ops) == [
            ("model", "ClassDiagram"), ("model", "GUINoCodeDiagram"),
            ("model", "AgentDiagram"), ("generation", "web_app"),
        ]

    def test_a_prerequisite_the_project_holds_is_not_rebuilt(self):
        request = _editor_request("rename Book, then generate qiskit code", classes=True)
        circuit = request.context.project_snapshot["diagrams"]["QuantumCircuitDiagram"][0]["model"]
        circuit["cols"] = [["H", 1], [1, "X"], ["Z", 1]]
        ops = _plan(request, "modify_model", targets=["ClassDiagram"], then_generate="qiskit")
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("generation", "qiskit")]

    @pytest.mark.parametrize("generator", ["cobol", "react", "", None])
    def test_an_unknown_generator_is_ignored(self, generator):
        ops = _plan(_editor_request("a shop"), targets=["ClassDiagram"], then_generate=generator)
        assert _plan_shape(ops) == [("model", "ClassDiagram")]

    @pytest.mark.parametrize("mode", ["complete_system", "modify_model"])
    @pytest.mark.parametrize("targets", [None, ["StateMachineDiagram"], ["GUINoCodeDiagram"]])
    @pytest.mark.parametrize("kind", [None, "web_app", "other"])
    def test_every_plan_has_a_model_step_before_its_generation(self, mode, targets, kind):
        """execute_planned_operations strips or pauses a plan's generation step
        because a model step always precedes it; it has no generation-only path."""
        for generator in sorted(ALLOWED_GENERATORS):
            ops = _plan(_editor_request("a shop"), mode, targets=targets,
                        then_generate=generator, kind=kind)
            kinds = [o["type"] for o in ops]
            assert "model" in kinds, (generator, ops)
            assert kinds.count("generation") <= 1 and "generation" not in kinds[:-1], ops

    def test_a_named_generator_replaces_web_app_on_the_route(self):
        ops = _plan(_editor_request(_WEB_APP_MSG),
                    targets=["ClassDiagram", "GUINoCodeDiagram"], then_generate="django")
        assert _plan_shape(ops) == [
            ("model", "ClassDiagram"), ("model", "GUINoCodeDiagram"), ("generation", "django"),
        ]


# ---------------------------------------------------------------------------
# A non-web target (app_target_kind="other") drops the web GUI
# ---------------------------------------------------------------------------

class TestNonWebTarget:
    def test_the_web_app_route_keeps_only_the_class_diagram(self):
        ops = _plan(_editor_request("a desktop inventory tool with screens"),
                    targets=["ClassDiagram", "GUINoCodeDiagram"], kind="other")
        assert _plan_shape(ops) == [("model", "ClassDiagram")]

    def test_web_app_generation_is_dropped_with_its_screens(self):
        ops = _plan(_editor_request("a CLI tool"), targets=["ClassDiagram"],
                    then_generate="web_app", kind="other")
        assert _plan_shape(ops) == [("model", "ClassDiagram")]

    @pytest.mark.parametrize("targets", [["GUINoCodeDiagram"], ["GUINoCodeDiagram", "ClassDiagram"]])
    def test_the_gui_is_kept_when_it_is_the_main_target(self, targets):
        ops = _plan(_editor_request("design the screens of my kiosk app"),
                    targets=targets, then_generate="web_app", kind="other")
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "GUINoCodeDiagram")]

    def test_other_generators_are_kept(self):
        ops = _plan(_editor_request("a CLI tool"), targets=["ClassDiagram"],
                    then_generate="django", kind="other")
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("generation", "django")]

    def test_a_gui_modify_is_kept(self):
        ops = _plan(_editor_request("rename the button", "GUINoCodeDiagram"), "modify_model",
                    targets=["ClassDiagram", "GUINoCodeDiagram"], kind="other")
        assert _plan_shape(ops) == [("model", "ClassDiagram"), ("model", "GUINoCodeDiagram")]

    @pytest.mark.parametrize("kind", [None, "web_app", "backend"])
    def test_other_kinds_keep_the_web_app_plan(self, kind):
        ops = _plan(_editor_request(_WEB_APP_MSG), targets=["ClassDiagram", "GUINoCodeDiagram"], kind=kind)
        assert _plan_shape(ops) == _WEB_APP_PLAN


# ---------------------------------------------------------------------------
# Per-step request text
# ---------------------------------------------------------------------------

class TestStepRequests:
    def test_each_step_of_a_multi_target_plan_gets_the_message_and_its_part(self):
        message = "an order system with its lifecycle and the refund process"
        ops = _plan(_editor_request(message), targets=["ClassDiagram", "StateMachineDiagram", "BPMN"])
        labels = ["class diagram", "state machine", "BPMN process"]
        for op, label in zip(ops, labels):
            assert op["request"] == (
                f"{message}\n\n"
                f"This step covers only the {label}. "
                "The other diagrams this request names are handled in their own steps."
            )

    def test_an_added_prerequisite_is_not_a_named_target(self):
        message = "rename the agent's states, then generate the agent"
        ops = _plan(_editor_request(message), "modify_model", targets=["StateMachineDiagram"],
                    then_generate="agent")
        assert _plan_shape(ops) == [
            ("model", "AgentDiagram"), ("model", "StateMachineDiagram"), ("generation", "agent"),
        ]
        assert ops[0]["request"] == f"create AgentDiagram for: {message}"
        assert ops[1]["request"] == message


# ---------------------------------------------------------------------------
# Which diagram types the workspace already has
# ---------------------------------------------------------------------------

class TestWorkspaceDiagramTypes:
    def test_a_new_editor_project_has_no_diagrams(self):
        assert _get_workspace_diagram_types(_editor_request("hello")) == set()

    def test_tabs_with_content_are_present(self):
        request = _editor_request("hello", classes=True, screens=True)
        assert _get_workspace_diagram_types(request) == {"ClassDiagram", "GUINoCodeDiagram"}

    def test_a_gui_page_without_components_is_not_screens(self):
        request = _editor_request("hello", classes=True)
        assert _get_workspace_diagram_types(request) == {"ClassDiagram"}

    @pytest.mark.parametrize("diagram_type, content", [
        ("ObjectDiagram", {"elements": {"o1": {"id": "o1", "name": "book1", "type": "Object"}}}),
        ("StateMachineDiagram", {"elements": {"s1": {"id": "s1", "name": "Open", "type": "State"}}}),
        ("AgentDiagram", {"elements": {"a1": {"id": "a1", "name": "greet", "type": "AgentState"}}}),
        ("BPMN", {"elements": {"t1": {"id": "t1", "name": "Ship order", "type": "BPMNTask"}}}),
        ("ComponentDiagram", {"elements": {"k1": {"id": "k1", "name": "Billing", "type": "Component"}}}),
        ("KnowledgeGraphDiagram", {"nodes": [{"id": "n1", "label": "Book"}]}),
    ])
    def test_each_type_is_present_once_it_has_content(self, diagram_type, content):
        request = _editor_request("hello")
        request.context.project_snapshot["diagrams"][diagram_type][0]["model"].update(content)
        assert _get_workspace_diagram_types(request) == {diagram_type}

    def test_any_tab_with_content_counts(self):
        request = _editor_request("hello")
        tabs = request.context.project_snapshot["diagrams"]["ClassDiagram"]
        tabs.append({"id": "second", "title": "Second", "model": {"elements": {"c1": dict(_BOOK_CLASS)}}})
        assert _get_workspace_diagram_types(request) == {"ClassDiagram"}

    @pytest.mark.parametrize("diagram_type, content", [
        # Small real diagrams: nothing in them is a "typical" element.
        ("ClassDiagram", {"elements": {
            "c1": {"id": "c1", "name": "Shape", "type": "AbstractClass"},
            "e1": {"id": "e1", "name": "Colour", "type": "Enumeration"},
        }}),
        ("QuantumCircuitDiagram", {"cols": [["H", 1], [1, "X"], ["Z", 1]]}),
        ("QuantumCircuitDiagram", {"cols": [[1, "H"]]}),
        ("StateMachineDiagram", {"elements": {"i1": {"id": "i1", "name": "", "type": "StateInitialNode"}}}),
    ])
    def test_a_small_diagram_is_present(self, diagram_type, content):
        request = _editor_request("hello")
        request.context.project_snapshot["diagrams"][diagram_type][0]["model"].update(content)
        assert _get_workspace_diagram_types(request) == {diagram_type}

    def test_a_quantum_circuit_of_empty_cells_is_absent(self):
        request = _editor_request("hello")
        request.context.project_snapshot["diagrams"]["QuantumCircuitDiagram"][0]["model"]["cols"] = [[1, 1], [1]]
        assert _get_workspace_diagram_types(request) == set()

    @pytest.mark.parametrize("diagram_type", sorted(_EDITOR_DEFAULT_PROJECT["diagrams"]))
    def test_a_tab_without_a_model_is_absent(self, diagram_type):
        request = _editor_request("hello")
        request.context.project_snapshot["diagrams"][diagram_type][0]["model"] = None
        assert _get_workspace_diagram_types(request) == set()

    def test_summaries_stand_in_when_no_snapshot_was_sent(self):
        request = _make_request("hello")
        request.context.diagram_summaries = [{"diagramType": "ClassDiagram", "title": "Shop"}]
        assert _get_workspace_diagram_types(request) == {"ClassDiagram"}

    def test_summaries_of_empty_tabs_do_not_make_them_present(self):
        # The agent derives one summary per tab when the editor sends none.
        request = _editor_request("hello")
        request.context.diagram_summaries = [
            {"diagramType": diagram_type, "diagramId": tabs[0]["id"], "title": tabs[0]["title"]}
            for diagram_type, tabs in request.context.project_snapshot["diagrams"].items()
        ]
        assert _get_workspace_diagram_types(request) == set()


class TestTabHasContent:
    @pytest.mark.parametrize("tab, expected", [
        ({"elements": {"c1": dict(_BOOK_CLASS)}}, True),  # legacy: the tab is the model
        ({"elements": {}, "relationships": {}}, False),
        ({"model": {"elements": {"c1": dict(_BOOK_CLASS)}}}, True),
        ({"model": {}}, False),
        ({"model": {"version": "3.0.0"}}, True),  # an unknown shape is not judged empty
        ("not a tab", False),
        (None, False),
    ])
    def test_shapes(self, tab, expected):
        assert _tab_has_content(tab) is expected


# ---------------------------------------------------------------------------
# execute_planned_operations reads the cached verdict
# ---------------------------------------------------------------------------

class TestExecutePlannedOperationsReadsTheVerdict:
    @staticmethod
    def _planner_kwargs(verdict, **kwargs):
        from unittest.mock import MagicMock, patch

        import execution.planning as planning
        from common.session_keys import UNIFIED_CLASSIFICATION
        from tests.conftest import FakeSession

        session = FakeSession()
        session.set(UNIFIED_CLASSIFICATION, verdict)
        planner = MagicMock(return_value=[])
        with patch.object(planning, "plan_assistant_operations", planner), \
             patch.object(planning, "reply_message"):
            planning.execute_planned_operations(
                session, _make_request("a bookshop with screens"), "complete_system", **kwargs,
            )
        return planner.call_args.kwargs

    @staticmethod
    def _verdict():
        from routing.unified_classifier import UnifiedClassification

        return UnifiedClassification(
            intent="create_complete_system_intent",
            target_diagram_type="GUINoCodeDiagram",
            also_diagram_types=["ClassDiagram", "BPMN"],
            then_generate="django",
            reason="test",
        )

    def test_targets_and_generator_come_from_the_verdict(self):
        kwargs = self._planner_kwargs(self._verdict())
        assert kwargs["targets"] == ["GUINoCodeDiagram", "ClassDiagram", "BPMN"]
        assert kwargs["then_generate"] == "django"
        assert kwargs["default_mode"] == "complete_system"

    def test_use_verdict_false_plans_the_default(self):
        kwargs = self._planner_kwargs(self._verdict(), use_verdict=False)
        assert kwargs["targets"] == []
        assert kwargs["then_generate"] is None

    def test_no_cached_verdict_plans_the_default(self):
        kwargs = self._planner_kwargs(None)
        assert kwargs["targets"] == []
        assert kwargs["then_generate"] is None


class TestVerdictTargets:
    """Review of 2026-11-30: a verdict that leaves the main diagram unset (stay
    on the open one) and names a further one lost the open diagram's part."""

    @staticmethod
    def _verdict(**fields):
        from routing.unified_classifier import UnifiedClassification

        return UnifiedClassification(intent="modify_model_intent", reason="t", **fields)

    def test_the_open_diagram_leads_when_only_further_diagrams_are_named(self):
        from orchestrator import verdict_targets

        request = _make_request("add an email to Customer and a support chatbot")
        targets = verdict_targets(self._verdict(also_diagram_types=["AgentDiagram"]), request, "modify_model")
        assert targets == ["ClassDiagram", "AgentDiagram"]

    def test_a_new_app_with_only_the_screens_named_still_takes_the_web_app_route(self):
        from orchestrator import verdict_targets

        request = _editor_request("a bakery site with an order page")
        targets = verdict_targets(self._verdict(also_diagram_types=["GUINoCodeDiagram"]), request, "complete_system")
        assert _plan_shape(_plan(request, targets=targets)) == [
            ("model", "ClassDiagram"), ("model", "GUINoCodeDiagram"), ("generation", "web_app")]

    def test_nothing_named_stays_empty_and_no_verdict_is_fine(self):
        from orchestrator import verdict_targets

        request = _make_request("add a price")
        assert verdict_targets(self._verdict(), request, "modify_model") == []
        assert verdict_targets(None, request, "modify_model") == []
