"""Design flaws of a generated class diagram and GUI that each cost the code
agent turns or shipped a visible defect (one free-tier session):

* one enumeration mixing literal styles (``reviewer``, ``PCMember``);
* a three-column grid nested in each column of another three-column grid,
  one card each, so every card rendered ~50 px wide;
* two attributes of one class flagged as the identifier, while the classes
  with an obvious identifier had none (the flags form ONE combined key);
* a shortcut association beside a path that already reaches the same class,
  bookkeeping timestamps as required data, a metric card filtered on the
  current year as a literal, several controls opening the same dialog and
  menus listing the pages in a different order per page (prompt rules).

Review of those fixes: an identifier is flagged only where the user states
one (a wrong flag refuses real data), literals are respelled only in an empty
project (a screen, object or stored record elsewhere names them), and a fitted
grid keeps the narrow-screen rule of its class. Neutral examples only.
"""

import re
from unittest.mock import patch

import diagram_handlers.types.class_diagram_handler as handler_mod
from conversation import agent_context as ctx
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from diagram_handlers.types.gui_design_system import stylesheet_rules_from_tokens, theme_tokens
from diagram_handlers.types.gui_nocode_diagram_handler import (
    GUINoCodeDiagramHandler,
    _fit_nested_grids,
    _grid_column_count,
)
from execution import planning
from prompts import class_diagram as class_prompts
from prompts import gui as gui_prompts
from protocol.types import AssistantRequest, WorkspaceContext
from schemas import AuthoredSystemGUISpec
from schemas.class_diagram import AttributeSpec
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactClassSpec,
    CompactSystemClassSpec,
)
from schemas.requirements import RealizationSpec
from tests.conftest import FakeSession
from utilities.model_utils import project_is_empty

GEN_PROMPT = class_prompts.SYSTEM_GENERATION_PROMPT
REASONING = class_prompts.reasoning_prompt("an order system")


# ---------------------------------------------------------------------------
# Enumeration literals: one naming style per enumeration
# ---------------------------------------------------------------------------

def _enum_spec(literals, default=None, constraints=()):
    return {
        "classes": [
            {"className": "Priority", "isEnumeration": True,
             "attributes": [{"name": n} for n in literals]},
            {"className": "Ticket", "attributes": [
                {"name": "priority", "type": "Priority", "defaultValue": default}]},
        ],
        "relationships": [],
        "constraints": list(constraints),
    }


def _literals(spec):
    return [a["name"] for a in spec["classes"][0]["attributes"]]


class TestEnumLiteralStyle:
    def test_mixed_styles_become_upper_snake_case(self):
        spec = _enum_spec(["low", "Medium", "veryHigh", "URGENT", "PCReview"], default="veryHigh")
        renamed = ClassDiagramHandler(None)._unify_enum_literal_style(spec, "")
        assert _literals(spec) == ["LOW", "MEDIUM", "VERY_HIGH", "URGENT", "PC_REVIEW"]
        assert spec["classes"][1]["attributes"][0]["defaultValue"] == "VERY_HIGH"
        assert renamed == {"Priority": {
            "low": "LOW", "Medium": "MEDIUM", "veryHigh": "VERY_HIGH", "PCReview": "PC_REVIEW"}}

    def test_one_style_is_left_alone(self):
        handler = ClassDiagramHandler(None)
        for literals in (["Low", "Medium", "High"], ["low", "veryHigh"], ["LOW", "VERY_HIGH"]):
            spec = _enum_spec(literals)
            assert handler._unify_enum_literal_style(spec, "") == {}
            assert _literals(spec) == literals

    def test_a_literal_a_rule_names_is_left_alone(self):
        rule = "context Ticket inv notLow: self.priority <> Priority::low"
        spec = _enum_spec(["low", "Medium"], constraints=[{"context": "Ticket", "expression": rule}])
        handler = ClassDiagramHandler(None)
        assert handler._unify_enum_literal_style(spec, handler._member_references(spec)) == {}
        assert _literals(spec) == ["low", "Medium"]

    def test_colliding_literals_are_left_alone(self):
        spec = _enum_spec(["veryHigh", "VERY_HIGH"])
        assert ClassDiagramHandler(None)._unify_enum_literal_style(spec, "") == {}
        assert _literals(spec) == ["veryHigh", "VERY_HIGH"]


def _generate_helpdesk(monkeypatch, **kwargs):
    compact = CompactSystemClassSpec(
        name="Helpdesk",
        classes=[
            CompactClassSpec(n="Priority", a=["low", "Medium", "veryHigh"], m=[], k="enum"),
            CompactClassSpec(n="Ticket", a=["title: str", "priority: Priority"], m=[], k=""),
        ],
        rels=[], ocl=[],
        realizations=[RealizationSpec(requirement="R1", elements=["Priority.veryHigh"])],
    )
    monkeypatch.setattr(handler_mod, "COMPACT_SPEC_ENABLED", True)
    monkeypatch.setattr(handler_mod, "extract_requirements", lambda handler, text: [
        {"id": "R1", "kind": "data", "text": "A ticket can be very high priority"}])
    monkeypatch.setattr(handler_mod, "extraction_model", lambda handler: "model")
    handler = ClassDiagramHandler(None)
    monkeypatch.setattr(handler, "predict_two_pass_structured", lambda **kw: compact)
    result = handler.generate_complete_system(
        "a helpdesk", raw_request="a helpdesk", record_requirements=True, **kwargs)
    enum = next(c for c in result["systemSpec"]["classes"] if c["className"] == "Priority")
    return [a["name"] for a in enum["attributes"]], result["realizations"][0]["elements"][0]["name"]


class TestLiteralsRespelledOnlyInANewProject:
    def test_respelled_in_a_new_project_with_its_realization(self, monkeypatch):
        assert _generate_helpdesk(monkeypatch, new_project=True) == (
            ["LOW", "MEDIUM", "VERY_HIGH"], "VERY_HIGH")

    def test_kept_when_the_caller_does_not_say_the_project_is_new(self, monkeypatch):
        assert _generate_helpdesk(monkeypatch) == (["low", "Medium", "veryHigh"], "veryHigh")

    def test_kept_when_the_diagram_being_replaced_has_elements(self, monkeypatch):
        existing = {"elements": {"c1": {"type": "Enumeration", "name": "Priority"}}, "relationships": {}}
        assert _generate_helpdesk(monkeypatch, new_project=True, existing_model=existing) == (
            ["low", "Medium", "veryHigh"], "veryHigh")

    def test_rule_16_respells_but_never_renames_an_existing_literal(self):
        assert "each spelled in UPPER_SNAKE_CASE (awaiting payment => AWAITING_PAYMENT)" in GEN_PROMPT
        assert ("An enumeration the workspace already holds keeps its literals exactly as they "
                "are written there") in GEN_PROMPT
        assert "never rename one" not in GEN_PROMPT


def _uml(elements=None):
    return {"model": {"type": "X", "elements": elements or {}, "relationships": {}}}


def _gui(components):
    return {"model": {"pages": [{"name": "Home", "frames": [
        {"component": {"type": "wrapper", "components": components}}]}], "styles": []}}


def _seeded_diagrams():
    """A new project as the editor creates it: every UML diagram empty, the GUI
    with one empty page, an empty circuit."""
    return {
        "ClassDiagram": [_uml()], "ObjectDiagram": [_uml()], "StateMachineDiagram": [_uml()],
        "AgentDiagram": [_uml()], "UserDiagram": [_uml()], "GUINoCodeDiagram": [_gui([])],
        "QuantumCircuitDiagram": [{"model": {"cols": []}}],
        "KnowledgeGraphDiagram": [{"model": {"nodes": [], "edges": []}}],
    }


def _context(diagrams, **kwargs):
    return WorkspaceContext(project_snapshot={"id": "p1", "diagrams": diagrams}, **kwargs)


class TestProjectIsEmpty:
    def test_a_seeded_project_is_empty(self):
        assert project_is_empty(_context(_seeded_diagrams()))

    def test_any_diagram_with_content_makes_it_not_empty(self):
        for dtype, entry in (
            ("GUINoCodeDiagram", _gui([{"tagName": "section"}])),
            ("ObjectDiagram", _uml({"o1": {"type": "Object"}})),
            ("StateMachineDiagram", _uml({"s1": {"type": "State"}})),
            ("AgentDiagram", _uml({"a1": {"type": "AgentState"}})),
            ("ClassDiagram", _uml({"e1": {"type": "Enumeration"}})),
        ):
            diagrams = _seeded_diagrams()
            diagrams[dtype] = [_uml(), entry]
            assert not project_is_empty(_context(diagrams)), dtype

    def test_an_app_or_repo_with_code_makes_it_not_empty(self):
        assert not project_is_empty(_context(_seeded_diagrams(), github_repo={"has_code": True}))
        assert not project_is_empty(_context(_seeded_diagrams(), last_generation={"request": "x"}))

    def test_no_snapshot_proves_nothing(self):
        assert not project_is_empty(WorkspaceContext())


class TestNewProjectReachesTheHandler:
    def _new_project_flag(self, monkeypatch, diagrams):
        seen = {}

        class _Handler:
            def generate_complete_system(self, prompt, **kw):
                seen.update(kw)
                return {"action": "inject_complete_system", "message": "Built.",
                        "systemSpec": {"classes": [{"className": "Order"}], "relationships": []}}

        class _Factory:
            def get_handler(self, dtype):
                return _Handler()

        monkeypatch.setattr(ctx, "diagram_factory", _Factory())
        request = AssistantRequest(message="an order system", context=_context(diagrams))
        plan = [{"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system",
                 "request": "an order system"}]
        with patch.object(planning, "plan_assistant_operations", return_value=plan):
            planning.execute_planned_operations(FakeSession(), request, "complete_system", None)
        return seen["new_project"]

    def test_true_in_a_new_project(self, monkeypatch):
        assert self._new_project_flag(monkeypatch, _seeded_diagrams()) is True

    def test_false_when_a_screen_exists(self, monkeypatch):
        diagrams = _seeded_diagrams()
        diagrams["GUINoCodeDiagram"] = [_gui([{"tagName": "section"}])]
        assert self._new_project_flag(monkeypatch, diagrams) is False


# ---------------------------------------------------------------------------
# The external-identifier flag: only where the user states one; one key
# ---------------------------------------------------------------------------

class TestExternalIdMeaning:
    def test_prompt_flags_only_a_stated_identifier(self):
        assert ("set isExternalId=true (compact encoding: the '!' suffix, 'roomNumber: str!') on an "
                "attribute ONLY when the user states or clearly implies that it identifies objects "
                "of that class") in GEN_PROMPT
        assert "is unique or is used to look one up, or they name it as the thing's own code" in GEN_PROMPT
        assert ("When the user says nothing of the kind about a class, flag NOTHING on it, "
                "even an email") in GEN_PROMPT
        # The domain-inferred identifier it replaces invented uniqueness.
        assert "else the attribute its domain plainly identifies it by" not in GEN_PROMPT
        assert "a person's email" not in GEN_PROMPT
        assert "NEVER invent constraints" in GEN_PROMPT

    def test_prompt_says_the_flags_form_one_key(self):
        assert ("The flagged attributes of a class TOGETHER form its key, so flag ONE "
                "attribute per class") in GEN_PROMPT
        assert "two flags make the values unique only as a pair" in GEN_PROMPT

    def test_prompt_sends_further_uniqueness_to_the_enforced_invariant(self):
        assert "A further attribute the user says must be unique ON ITS OWN is not flagged" in GEN_PROMPT
        assert ("write it as an invariant of exactly this form, context Customer inv uniqueUsername: "
                "Customer.allInstances()->isUnique(username) — the generators turn exactly that "
                "form into a unique column") in GEN_PROMPT
        assert "ignored by the generators" not in GEN_PROMPT

    def test_reasoning_plans_a_stated_identifier_only(self):
        assert "Did the user state or clearly imply that an attribute identifies" in REASONING
        assert "on none where the user said nothing of the kind" in REASONING
        assert "plan the invariant C.allInstances()->isUnique(attr)" in REASONING
        assert "a person's email" not in REASONING
        assert "Which attribute identifies each object to its users" not in REASONING

    def test_schemas_flag_a_stated_identifier_only(self):
        full = AttributeSpec.model_fields["isExternalId"].description
        compact = CompactClassSpec.model_fields["a"].description
        assert full.startswith("True only when the user states or clearly implies")
        assert "False when the user said nothing of the kind" in full
        assert "together form its key" in full
        assert "'!' suffix only if the user states or clearly implies" in compact
        assert "none otherwise" in compact and "together form its key" in compact
        assert "the identifier the user states or clearly implies" in COMPACT_ENCODING_RULES
        assert "none when the user names none; usually one per class" in COMPACT_ENCODING_RULES
        for text in (full, compact, COMPACT_ENCODING_RULES):
            assert "identifies the object to its users" not in text
        assert "its value must be unique" not in full


# ---------------------------------------------------------------------------
# Prompt rules: shortcut links, bookkeeping timestamps
# ---------------------------------------------------------------------------

class TestClassPromptRules:
    def test_no_shortcut_link_beside_a_path(self):
        assert "NO SHORTCUT LINKS" in GEN_PROMPT
        assert "Add a direct link only when the two may legitimately differ" in GEN_PROMPT
        assert "plan no direct link between them unless the two may differ" in REASONING

    def test_timestamps_are_not_asked_for(self):
        assert "include timestamps" not in GEN_PROMPT
        assert "(timestamps," not in GEN_PROMPT
        assert ("No record-keeping timestamps (createdAt, updatedAt) unless the user asks "
                "for them") in GEN_PROMPT


# ---------------------------------------------------------------------------
# GUI: a grid nested in a grid cell gets no more columns than children
# ---------------------------------------------------------------------------

def _card(text):
    return f"<div class='ds-card'><h3>{text}</h3><p>{text} details</p></div>"


def _generate(html, css):
    handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
    handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(
        projectName="Shop", css=css, pages=[{"name": "Home", "sections": [{"html": html}]}])
    result = handler.generate_complete_system("a shop")
    assert result["action"] == "inject_complete_system"
    return result["model"]


def _classes(node):
    return node.get("classes") or str((node.get("attributes") or {}).get("class", "")).split()


def _by_class(model, name):
    found = []

    def walk(node):
        if isinstance(node, dict):
            if name in _classes(node):
                found.append(node)
            for child in node.get("components") or []:
                walk(child)

    walk(model["pages"][0]["frames"][0]["component"])
    return found


def _rule_class(rule):
    selectors = rule.get("selectors") or []
    if len(selectors) == 1:
        return selectors[0]["name"] if isinstance(selectors[0], dict) else selectors[0]
    match = re.fullmatch(r"\.([\w-]+)", str(rule.get("selectorsAdd") or "").strip())
    return match.group(1) if match else None


def _columns_at(node, styles, width, media_last=False):
    """The grid-template-columns a browser applies to *node* at *width* px,
    for rules on one class each (equal specificity: the last match wins) and
    ``(max-width: Npx)`` media. ``media_last`` orders the media rules after the
    plain ones, as the GUI editor writes its CSS; otherwise source order, as
    the generated app's stylesheet keeps it."""
    rules = sorted(styles, key=lambda r: bool(r.get("mediaText"))) if media_last else styles
    value = None
    for rule in rules:
        if _rule_class(rule) not in _classes(node) or "grid-template-columns" not in rule.get("style", {}):
            continue
        media = rule.get("mediaText")
        if media and width > int(re.search(r"max-width:\s*(\d+)px", media).group(1)):
            continue
        value = rule["style"]["grid-template-columns"]
    return (node.get("style") or {}).get("grid-template-columns", value)


GRID_CSS = (".app-grid3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }"
            " @media (max-width: 640px) { .app-grid3 { grid-template-columns: 1fr; } }")


class TestNestedGrids:
    def test_a_grid_in_each_column_of_a_grid_fits_its_one_card(self):
        inner = "".join(f"<div class='app-grid3'>{_card(t)}</div>" for t in ("Open", "Closed", "Late"))
        model = _generate(
            f"<section class='ds-section'><h2>Overview</h2><div class='app-grid3'>{inner}</div></section>",
            GRID_CSS)
        outer, *inners = _by_class(model, "app-grid3")
        assert _classes(outer) == ["app-grid3"]
        assert len(inners) == 3
        for grid in inners:
            assert _classes(grid) == ["app-grid3", "app-grid3--fit-1"]
            assert "grid-template-columns" not in (grid.get("style") or {})
            for media_last in (False, True):
                assert _columns_at(grid, model["styles"], 1280, media_last) == "repeat(1, minmax(0, 1fr))"
                assert _columns_at(grid, model["styles"], 375, media_last) == "1fr"
        assert sum(_rule_class(r) == "app-grid3--fit-1" for r in model["styles"]) == 2

    def test_two_cards_stay_one_column_on_a_phone(self):
        """Fitted with an inline style, a two-card row stayed two columns on a
        phone: the inline value beats the design system's media rule."""
        styles = stylesheet_rules_from_tokens(theme_tokens("default"))
        inner = {"tagName": "div", "attributes": {"class": "ds-grid-3"},
                 "components": [{"tagName": "div"}, {"tagName": "div"}]}
        outer = {"tagName": "div", "attributes": {"class": "ds-grid-3"},
                 "components": [inner, {"tagName": "div"}, {"tagName": "div"}]}
        page = {"frames": [{"component": {"components": [outer]}}]}
        phone_before = _columns_at(inner, styles, 375)
        assert phone_before == "1fr"

        assert _fit_nested_grids([page], styles) == 1

        for media_last in (False, True):
            assert _columns_at(inner, styles, 1280, media_last) == "repeat(2, minmax(0, 1fr))"
            assert _columns_at(inner, styles, 375, media_last) == phone_before
            assert _columns_at(outer, styles, 1280, media_last) == "repeat(3, minmax(0, 1fr))"

    def test_a_grid_with_inline_columns_gets_inline_columns(self):
        inner = {"tagName": "div", "style": {"display": "grid", "grid-template-columns": "1fr 1fr 1fr"},
                 "components": [{"tagName": "div"}]}
        outer = {"tagName": "div", "style": {"display": "grid", "grid-template-columns": "1fr 1fr"},
                 "components": [inner, {"tagName": "div"}]}
        styles = []
        assert _fit_nested_grids([{"frames": [{"component": outer}]}], styles) == 1
        assert inner["style"]["grid-template-columns"] == "repeat(1, minmax(0, 1fr))"
        assert styles == []

    def test_compound_selectors_are_not_counted(self):
        styles = [{"selectors": [], "selectorsAdd": ".overview .app-grid3",
                   "style": {"display": "grid", "grid-template-columns": "repeat(3, 1fr)"}},
                  {"selectors": [{"name": "app-row"}, {"name": "wide"}],
                   "style": {"display": "grid", "grid-template-columns": "repeat(3, 1fr)"}},
                  {"selectors": [{"name": "ds-grid-3"}],
                   "style": {"display": "grid", "grid-template-columns": "repeat(3, 1fr)"}}]
        inners = [{"tagName": "div", "attributes": {"class": c}, "components": [{"tagName": "div"}]}
                  for c in ("app-grid3", "app-row wide")]
        outer = {"tagName": "div", "attributes": {"class": "ds-grid-3"},
                 "components": [*inners, {"tagName": "div"}]}
        assert _fit_nested_grids([{"frames": [{"component": outer}]}], styles) == 0
        assert [_classes(n) for n in inners] == [["app-grid3"], ["app-row", "wide"]]

    def test_clean_layouts_are_untouched(self):
        # A top-level grid holding one card, and a nested grid with a card per column.
        full = "".join(_card(t) for t in ("A", "B", "C"))
        html = (f"<section class='ds-section'><h2>Plans</h2><div class='app-grid3'>{_card('Solo')}</div>"
                f"<div class='app-grid3'><div class='app-grid3'>{full}</div></div></section>")
        model = _generate(html, GRID_CSS)
        assert all(_classes(g) == ["app-grid3"] and "grid-template-columns" not in (g.get("style") or {})
                   for g in _by_class(model, "app-grid3"))
        assert not any("--fit-" in str(_rule_class(r)) for r in model["styles"])

    def test_column_count(self):
        assert _grid_column_count("repeat(3, minmax(0, 1fr))") == 3
        assert _grid_column_count("1fr 2fr minmax(120px, 1fr)") == 3
        assert _grid_column_count("[start] 1fr [mid] 1fr [end]") == 2
        assert _grid_column_count("repeat(auto-fill, minmax(200px, 1fr))") == 0
        assert _grid_column_count("none") == 0


# ---------------------------------------------------------------------------
# GUI prompt rules: relative periods, one control per action, one page order
# ---------------------------------------------------------------------------

class TestGuiPromptRules:
    def test_no_current_year_as_a_fixed_filter_value(self):
        prompt = gui_prompts.complete_system_prompt("default", "", "", "", "")
        assert ("a period relative to today ('this year', 'this month') is such a condition, "
                "so never write the current year or date as the fixed value") in prompt

    def test_one_control_per_action_and_one_page_order(self):
        block = gui_prompts.interactions_block(True)
        assert ("never two buttons, or a button and a link, that open the same dialog"
                in block)
        assert "A menu you author lists the pages in the same order on every page." in block

