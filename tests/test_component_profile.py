"""The Component profile the agent emits: five typed dependencies and their rules.

BESSER #850 / editor #315 retired «has», «delegates», «revises», «granted» and
«implements». The editor's converter throws on a dependency whose agent roles
do not fit («supervises» must run supervision -> solution, «submits» solution ->
supervision, «collaborates» joins two distinct agents of the same role, once
per pair) and the backend refuses to export one. The handler checks the LLM's
output against those rules and says in the reply what it changed.
"""

import pytest

from diagram_handlers.types.component_diagram_handler import ComponentDiagramHandler
from schemas import ComponentDependencySpec, ComponentModificationResponse, SystemComponentSpec
from schemas.component_diagram import AGENTIC_EDGE_KIND_TOKENS

_COMPONENTS = [
    {"id": "lead", "name": "Lead", "stereotype": "supervision"},
    {"id": "coder", "name": "Coder", "stereotype": "solution"},
    {"id": "tester", "name": "Tester", "stereotype": "solution"},
    {"id": "lint", "name": "Lint", "stereotype": "skill"},
    {"id": "gpt", "name": "GPT", "stereotype": "llm"},
    {"id": "repo", "name": "Repo", "stereotype": "db"},
]


def _generate(monkeypatch, dependencies):
    spec = SystemComponentSpec.model_validate({
        "systemName": "Team", "components": _COMPONENTS, "dependencies": dependencies,
    })
    monkeypatch.setattr(ComponentDiagramHandler, "predict_two_pass_structured", lambda self, **kw: spec)
    return ComponentDiagramHandler(None).generate_complete_system("a coding team")


def _edges(result):
    return [
        (dep["source"], dep["target"], dep["stereotype"], dep["collaborationDirection"])
        for dep in result["systemSpec"]["dependencies"]
    ]


class TestSchema:
    def test_offers_the_five_kinds(self):
        assert AGENTIC_EDGE_KIND_TOKENS == ("knows", "uses", "supervises", "submits", "collaborates")
        prop = ComponentDependencySpec.model_json_schema()["properties"]["stereotype"]
        advertised = [v for option in prop["anyOf"] for v in option.get("enum", [])]
        assert advertised == list(AGENTIC_EDGE_KIND_TOKENS)

    def test_no_dependency_is_uses_by_default(self):
        # «uses» towards a skill or an agent fails the backend export.
        assert ComponentDependencySpec(source="a", target="b").stereotype is None

    @pytest.mark.parametrize("retired", ["has", "delegates", "revises", "granted", "implements"])
    def test_a_retired_kind_still_parses_so_the_handler_can_map_it(self, retired):
        # A JSON-mode model may still answer with one; failing the whole reply would lose the diagram.
        assert ComponentDependencySpec(source="a", target="b", stereotype=retired).stereotype == retired


class TestGeneratedDependencies:
    def test_valid_edges_are_kept_and_the_reply_says_nothing(self, monkeypatch):
        deps = [
            {"source": "lead", "target": "coder", "stereotype": "supervises"},
            {"source": "coder", "target": "lead", "stereotype": "submits"},
            {"source": "coder", "target": "tester", "stereotype": "collaborates", "collaborationDirection": "directed"},
            {"source": "coder", "target": "lint", "stereotype": "knows"},
            {"source": "coder", "target": "gpt", "stereotype": "uses"},
            {"source": "gpt", "target": "repo"},
        ]
        result = _generate(monkeypatch, deps)
        assert _edges(result) == [
            ("lead", "coder", "supervises", None),
            ("coder", "lead", "submits", None),
            ("coder", "tester", "collaborates", "directed"),
            ("coder", "lint", "knows", None),
            ("coder", "gpt", "uses", None),
            ("gpt", "repo", None, None),
        ]
        assert "Component profile" not in result["message"]

    def test_retired_kinds_map_only_where_the_endpoints_fit(self, monkeypatch):
        result = _generate(monkeypatch, [
            {"source": "coder", "target": "lint", "stereotype": "has"},
            {"source": "coder", "target": "gpt", "stereotype": "has"},
            {"source": "coder", "target": "lead", "stereotype": "revises"},
            {"source": "coder", "target": "tester", "stereotype": "revises"},
            {"source": "lead", "target": "tester", "stereotype": "delegates"},
            {"source": "coder", "target": "tester", "stereotype": "delegates"},
            {"source": "coder", "target": "repo", "stereotype": "granted"},
            {"source": "gpt", "target": "repo", "stereotype": "implements"},
        ])
        assert [edge[2] for edge in _edges(result)] == [
            "knows", None, "submits", None, "supervises", None, None, None,
        ]
        message = result["message"]
        assert "Coder → Lint: «has» is retired; it is now «knows»." in message
        assert "Coder → GPT: «has» is retired; it is now a plain dependency." in message
        assert message.count("is retired") == 8

    def test_a_reversed_supervision_edge_is_flipped(self, monkeypatch):
        result = _generate(monkeypatch, [
            {"source": "coder", "target": "lead", "stereotype": "supervises"},
            {"source": "lead", "target": "tester", "stereotype": "submits"},
        ])
        assert _edges(result) == [("lead", "coder", "supervises", None), ("tester", "lead", "submits", None)]
        assert "Coder → Lead: «supervises» goes from a supervision agent to a solution agent; I reversed it." \
            in result["message"]

    def test_knows_and_uses_follow_the_target(self, monkeypatch):
        result = _generate(monkeypatch, [
            {"source": "coder", "target": "lint", "stereotype": "uses"},
            {"source": "coder", "target": "repo", "stereotype": "knows"},
            {"source": "coder", "target": "tester", "stereotype": "uses"},
        ])
        assert [edge[2] for edge in _edges(result)] == ["knows", "uses", None]

    def test_collaborations_are_one_per_pair_between_peers(self, monkeypatch):
        result = _generate(monkeypatch, [
            {"source": "coder", "target": "tester", "stereotype": "collaborates"},
            {"source": "tester", "target": "coder", "stereotype": "collaborates"},
            {"source": "coder", "target": "coder", "stereotype": "collaborates"},
            {"source": "lead", "target": "coder", "stereotype": "collaborates"},
        ])
        assert _edges(result) == [
            ("coder", "tester", "collaborates", "reciprocal"),
            ("lead", "coder", None, None),
        ]
        message = result["message"]
        assert "Tester ↔ Coder: merged a second collaboration into the first." in message
        assert "Coder: dropped a collaboration with itself." in message
        assert "Lead → Coder: «collaborates» connects two agents with the same role" in message

    def test_a_collaboration_without_a_direction_is_written_as_reciprocal(self, monkeypatch):
        # Editors up to 9.0.3 copy a null direction onto the edge, and the backend rejects null.
        result = _generate(monkeypatch, [{"source": "coder", "target": "tester", "stereotype": "collaborates"}])
        assert _edges(result) == [("coder", "tester", "collaborates", "reciprocal")]


_MODEL = {
    "elements": {
        "c-lead": {"id": "c-lead", "type": "Component", "name": "Lead", "stereotype": "supervision"},
        "c-coder": {"id": "c-coder", "type": "Component", "name": "Coder", "stereotype": "solution"},
        "c-tester": {"id": "c-tester", "type": "Component", "name": "Tester", "stereotype": "solution"},
    },
    "relationships": {
        "d-1": {"id": "d-1", "type": "ComponentDependency", "stereotype": "collaborates",
                "source": {"element": "c-coder"}, "target": {"element": "c-tester"}},
    },
}


def _modify(monkeypatch, mods, model=_MODEL):
    response = ComponentModificationResponse.model_validate({"modifications": mods, "message": "ok"})
    monkeypatch.setattr(ComponentDiagramHandler, "predict_structured", lambda self, *a, **k: response)
    return ComponentDiagramHandler(None).generate_modification("edit the team", current_model=model)


def _added(result):
    mods = result.get("modifications") or [result["modification"]]
    return [
        (m["changes"]["source"], m["changes"]["target"], m["changes"]["dependencyStereotype"],
         m["changes"]["collaborationDirection"])
        for m in mods if m["action"] == "add_dependency"
    ]


class TestAddedDependencies:
    def test_roles_include_components_added_in_the_same_batch(self, monkeypatch):
        result = _modify(monkeypatch, [
            {"action": "add_component", "target": {"elementName": "Critic"}, "changes": {"stereotype": "supervision"}},
            {"action": "add_component", "target": {"elementName": "Style"}, "changes": {"stereotype": "skill"}},
            {"action": "add_dependency", "target": {}, "changes": {"source": "Tester", "target": "Critic",
                                                                     "dependencyStereotype": "supervises"}},
            {"action": "add_dependency", "target": {}, "changes": {"source": "Tester", "target": "Style",
                                                                     "dependencyStereotype": "has"}},
        ])
        assert _added(result) == [("Critic", "Tester", "supervises", None), ("Tester", "Style", "knows", None)]
        assert "Tester → Critic: «supervises» goes from a supervision agent to a solution agent; I reversed it." \
            in result["message"]
        assert "Tester → Style: «has» is retired; it is now «knows»." in result["message"]

    def test_a_role_change_earlier_in_the_batch_counts(self, monkeypatch):
        result = _modify(monkeypatch, [
            {"action": "modify_element", "target": {"elementId": "c-tester"}, "changes": {"stereotype": "supervision"}},
            {"action": "add_dependency", "target": {}, "changes": {"source": "c-tester", "target": "c-coder",
                                                                     "dependencyStereotype": "delegates"}},
        ])
        assert _added(result) == [("c-tester", "c-coder", "supervises", None)]

    def test_an_existing_collaboration_is_not_added_twice(self, monkeypatch):
        result = _modify(monkeypatch, [
            {"action": "add_dependency", "target": {}, "changes": {"source": "Coder", "target": "Tester",
                                                                     "dependencyStereotype": "collaborates"}},
            {"action": "add_dependency", "target": {}, "changes": {"source": "Coder", "target": "Lead",
                                                                     "dependencyStereotype": "submits"}},
        ])
        assert _added(result) == [("Coder", "Lead", "submits", None)]
        assert "Coder ↔ Tester: they already collaborate; I left that dependency out." in result["message"]

    def test_a_reverse_collaboration_is_kept_for_the_editor_to_merge(self, monkeypatch):
        result = _modify(monkeypatch, [
            {"action": "add_dependency", "target": {}, "changes": {"source": "Tester", "target": "Coder",
                                                                     "dependencyStereotype": "collaborates"}},
        ])
        assert _added(result) == [("Tester", "Coder", "collaborates", "reciprocal")]

    def test_a_batch_left_empty_explains_itself(self, monkeypatch):
        result = _modify(monkeypatch, [
            {"action": "add_dependency", "target": {}, "changes": {"source": "Coder", "target": "Coder",
                                                                     "dependencyStereotype": "collaborates"}},
        ])
        assert result["action"] == "assistant_message"
        assert "Coder: dropped a collaboration with itself." in result["message"]

    def test_an_empty_reply_still_gets_the_rephrase_help(self, monkeypatch):
        # Nothing was dropped by the profile check, so this is not "I left the diagram unchanged."
        result = _modify(monkeypatch, [])
        assert result["action"] == "assistant_message"
        assert "Could you rephrase it?" in result["message"]
        assert "add a UserService component to the Backend subsystem" in result["message"]

    def test_removing_a_saved_retired_edge_keeps_its_token(self, monkeypatch):
        # A diagram saved before the profile change still holds «has»; the editor matches it verbatim.
        model = {
            "elements": dict(_MODEL["elements"], **{
                "c-lint": {"id": "c-lint", "type": "Component", "name": "Lint", "stereotype": "skill"},
            }),
            "relationships": {"d-2": {"id": "d-2", "type": "ComponentDependency", "stereotype": "has",
                                      "source": {"element": "c-coder"}, "target": {"element": "c-lint"}}},
        }
        result = _modify(monkeypatch, [
            {"action": "remove_dependency", "target": {}, "changes": {"source": "Coder", "target": "Lint",
                                                                        "dependencyStereotype": "has"}},
        ], model=model)
        assert result["modification"]["changes"]["dependencyStereotype"] == "has"
