"""Sign-in, Docker files, a read-only API, API tests, extra routes and list search are options of the free generators.

"The web app with a login page" went to the Spec-Driven Agent, which spends the
user's key, and "the backend with Docker" too, though both come free.
"""

import ast
import os
import re
from pathlib import Path
from typing import get_args

import pytest

from codegen import generation_handler
from codegen.generation_handler import handle_generation_request, with_asked_options
from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG
from common.session_keys import UNIFIED_CLASSIFICATION
from prompts.classifier import SYSTEM_PROMPT
from protocol.types import AssistantRequest, WorkspaceContext
from routing import unified_classifier
from routing.unified_classifier import UnifiedClassification
from tests.conftest import MINIMAL_CLASS_MODEL, FakeSession
from tests.test_mixed_plan_generation_pause import _run_plan

SCREENS = {"pages": [{"name": "Home", "frames": [{"component": {"components": [{"type": "text"}]}}]}]}


def _verdict(generator_type, options, **fields):
    return UnifiedClassification(**{
        "intent": "generation_intent", "generation_route": "deterministic", "generator_type": generator_type,
        "generator_options": options, "reason": "r", **fields})


def _generate(generator_type, options, message="generate it", screens=True, kept=None):
    diagrams = {"ClassDiagram": [{"model": MINIMAL_CLASS_MODEL}]}
    if screens:
        diagrams["GUINoCodeDiagram"] = [{"model": SCREENS}]
    session = FakeSession()
    session.set(UNIFIED_CLASSIFICATION, _verdict(generator_type, options))
    return handle_generation_request(session, AssistantRequest(message=message, context=WorkspaceContext(
        active_diagram_type="ClassDiagram",
        project_snapshot={"name": "Shop", "diagrams": diagrams, "settings": {"generatorOptions": kept or {}}},
    )))


@pytest.mark.parametrize("generator_type, options, config", [
    ("web_app", ["sign_in"], {"accounts": True}),
    ("web_app", ["docker"], {"docker": True}),
    ("web_app", [], {}),
    ("backend", ["sign_in", "docker"], {"accounts": True, "docker": True}),
    ("java", ["sign_in"], {}),
    *((generator, options, config) for generator in ("web_app", "backend") for options, config in [
        (["read_only"], {"http_methods": ["GET"]}),
        (["no_docker"], {"docker": False}),
        (["tests"], {"tests": True}),
        (["list_search"], {"list_search": True}),
        (["read_only", "no_docker"], {"http_methods": ["GET"], "docker": False}),
    ]),
    ("backend", ["no_extra_routes"], {"extra_routes": ["none"]}),
    ("web_app", ["no_extra_routes"], {"extra_routes": ["auto"]}),  # the pages keep the routes they call
])
def test_an_option_asked_for_is_turned_on(generator_type, options, config):
    reply = _generate(generator_type, options)
    assert (reply["action"], reply["config"]) == ("trigger_generator", config)


def test_the_user_is_told_who_the_first_account_is():
    assert "the first account becomes the administrator" in _generate("web_app", ["sign_in"])["message"]
    assert "administrator" not in _generate("web_app", [])["message"]


def test_the_options_the_project_keeps_stay():
    """The editor adds them only to an empty config."""
    reply = _generate("web_app", ["sign_in"], kept={"web_app": {"list_search": True}})
    assert reply["config"] == {"accounts": True, "list_search": True}


@pytest.mark.parametrize("generator_type", ["web_app", "backend"])
def test_what_the_message_states_wins_over_what_the_project_keeps(generator_type):
    kept = {"http_methods": ["GET"], "docker": True, "tests": True, "extra_routes": ["none"], "list_search": True,
            "docs": False}
    options = ["no_read_only", "no_docker", "no_tests", "extra_routes", "no_list_search"]
    assert _generate(generator_type, options, kept={generator_type: kept})["config"] == {
        "http_methods": ["GET", "POST", "PUT", "DELETE"], "docker": False, "tests": False,
        "extra_routes": ["bulk", "paginated", "links"], "list_search": False, "docs": False}
    assert _generate(generator_type, ["docker"], kept={generator_type: {"docker": False}})["config"] == {"docker": True}


@pytest.mark.parametrize("options, config", [
    (["no_docker"], {"docker": False}), (["tests"], {"docker": True, "tests": True})])
def test_docker_kept_under_its_former_name_is_sent_under_the_new_one(options, config):
    assert _generate("backend", options, kept={"backend": {"docker_image": True}})["config"] == config


def test_django_is_switched_off_in_any_language():
    """Its reading of the message takes "ohne Docker" for a wish."""
    assert _generate("django", ["no_docker"], "django ohne Docker")["config"]["containerization"] is False


def test_the_answer_to_a_waiting_plan_can_change_a_setting():
    verdict = _verdict("backend", ["no_docker"])
    assert with_asked_options("backend", {"docker": True, "tests": True}, verdict) == {"docker": False, "tests": True}


def test_django_without_docker_stays_without():
    message = "django, not in docker, no docker please. project_name: shop, app_name: core"
    assert _generate("django", ["docker"], message)["config"]["containerization"] is False


def test_without_screens_the_way_to_a_sign_in_page_is_shown():
    assert "with a sign-in page" in _generate("web_app", ["sign_in"], screens=False)["message"]
    assert "sign-in" not in _generate("web_app", [], screens=False)["message"]


def test_a_plan_that_waits_for_the_go_ahead_keeps_them(monkeypatch):
    monkeypatch.setattr(FakeSession, "get", lambda self, key, default=None, _get=FakeSession.get: (
        _verdict(None, ["sign_in"], intent="create_complete_system_intent", then_generate="backend")
        if key == UNIFIED_CLASSIFICATION else _get(self, key, default)))
    _prompt, session = _run_plan([
        {"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system", "request": "design a store"},
        {"type": "generation", "generatorType": "backend", "config": {}},
    ])
    assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)["accounts"] is True


@pytest.mark.parametrize("sent, read", [(None, []), (["sign_in", "sso"], ["sign_in"]), ("docker", ["docker"]),
                                        (["no_docker", "graphql", None], ["no_docker"]), ({"docker": "maybe"}, [])])
def test_an_unknown_option_does_not_lose_the_verdict(sent, read):
    verdict = _verdict("backend", sent)
    assert (verdict.generator_options, verdict.generator_type) == (read, "backend")


def test_every_option_of_the_verdict_sets_something():
    options = set(get_args(unified_classifier._GENERATOR_OPTIONS))
    for generator_type in ("backend", "web_app"):
        assert set(generation_handler._GENERATOR_OPTIONS[generator_type]) == options
    assert not [option for option in options if option.removeprefix("no_") not in SYSTEM_PROMPT]


def test_every_option_exists_in_the_generator():
    root = Path(os.environ.get("BESSER_CHECKOUT") or "") / "besser" / "generators" / "registry.py"
    if not os.environ.get("BESSER_CHECKOUT") or not root.is_file():
        pytest.skip("no BESSER checkout (set BESSER_CHECKOUT)")
    tree = ast.parse(root.read_text(encoding="utf-8"))
    shared = {node.targets[0].id: ast.unparse(node.value) for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    shared.update({node.name: ast.unparse(node) for node in tree.body if isinstance(node, ast.FunctionDef)})
    specs = [ast.unparse(node) for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "GeneratorSpec"]
    for generator_type, options in generation_handler._GENERATOR_OPTIONS.items():
        (spec,) = [s for s in specs if f"(id='{generator_type}'" in s]
        declared = spec + "".join(text for name, text in shared.items() if re.search(rf"\b{name}\b", spec))
        for name in {name for config in options.values() for name in config}:
            assert f"name='{name}'" in declared, (generator_type, name)


def test_a_verdict_without_options_changes_nothing():
    assert with_asked_options("web_app", {"a": 1}, None) == {"a": 1}
