"""Sign-in and Docker files are options of the free generators.

"The web app with a login page" went to the Spec-Driven Agent, which spends the
user's key, and "the backend with Docker" too, though both come free.
"""

import os
from pathlib import Path

import pytest

from codegen import generation_handler
from codegen.generation_handler import handle_generation_request, with_asked_options
from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG
from common.session_keys import UNIFIED_CLASSIFICATION
from protocol.types import AssistantRequest, WorkspaceContext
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
    ("web_app", ["docker"], {}),  # it always has its Docker files
    ("web_app", [], {}),
    ("backend", ["sign_in", "docker"], {"accounts": True, "docker_image": True}),
    ("java", ["sign_in"], {}),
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


@pytest.mark.parametrize("sent, read", [(None, []), (["sign_in", "sso"], ["sign_in"]), ("docker", ["docker"])])
def test_an_unknown_option_does_not_lose_the_verdict(sent, read):
    assert _verdict("backend", sent).generator_options == read


def test_every_option_exists_in_the_generator():
    root = Path(os.environ.get("BESSER_CHECKOUT") or "") / "besser" / "generators" / "registry.py"
    if not os.environ.get("BESSER_CHECKOUT") or not root.is_file():
        pytest.skip("no BESSER checkout (set BESSER_CHECKOUT)")
    specs = root.read_text(encoding="utf-8").split("    GeneratorSpec(\n")
    for (generator_type, _option), name in generation_handler._GENERATOR_OPTIONS.items():
        (spec,) = [s for s in specs if s.lstrip().startswith(f'id="{generator_type}"')]
        assert f'name="{name}"' in spec or (name == "accounts" and "_ACCOUNTS" in spec), (generator_type, name)


def test_a_verdict_without_options_changes_nothing():
    assert with_asked_options("web_app", {"a": 1}, None) == {"a": 1}
