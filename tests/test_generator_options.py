"""Sign-in, Docker files, a read-only API, API tests, extra routes and list search are options of the free generators.

"The web app with a login page" went to the Spec-Driven Agent, which spends the
user's key, and "the backend with Docker" too, though both come free.
"""

import importlib.util
import os
import sys
from pathlib import Path
from typing import get_args

import pytest

from app import confirmation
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


def _screens(*components):
    return {"pages": [{"name": "Home", "frames": [{"component": {"type": "wrapper", "components": [
        {"tagName": "section", "components": list(components)}]}}]}]}


def _generate(generator_type, options, message="generate it", screens=SCREENS, kept=None, session=None):
    diagrams = {"ClassDiagram": [{"model": MINIMAL_CLASS_MODEL}]}
    if screens:
        diagrams["GUINoCodeDiagram"] = [{"model": screens}]
    session = session or FakeSession()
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
    ("rest_api", ["read_only"], {"http_methods": ["GET"]}),
    ("rest_api", ["no_read_only"], {"http_methods": ["GET", "POST", "PUT", "PATCH", "DELETE"]}),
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


TABLE = {"type": "table", "attributes": {"data-source": "Book", "action-buttons": "false"}}


@pytest.mark.parametrize("component", [
    {"type": "gui-form"}, {"tagName": "form"}, {"type": "table", "attributes": {"action-buttons": "true"}},
    {"type": "table", "attributes": {"action-buttons": True}},
    {"type": "action-button", "attributes": {"data-action-type": "delete"}},
    {"type": "button", "action-type": "run-method", "attributes": {"action-type": "navigate"}},
])
def test_a_web_app_whose_pages_change_records_is_not_made_read_only(component):
    """BESSER refuses to generate it: such a page needs more than GET."""
    reply = _generate("web_app", ["read_only", "no_docker"], screens=_screens(TABLE, component),
                      kept={"web_app": {"http_methods": ["GET"]}})
    assert reply["config"] == {"http_methods": ["GET", "POST", "PUT", "DELETE"], "docker": False}
    assert "It is not read-only, because its pages add, change or delete records" in reply["message"]


@pytest.mark.parametrize("component", [
    TABLE, {"type": "action-button", "attributes": {"data-action-type": "navigate"}}, {"type": "table"},
    {"attributes": None, "components": "text"}, None])
def test_a_web_app_whose_pages_only_show_records_is_made_read_only(component):
    reply = _generate("web_app", ["read_only"], screens=_screens(TABLE, component))
    assert reply["config"] == {"http_methods": ["GET"]}
    assert "read-only" not in reply["message"]


def test_a_backend_does_not_depend_on_the_pages():
    assert _generate("backend", ["read_only"], screens=_screens({"type": "form"}))["config"] == {"http_methods": ["GET"]}


@pytest.mark.parametrize("generator_type, options, left_out", [
    ("django", ["read_only", "docker"], "a read-only API"), ("rest_api", ["read_only", "docker"], "Docker files"),
    ("java", ["sign_in", "tests", "tests"], "sign-in or API tests"),
])
def test_the_reply_names_what_the_generator_has_no_setting_for(generator_type, options, left_out):
    reply = _generate(generator_type, options)
    assert reply["message"].endswith(f"This generator has no setting for {left_out}, so I left that out.")
    assert not [name for name in reply["config"] if name.startswith("_")]


@pytest.mark.parametrize("generator_type", ["java", "backend"])
def test_nothing_is_said_when_nothing_is_left_out(generator_type):
    assert _generate(generator_type, ["no_docker"])["message"] == _generate(generator_type, [])["message"]


def test_a_setting_left_out_is_still_named_after_a_question_and_used_by_another_generator():
    session = FakeSession()
    assert "SQL dialect" in _generate("sql", ["read_only"], session=session)["message"]
    assert "no setting for a read-only API" in _generate("sql", [], "sqlite", session=session)["message"]
    _generate("sql", ["read_only"], session=session)
    assert _generate("rest_api", [], "the rest api instead", session=session)["config"] == {"http_methods": ["GET"]}


FIRST_ACCOUNT = " People sign in to use it: make the first account, the administrator, yourself. "
WEB_APP_CODE = "`start.py` fills in the setup code it needs; otherwise it is in the backend's log."
LOGIN = {"type": "login", "attributes": {"data-providers": "", "data-password": "true"}}


@pytest.mark.parametrize("generator_type, code", [
    ("web_app", WEB_APP_CODE), ("backend", "It needs the setup code in the backend's log.")])
def test_the_user_is_told_how_to_make_the_first_account(generator_type, code):
    assert _generate(generator_type, ["sign_in"])["message"].endswith(FIRST_ACCOUNT + code)
    assert "administrator" not in _generate(generator_type, [])["message"]


def test_a_login_on_a_page_or_sign_in_kept_in_the_project_is_said_too():
    on_a_page = _generate("web_app", [], screens=_screens(TABLE, LOGIN))
    kept = _generate("web_app", [], kept={"web_app": {"accounts": True}})
    for reply in (on_a_page, kept):
        assert reply["config"] == {} and reply["message"].endswith(FIRST_ACCOUNT + WEB_APP_CODE)
    # The backend is generated from the classes alone: a page asks nothing of it.
    assert "administrator" not in _generate("backend", [], screens=_screens(LOGIN))["message"]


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
    assert "with a sign-in page" in _generate("web_app", ["sign_in"], screens=None)["message"]
    assert "sign-in" not in _generate("web_app", [], screens=None)["message"]


def test_a_plan_that_waits_for_the_go_ahead_keeps_them(monkeypatch):
    monkeypatch.setattr(FakeSession, "get", lambda self, key, default=None, _get=FakeSession.get: (
        _verdict(None, ["sign_in"], intent="create_complete_system_intent", then_generate="backend")
        if key == UNIFIED_CLASSIFICATION else _get(self, key, default)))
    _prompt, session = _run_plan([
        {"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system", "request": "design a store"},
        {"type": "generation", "generatorType": "backend", "config": {}},
    ])
    assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)["accounts"] is True


_CLASSES = {"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system", "request": "design a shop"}
_PAGES = {**_CLASSES, "diagramType": "GUINoCodeDiagram"}
_WEB_APP = {"type": "generation", "generatorType": "web_app", "config": {}}


def _run_web_app_plan(monkeypatch, options):
    plan_verdict = _verdict(None, options, intent="create_complete_system_intent", then_generate="web_app")
    with monkeypatch.context() as patched:
        patched.setattr(FakeSession, "get", lambda self, key, default=None, _get=FakeSession.get: (
            plan_verdict if key == UNIFIED_CLASSIFICATION else _get(self, key, default)))
        return _run_plan([dict(_CLASSES), dict(_PAGES), dict(_WEB_APP)])


@pytest.mark.parametrize("message", ["generate web app", "yes"])
def test_a_web_app_plan_keeps_the_settings_for_the_generate_click(monkeypatch, message):
    prompt, session = _run_web_app_plan(monkeypatch, ["no_docker", "read_only"])
    assert prompt.called
    reply = _generate("web_app", [], message, session=session)
    assert reply["config"] == {"docker": False, "http_methods": ["GET"]}
    # They belong to that plan: a later request does not get them.
    assert _generate("web_app", [], session=session)["config"] == {}


@pytest.mark.parametrize("generator_type, config", [
    ("backend", {"docker": False, "http_methods": ["GET"]}), ("rest_api", {"http_methods": ["GET"]}), ("java", {}),
    ("django", {"project_name": "shop", "app_name": "core_app", "containerization": True})])
def test_another_generator_gets_only_the_settings_it_has(monkeypatch, generator_type, config):
    _prompt, session = _run_web_app_plan(monkeypatch, ["no_docker", "read_only"])
    assert _generate(generator_type, [], f"generate {generator_type} instead", session=session)["config"] == config


def test_a_web_app_plan_without_settings_opens_no_question(monkeypatch):
    prompt, session = _run_web_app_plan(monkeypatch, [])
    assert prompt.called and pending_dialogs.current(session) is None


@pytest.mark.parametrize("answer, kept", [("auto", True), ("llm", True), ("cancel", False)])
def test_the_settings_of_a_web_app_plan_outlast_the_screen_question(monkeypatch, answer, kept):
    session = FakeSession()
    pending_dialogs.put(session, pending_dialogs.PENDING_WEBAPP_GENERATE, {"docker": False})
    pending_dialogs.put(session, pending_dialogs.PENDING_GUI_CHOICE, {"operation": _PAGES})
    for name, value in {
        "parse_assistant_request": AssistantRequest(message=answer), "reply_payload": None, "reply_message": None,
        "execute_model_operation": "GUINoCodeDiagram", "emit_webapp_generate_prompt": None,
    }.items():
        monkeypatch.setattr(confirmation, name, lambda *_args, _value=value, **_kwargs: _value)
    assert confirmation.handle_pending_gui_choice(session, answer)
    assert _generate("web_app", [], "generate web app", session=session)["config"] == ({"docker": False} if kept else {})


@pytest.mark.parametrize("sent, read", [(None, []), (["sign_in", "sso"], ["sign_in"]), ("docker", ["docker"]),
                                        (["no_docker", "graphql", None], ["no_docker"]), ({"docker": "maybe"}, [])])
def test_an_unknown_option_does_not_lose_the_verdict(sent, read):
    verdict = _verdict("backend", sent)
    assert (verdict.generator_options, verdict.generator_type) == (read, "backend")


def test_every_option_of_the_verdict_sets_something():
    options = set(get_args(unified_classifier._GENERATOR_OPTIONS))
    for generator_type in ("backend", "web_app"):
        assert set(generation_handler._GENERATOR_OPTIONS[generator_type]) == options
    assert set(generation_handler._OPTION_LABELS) == {option for option in options if not option.startswith("no_")}
    assert not [option for option in options if option.removeprefix("no_") not in SYSTEM_PROMPT]


def test_every_option_and_value_exists_in_the_generator(monkeypatch):
    path = Path(os.environ.get("BESSER_CHECKOUT") or "") / "besser" / "generators" / "registry.py"
    if not os.environ.get("BESSER_CHECKOUT") or not path.is_file():
        pytest.skip("no BESSER checkout (set BESSER_CHECKOUT)")
    # The file needs nothing but the standard library, so BESSER does not have to be installed.
    spec = importlib.util.spec_from_file_location("besser_registry", path)
    registry = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, registry)
    spec.loader.exec_module(registry)
    for generator_type, options in generation_handler._GENERATOR_OPTIONS.items():
        declared = {option.name: option for option in registry.get_generator(generator_type).declared}
        for name, value in ((name, value) for config in options.values() for name, value in config.items()):
            assert name in declared, (generator_type, name)
            if declared[name].type == "boolean":
                assert isinstance(value, bool), (generator_type, name, value)
            else:
                assert declared[name].type == "array" and set(value) <= set(declared[name].choices), (
                    generator_type, name, value)


def test_a_verdict_without_options_changes_nothing():
    assert with_asked_options("web_app", {"a": 1}, None) == {"a": 1}
