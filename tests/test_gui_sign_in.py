"""The sign-in component on a page: a new login page, and changes to the one that is there.

The editor and BESSER read ``{"type": "login"}`` with ``data-providers`` (google, microsoft),
``data-password`` and an optional ``data-title``.
"""

import copy

import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler, _walk_nodes
from schemas import AuthoredSystemGUISpec
from schemas.gui_diagram import GUIModificationBatchSpec

from tests.test_gui_actions import PAGES, TASK_METADATA
from tests.test_gui_modify_actions import _generate, _nav_routes, _page


def _edit(model, *operations, metadata=TASK_METADATA, request="add a login page with Google"):
    handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=list(operations))
    return handler.generate_modification(request, copy.deepcopy(model), raw_request=request, class_metadata=metadata)


def _add_page(name="Login", html=None, **bind):
    return {"operation": "add_page", "newPageName": name, "section": {"bind": {"kind": "login", **bind}, "html": html}}


def _update(section="Login", page=None, **widget):
    return {"operation": "update_widget", "pageName": page, "sectionTitle": section, "widget": widget}


def _logins(model):
    return [n for page in model["pages"] for n in _walk_nodes(page["frames"][0]["component"]) if n.get("type") == "login"]


def _ways(model):
    [login] = _logins(model)
    return login["attributes"]["data-providers"], login["attributes"]["data-password"]


@pytest.fixture
def with_login():
    return _edit(_generate(), _add_page(providers=["google"]))["model"]


class TestANewLoginPage:
    def test_the_page_has_the_component_and_every_menu_leads_to_it(self):
        reply = _edit(_generate(), _add_page(providers=["google"]))
        model = reply["model"]
        [login] = _logins(model)
        assert login == {"tagName": "div", "type": "login",
                         "attributes": {"data-providers": "google", "data-password": "true"}}
        page = _page(model, "Login")
        assert page["id"] and any(n is login for n in _walk_nodes(page["frames"][0]["component"]))
        for other in model["pages"]:
            assert "/login" in _nav_routes(model, other["name"])
        assert "**Login**: people sign in there with Google or a password." in reply["message"]

    def test_no_heading_is_written_beside_the_title_of_the_component(self, with_login):
        nodes = list(_walk_nodes(_page(with_login, "Login")["frames"][0]["component"]))
        assert not [n for n in nodes if n.get("tagName") in ("h1", "h2", "h3")]

    def test_a_heading_around_it_is_the_only_title(self):
        html = "<section class='ds-section'><h2>Welcome back</h2><!--WIDGET:login--></section>"
        [login] = _logins(_edit(_generate(), _add_page(html=html))["model"])
        assert login["attributes"]["data-title"] == ""
        [login] = _logins(_edit(_generate(), _add_page(title="Staff only"))["model"])
        assert login["attributes"]["data-title"] == "Staff only"

    @pytest.mark.parametrize("bind, ways", [
        ({}, ("", "true")),
        ({"providers": ["Microsoft", "Google"]}, ("google,microsoft", "true")),
        ({"providers": ["google"], "password": False}, ("google", "false")),
    ])
    def test_the_ways_to_sign_in(self, bind, ways):
        assert _ways(_edit(_generate(), _add_page(**bind))["model"]) == ways

    def test_a_provider_that_is_not_offered(self):
        reply = _edit(_generate(), _add_page(providers=["GitHub", "google"]))
        assert _ways(reply["model"]) == ("google", "true")
        assert "**GitHub** is not offered: you can choose Google and Microsoft, and a user name with a password." in reply["message"]

    def test_there_is_always_a_way_in(self):
        reply = _edit(_generate(), _add_page(providers=["facebook"], password=False))
        assert _ways(reply["model"]) == ("", "true")
        assert "at least one way to sign in" in reply["message"]

    def test_it_needs_no_class_diagram(self):
        reply = _edit(_generate(), _add_page(providers=["google"]), metadata=None)
        assert _ways(reply["model"]) == ("google", "true")

    def test_in_a_new_design(self):
        handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
        pages = PAGES + [{"name": "Sign in", "sections": [{"bind": {"kind": "login", "providers": ["microsoft"]}}]}]
        handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(projectName="Tracker", pages=pages)
        assert _ways(handler.generate_complete_system("tracker", class_metadata=TASK_METADATA)["model"]) == ("microsoft", "true")


class TestTheLoginThatIsThere:
    def test_also_microsoft(self, with_login):
        reply = _edit(with_login, _update(addProviders=["microsoft"]))
        assert _ways(reply["model"]) == ("google,microsoft", "true")
        assert reply["message"] == "Changed **Login**: people sign in with Google, Microsoft or a password."

    def test_without_password_and_back(self, with_login):
        without = _edit(with_login, _update(password=False))["model"]
        assert _ways(without) == ("google", "false")
        assert _ways(_edit(without, _update(password=True))["model"]) == ("google", "true")

    def test_without_google(self, with_login):
        assert _ways(_edit(with_login, _update(removeProviders=["Google"]))["model"]) == ("", "true")

    @pytest.mark.parametrize("section, page", [("Sign in", None), ("the box", "Overview"), (None, None)])
    def test_it_is_found_whatever_it_is_called(self, with_login, section, page):
        assert _ways(_edit(with_login, _update(section, page, addProviders=["microsoft"]))["model"]) == ("google,microsoft", "true")

    @pytest.mark.parametrize("operation", [
        _add_page("Sign in", providers=["microsoft"], password=False),
        _add_page("Login", providers=["microsoft"], password=False),
        {"operation": "append_section", "pageName": "Overview",
         "section": {"bind": {"kind": "login", "providers": ["microsoft"], "password": False}}},
    ])
    def test_a_second_one_is_not_added(self, with_login, operation):
        reply = _edit(with_login, operation)
        assert _ways(reply["model"]) == ("google,microsoft", "false")
        assert len(reply["model"]["pages"]) == len(with_login["pages"])
        assert "already sign in on **Login**" in reply["message"]

    def test_its_look_and_title_stay(self, with_login):
        [login] = _logins(with_login)
        login["style"] = {"max-width": "600px"}
        login["attributes"].update({"id": "i5", "data-title": "Staff"})
        for operation in (_update("Staff", addProviders=["microsoft"]), {
            "operation": "edit_section", "pageName": "Login", "sectionTitle": "Staff",
            "section": {"bind": {"kind": "login", "providers": ["google", "microsoft"]}},
        }):
            [changed] = _logins(_edit(with_login, operation)["model"])
            assert changed["style"] == {"max-width": "600px"}
            assert changed["attributes"] == {"id": "i5", "data-title": "Staff",
                                             "data-providers": "google,microsoft", "data-password": "true"}

    def test_another_edit_keeps_it(self, with_login):
        reply = _edit(with_login, {"operation": "rename_page", "pageName": "Login", "newPageName": "Entrance"})
        assert _logins(reply["model"]) == _logins(with_login)

    @pytest.mark.parametrize("widget, told", [
        ({"addProviders": ["GitHub"]}, "you can choose Google and Microsoft"),
        ({"removeProviders": ["google"], "password": False}, "at least one way to sign in"),
        ({"addProviders": ["google"]}, "already sign in there with Google or a password"),
        ({"rowsPerPage": 20}, "A login has no rows per page to change."),
    ])
    def test_what_cannot_be_done_is_said(self, with_login, widget, told):
        reply = _edit(with_login, _update(**widget))
        assert told in reply["message"]

    def test_no_login_to_change(self):
        reply = _edit(_generate(), _update(addProviders=["microsoft"]))
        assert "No page has a login yet" in reply["message"] and reply["action"] == "assistant_message"

    def test_the_edit_prompt_shows_how_people_sign_in(self, with_login):
        handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
        outline = handler._page_outline(with_login).splitlines()
        assert [line.endswith("| Login") for line in outline if line.startswith("- Login: ")] == [True]
        assert "login (sign in with Google or a password)-->" in handler._section_sources(with_login, TASK_METADATA)
