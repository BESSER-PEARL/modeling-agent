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

    @pytest.mark.parametrize("heading, title", [("Sign in", ""), ("LOGIN", ""), ("Welcome to Tracker", None)])
    def test_a_new_design_shows_the_title_once(self, heading, title):
        """A band above the login said "Sign in", and the login said it again."""
        handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
        pages = PAGES + [{"name": "Login", "sections": [
            {"html": f"<section class='ds-section'><h1>{heading}</h1><p>Hello</p></section>"}, {"bind": {"kind": "login"}}]}]
        handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(projectName="Tracker", pages=pages)
        [login] = _logins(handler.generate_complete_system("tracker", class_metadata=TASK_METADATA)["model"])
        assert login["attributes"].get("data-title") == title


def _app(*pages):
    return {"pages": [{"id": f"p-{name.lower()}", "name": name, "frames": [{"component": {
        "type": "wrapper", "components": copy.deepcopy(parts)}}]} for name, parts in pages]}


OWN = [{"tagName": "section", "components": [
    {"tagName": "h2", "components": [{"type": "textnode", "content": "Hello"}]}]}]
BUTTON = {"operation": "append_section", "pageName": "Home", "section": {
    "html": "<section class='ds-section'><h2>Hi</h2><button data-page='Login'>Sign in</button></section>"}}


class TestAnAppWithoutAMenu:
    @pytest.mark.parametrize("app", [{}, _app(("Home", [])), _app(("Home", OWN)), _app(("Home", OWN), ("About", OWN))])
    def test_the_reply_says_that_nothing_links_to_the_page_and_how_to_get_a_link(self, app):
        reply = _edit(app, _add_page(providers=["google"]))
        assert _ways(reply["model"]) == ("google", "true")
        assert ('No page links to **Login** yet: ask me to "add a button on the Home page that opens the Login page".'
                in reply["message"])
        assert reply["suggestedActions"][0]["prompt"] == "Add a button on the Home page that opens the Login page"
        linked = _edit(reply["model"], BUTTON)
        assert any(n.get("target-screen") == f"page:{_page(linked['model'], 'Login')['id']}"
                   for n in _walk_nodes(_page(linked["model"], "Home")["frames"][0]["component"]))
        assert "No page links" not in linked["message"]

    @pytest.mark.parametrize("app, operations", [
        (_generate(), [_add_page(providers=["google"])]),
        (_app(("Home", [])), [_add_page(providers=["google"]), BUTTON]),
        (_app(("Home", [])), [{"operation": "append_section", "pageName": "Home", "section": {"bind": {"kind": "login"}}}]),
    ])
    def test_nothing_is_said_when_the_page_can_be_reached(self, app, operations):
        assert "No page links" not in _edit(app, *operations)["message"]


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

    @pytest.mark.parametrize("stated, ways", [
        ({"title": "Welcome"}, ("google,microsoft", "false")),
        ({"providers": ["google"]}, ("google", "false")),
        ({"password": True}, ("google,microsoft", "true")),
        ({"providers": []}, ("", "true")),
        ({"providers": ["microsoft"], "password": True}, ("microsoft", "true")),
    ])
    def test_a_section_written_again_changes_only_what_it_states(self, with_login, stated, ways):
        both = _edit(with_login, _update(addProviders=["microsoft"], password=False))["model"]
        reply = _edit(both, {"operation": "edit_section", "pageName": "Login", "sectionTitle": "Login",
                             "section": {"bind": {"kind": "login", **stated}}})
        assert _ways(reply["model"]) == ways
        assert _logins(reply["model"])[0]["attributes"].get("data-title") == stated.get("title")

    def test_a_heading_written_around_it_is_the_only_title(self, with_login):
        def write(model, name, html):
            return _edit(model, {"operation": "edit_section", "pageName": "Login", "sectionTitle": name,
                                 "section": {"bind": {"kind": "login"}, "html": html}})["model"]
        around = write(with_login, "Login", "<section class='ds-section'><h2>Welcome back</h2><!--WIDGET:login--></section>")
        assert _logins(around)[0]["attributes"]["data-title"] == ""
        again = write(around, "Welcome back", "<section class='ds-section'><p>Hello</p><!--WIDGET:login--></section>")
        assert "data-title" not in _logins(again)[0]["attributes"]

    def test_a_section_written_again_for_a_provider_that_is_not_offered(self, with_login):
        reply = _edit(with_login, {"operation": "edit_section", "pageName": "Login", "sectionTitle": "Login",
                                   "section": {"bind": {"kind": "login", "providers": ["GitHub"]}}})
        assert "**GitHub** is not offered" in reply["message"] and reply["action"] == "assistant_message"

    def test_without_password_keeps_the_provider_and_says_nothing_else(self, with_login):
        reply = _edit(with_login, {"operation": "edit_section", "pageName": "Login", "sectionTitle": "Login",
                                   "section": {"bind": {"kind": "login", "password": False}}})
        assert _ways(reply["model"]) == ("google", "false")
        assert reply["message"] == "Updated the **Login** section."

    def test_the_open_page_is_not_the_one_with_the_login(self, with_login):
        for page in ("Tasks", "Projects"):
            assert _ways(_edit(with_login, _update(None, page, addProviders=["microsoft"]))["model"]) == ("google,microsoft", "true")

    def test_a_password_named_among_the_providers(self, with_login):
        without = _edit(with_login, _update(removeProviders=["password"]))["model"]
        assert _ways(without) == ("google", "false")
        assert _ways(_edit(without, _update(addProviders=["password"]))["model"]) == ("google", "true")

    def test_a_space_in_the_list_of_providers(self, with_login):
        _logins(with_login)[0]["attributes"]["data-providers"] = "google, microsoft"
        assert _ways(_edit(with_login, _update(password=False))["model"]) == ("google,microsoft", "false")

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


def _rename(section, title, page="Login"):
    return {"operation": "rename_section", "pageName": page, "sectionTitle": section, "newSectionTitle": title}


@pytest.mark.parametrize("bind, called", [({"title": "Staff sign in"}, "Staff sign in"), ({}, "Login")])
def test_renaming_its_section_changes_the_title_people_see(bind, called):
    """The new title went into a setting of charts, which neither the editor nor the app reads here."""
    model = _edit(_generate(), _add_page(**bind))["model"]
    reply = _edit(model, _rename(called, "Welcome back"))
    [login] = _logins(reply["model"])
    assert login["attributes"]["data-title"] == "Welcome back"
    assert "chart-title" not in login["attributes"]
    assert reply["message"] == f"Renamed the **{called}** section to **Welcome back**."


class TestMovingItToAPageOfItsOwn:
    HOME = "Overview"
    REMOVE = {"operation": "remove_section", "pageName": HOME, "sectionTitle": "Staff"}

    @pytest.fixture
    def at_home(self):
        return _edit(_generate(), {"operation": "append_section", "pageName": self.HOME, "section": {
            "bind": {"kind": "login", "title": "Staff", "providers": ["google"]}}})["model"]

    @pytest.mark.parametrize("operations", [
        [_add_page("Sign in"), REMOVE],
        [REMOVE, _add_page("Sign in")],
        [{"operation": "add_page", "newPageName": "Sign in"}, REMOVE],
        [{"operation": "add_page", "newPageName": "Sign in"},
         {"operation": "reorder_section", "pageName": HOME, "sectionTitle": "Staff", "targetPages": ["Sign in"]}],
        [_add_page("Sign in"), {"operation": "set_start_page", "pageName": "Sign in"}, REMOVE],
        [_add_page("Sign in"), {"operation": "remove_page", "pageName": HOME}],
        [_add_page("Sign in"), {"operation": "edit_section", "pageName": HOME, "sectionTitle": "Staff",
                                "section": {"html": "<section class='ds-section'><h2>Hello</h2></section>"}}],
    ])
    def test_the_app_keeps_its_login(self, at_home, operations):
        """The new page was refused because people already sign in elsewhere, and the login there was removed."""
        reply = _edit(at_home, *operations, request="move the sign-in to its own page")
        model = reply["model"]
        [login] = _logins(model)
        assert any(n is login for n in _walk_nodes(_page(model, "Sign in")["frames"][0]["component"]))
        assert login["attributes"] == {"data-providers": "google", "data-password": "true", "data-title": "Staff"}
        assert "already sign in" not in reply["message"]

    def test_a_new_way_to_sign_in_is_added_to_the_ones_it_had(self, at_home):
        model = _edit(at_home, _add_page("Sign in", providers=["microsoft"]), self.REMOVE)["model"]
        assert _ways(model) == ("google,microsoft", "true")

    def test_without_a_removal_the_login_stays_where_it_is(self, at_home):
        reply = _edit(at_home, _add_page("Sign in"))
        assert "model" not in reply and "People already sign in on **Overview**" in reply["message"]

    @pytest.mark.parametrize("operations", [
        [{"operation": "remove_page", "pageName": HOME}],
        [{"operation": "add_page", "newPageName": "Contact", "section": {
            "html": "<section class='ds-section'><h2>Contact</h2></section>"}}, REMOVE],
    ])
    def test_a_login_that_goes_with_something_else_is_said(self, at_home, operations):
        reply = _edit(at_home, *operations)
        assert _logins(reply["model"]) == [] and "no login any more" in reply["message"]

    @pytest.mark.parametrize("first", [True, False])
    @pytest.mark.parametrize("words, page", [
        ("Remove the sign-in from the overview and add an empty Contact page", "Contact"),
        ("Move the table to the top, remove the sign-in and add an empty Contact page", "Contact"),
        ("Remove the sign-in I put on the overview, and put an empty Contact page in the menu", "Contact"),
        ("Entferne die Anmeldung und füge eine leere Seite Kontakt hinzu", "Kontakt"),
        ("Supprime la connexion et ajoute une page vide Horaires", "Horaires"),
        ("remove the login and add a page Portal", "Portal"),
        ("Elimina el inicio de sesión y añade una página Portal", "Portal"),
        ("I don't need the login any more, remove it and add a page Portal", "Portal"),
        ("Remove the Staff section and add a page Portal", "Portal"),
        ("Remove the login and add a page Portal with a map on it", "Portal"),
        ("Remove the login and add a page Viola", "Viola"),
    ])
    def test_a_removed_login_does_not_land_on_another_new_page(self, at_home, words, page, first):
        add = {"operation": "add_page", "newPageName": page}
        reply = _edit(at_home, *([add, self.REMOVE] if first else [self.REMOVE, add]), request=words)
        assert _logins(reply["model"]) == [] and "no login any more" in reply["message"]
        assert _page(reply["model"], page)

    def test_the_page_the_request_names_gets_the_login(self, at_home):
        words = "Add the pages About and Portal, with the login on Portal"
        reply = _edit(at_home, *({"operation": "add_page", "newPageName": n} for n in ("About", "Portal")), self.REMOVE, request=words)
        assert "The login is on **Portal** now" in reply["message"]

    @pytest.mark.parametrize("first", [True, False])
    @pytest.mark.parametrize("words, page", [
        ("move the sign-in to its own page", "Welcome"), ("Take the login off the overview and put it on a Members page", "Members"),
        ("Add a Members page for the login and take it off the overview", "Members"),
        ("Verschiebe die Anmeldung auf eine eigene Seite", "Willkommen"), ("Déplace la connexion sur une page Bienvenue", "Bienvenue"),
        ("I want the sign-in on a separate Portal page instead of Home", "Portal"),
        ("The login should be on a new page, Portal", "Portal"),
        ("Quiero el inicio de sesión en su propia página", "Portal"),
        ("Je veux la connexion sur une page à part", "Portal"),
        ("Remove the login from Home and put it on Portal", "Portal"),
        ("The login should be on a new page, Portal, remove it from Home", "Portal"),
        ("Entferne den Login von der Startseite und bring ihn auf Portal", "Portal"),
        ("Supprime la connexion de l'accueil et mets-la sur Portal", "Portal"),
        ("Remove the login from Home and put it on Food and Drinks", "Food and Drinks"),
        ("Remove the login from Home, add a page Portal for it", "Portal"),
        ("Remove the sign-in from Home and add a Sign in page", "Sign in"),
        ("Don't remove the login, only give it a page Portal", "Portal"),
        ("Remove the table and add a page Portal for the login", "Portal"),
        ("ログインを別のページに", "Portal"), ("no word about it", "Portal"),
        ("no word about it", "Staff login"), ("no word about it", "Anmeldung"), ("no word about it", "Staff"),
    ])
    def test_a_moved_login_is_on_the_new_page_whatever_it_is_called(self, at_home, words, page, first):
        add = {"operation": "add_page", "newPageName": page}
        reply = _edit(at_home, *([add, self.REMOVE] if first else [self.REMOVE, add]), request=words)
        [login] = _logins(reply["model"])
        assert any(n is login for n in _walk_nodes(_page(reply["model"], page)["frames"][0]["component"]))
        assert f"The login is on **{page}** now" in reply["message"]
