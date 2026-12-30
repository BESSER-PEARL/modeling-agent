"""The sign-in component of a page: who offers the sign-in, and whether there is a user name and password.

The editor and BESSER know it by its type ``login`` and read ``data-providers`` (a comma list of
:data:`PROVIDERS`), ``data-password`` and an optional ``data-title``. A model never holds a client id or a
secret: those are asked for when the app is generated and run.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

LOGIN_TYPE = "login"
#: The title the component shows when it states none.
SIGN_IN_TITLE = "Sign in"
#: What can be chosen, in the order the editor writes it, and how a reply names it.
PROVIDERS = {"google": "Google", "microsoft": "Microsoft"}
_PASSWORD_WORDS = {"password", "email", "e-mail", "username"}

_LOGIN = (
    r"(?:log[ -]?ins?|sign[ -]?ins?|anmeldung|anmelden|einloggen|umeldung|umellen|connexion|se connecter|identification|"
    r"iniciar sesi[oó]n|inicio de sesi[oó]n|accesso|accedi|inloggen|aanmelden|aanmelding|entrar|logowanie|вход)")
_NAMES_LOGIN = re.compile(rf"\b{_LOGIN}\b", re.IGNORECASE)
_MOVES = re.compile(
    r"\b(?:mov(?:e|es|ed|ing)|put|place|relocate|transfer|shift|own page|separate page|verschieb\w*|verleg\w*|"
    r"eigene[nr]? seite|leg|setz\w*|pack\w*|verréck\w*|eege\w* säit|déplac\w*|mets|mettre|propre page|muev\w*|mover|"
    r"p[oó]n|propia página|spost\w*|metti|verplaats\w*|zet|eigen pagina|mova)\b", re.IGNORECASE)
_REMOVES = re.compile(
    r"\b(?:remov\w*|delet\w*|drop|get rid|entfern\w*|lösch\w*|supprim\w*|enl[eè]v\w*|elimin\w*|quita\w*|verwijder\w*|läsch\w*)\b",
    re.IGNORECASE)
# "put it on Members", "add a Members page for the login"
_IT = re.compile(r"\b(?:it|this|that|es|sie|ihn|diese|le|la|lo|het|deze)\b", re.IGNORECASE)
_FOR_LOGIN = re.compile(rf"\b(?:for|für|fir|pour|para|per|voor)\b.*\b{_LOGIN}\b", re.IGNORECASE)

NO_WAY_LEFT = "People need at least one way to sign in, so the password stays."


def _listed(words: List[str], last: str) -> str:
    return f" {last} ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def _read(names: Optional[Iterable[Any]]) -> Tuple[List[str], List[str]]:
    """``(providers, names that are none)`` of what a request asks for."""
    known, unknown = [], []
    for name in names or []:
        text = str(name or "").strip()
        provider = next((key for key in PROVIDERS if key in text.lower()), None)
        if provider:
            known.append(provider)
        elif text and text.lower() not in _PASSWORD_WORDS:
            unknown.append(text)
    return known, unknown


def _names_password(names: Optional[Iterable[Any]]) -> bool:
    return any(str(name or "").strip().lower() in _PASSWORD_WORDS for name in names or [])


def _not_offered(names: List[str]) -> List[str]:
    if not names:
        return []
    asked = _listed([f"**{n}**" for n in dict.fromkeys(names)], "and")
    return [f"Signing in with {asked} is not offered: you can choose {_listed(list(PROVIDERS.values()), 'and')}, "
            "and a user name with a password."]


def _attributes(providers: Iterable[str], password: bool) -> Dict[str, str]:
    chosen = set(providers)
    return {"data-providers": ",".join(p for p in PROVIDERS if p in chosen),
            "data-password": "true" if password or not chosen else "false"}


def ways_of(node: Dict[str, Any]) -> Tuple[List[str], bool]:
    """``(providers, whether there is a user name and password)`` of the component *node*."""
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    written = [name.strip() for name in str(attrs.get("data-providers") or "").lower().split(",")]
    providers = [p for p in PROVIDERS if p in written]
    return providers, str(attrs.get("data-password", "true")).lower() != "false" or not providers


def ways_in_words(node: Dict[str, Any]) -> str:
    """``Google, Microsoft or a password``: how people sign in on the component *node*."""
    providers, password = ways_of(node)
    return _listed([PROVIDERS[p] for p in providers] + (["a password"] if password else []), "or")


def login_component(providers: Optional[Iterable[Any]], password: Optional[bool], title: Optional[str]) -> Dict[str, Any]:
    """The component; without a *title* the app shows its own, with an empty one none."""
    attrs = _attributes(_read(providers)[0], password is not False)
    if title is not None:
        attrs["data-title"] = title
    return {"tagName": "div", "type": LOGIN_TYPE, "attributes": attrs}


def login_problems(providers: Optional[Iterable[Any]], password: Optional[bool]) -> List[str]:
    """What a new component was asked for and does not offer, for the reply."""
    known, unknown = _read(providers)
    return _not_offered(unknown) + ([NO_WAY_LEFT] if password is False and not known else [])


def change_login(
    node: Dict[str, Any], add: Optional[Iterable[Any]] = None, remove: Optional[Iterable[Any]] = None,
    password: Optional[bool] = None,
) -> Tuple[List[str], List[str]]:
    """Change how people sign in on *node*, in place: ``(what changed, what could not)``."""
    now, has_password = ways_of(node)
    known, unknown = _read(add)
    problems = _not_offered(unknown)
    gone = set(_read(remove)[0])
    providers = [p for p in PROVIDERS if (p in now and p not in gone) or p in known]
    if password is None and (_names_password(add) or _names_password(remove)):
        password = _names_password(add)
    wanted = has_password if password is None else password
    if not providers and not wanted:
        wanted = True
        problems.append(NO_WAY_LEFT)
    if (providers, wanted) == (now, has_password):
        return [], problems or [f"People already sign in there with {ways_in_words(node)}."]
    attrs = node.setdefault("attributes", {})
    for name, value in _attributes(providers, wanted).items():
        attrs[name] = value
        if name in node:  # the editor can save a setting as a property of the component too
            node[name] = value
    return [f"people sign in with {ways_in_words(node)}"], problems


def restate_login(node: Dict[str, Any], providers: Optional[Iterable[Any]], password: Optional[bool]) -> List[str]:
    """Give *node* the ways to sign in an edit states, in place; what it leaves out stays. What could not be done."""
    known, unknown = _read(providers)
    # A list of names that are all not offered says nothing about the ones that are there
    keep_all = providers is None or (unknown and not known)
    gone = [] if keep_all else [p for p in PROVIDERS if p not in known]
    return [p for p in change_login(node, providers, gone, password)[1] if "already" not in p]


def names_login(page: str) -> bool:
    """Whether a page is called like the place to sign in ("Staff login", "Anmeldung")."""
    return bool(_NAMES_LOGIN.search(page))


def moves_login(request: str, page: str) -> bool:
    """Whether *request* moves the login, to the new *page*: a part of it speaks of moving and of one of the two.
    A login that is only taken away leaves a page that is added beside it empty."""
    parts = re.split(r"[.,;:\n]|\b(?:and|und|an|et|y|e|en|then)\b", request, flags=re.IGNORECASE)
    return any(
        _MOVES.search(part) and (names_login(part) or named and _IT.search(part)) or named and _FOR_LOGIN.search(part)
        for part in parts if not _REMOVES.search(part) for named in [page.casefold() in part.casefold()])
