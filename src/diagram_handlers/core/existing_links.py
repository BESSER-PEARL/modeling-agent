"""Which link between two elements a modification means.

Two elements may be joined by several links (transitions, relationships, flows,
dependencies), so their names alone do not tell which one to change.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

# Words that name no link: "the yes branch" is "yes", "on intent: Buy" is "Buy".
_FILLER = frozenset("a an the on from to between and intent branch path link connection".split())
_LINK_NOUN = r"(?:transition|relationship|association|connection|link|flow|dependenc|arrow)\w*"
_ALL_LINKS = re.compile(rf"\b(?:all|both|every|each)\b(?:\W+\w+){{0,3}}?\W+{_LINK_NOUN}", re.IGNORECASE)
_NOT_ALL = re.compile(r"\b(?:not|except|but|only)\b|n't\b", re.IGNORECASE)


@dataclass
class LinkRequest:
    """One modification request, as far as existing links are concerned."""

    model: Optional[Dict[str, Any]]
    #: The user's own words.
    text: str
    #: Questions for the user about the changes that were left out.
    notes: List[str] = field(default_factory=list)

    def names(self, wanted: List[str]) -> bool:
        """Whether the user wrote *wanted*, or a word of it, also as the start of one ("cancel" in "cancellation")."""
        if not wanted:
            return False
        text = f" {' '.join(_core(self.text))}"
        return any(f" {part}" in text for part in [" ".join(wanted), *(w for w in wanted if len(w) > 3)])

    def means_all(self) -> bool:
        """Whether the user asks for all the links, e.g. "delete both transitions"."""
        return bool(_ALL_LINKS.search(self.text)) and not _NOT_ALL.search(self.text)


@dataclass(frozen=True)
class ExistingLinks:
    """The links a modification may mean."""

    what: str  # "transition", "relationship", ...
    where: str  # "from **Review** to **Done**"
    #: Link id -> the names it goes by; the first one is shown to the user.
    names: Dict[str, List[str]]
    #: The name the modification gives the link, if any.
    wanted: Optional[str] = None
    #: What the modification turns it into. The LLM may repeat that in ``wanted``.
    new_names: List[str] = field(default_factory=list)

    def matches(self) -> List[str]:
        """Ids of the links ``wanted`` names, the closest spelling only; all of them when it names none in particular."""
        wanted = " ".join(str(self.wanted or "").split())
        key, core = link_key(wanted), self.wanted_words()
        if key:
            for fits in (
                lambda names: " ".join(names[0].split()) == wanted,
                lambda names: link_key(names[0]) == key,
                lambda names: key in map(link_key, names[1:]),
                lambda names: core and core in map(_core, names),
            ):
                found = [i for i, names in self.names.items() if fits(names)]
                if found:
                    return found
            if key not in map(link_key, self.new_names) and core:
                return []
        return list(self.names)

    def wanted_words(self) -> List[str]:
        """The words of ``wanted`` that tell links apart: not "transition", nor the elements it joins."""
        ends = set(_words(self.where))
        return [w for w in _core(self.wanted) if not w.startswith(self.what) and w not in ends]

    def foreign_words(self) -> List[str]:
        """The words of ``wanted`` that none of the links goes by: "event" of "submit event" for "submit"."""
        own = {word for names in self.names.values() for name in names for word in _words(name)}
        return [word for word in self.wanted_words() if word not in own]

    def look_alike(self, ids: List[str]) -> bool:
        return len({self.names[i][0] for i in ids}) == 1

    def question(self, matches: List[str]) -> str:
        """The note for the user when *matches* does not settle which link is meant."""
        shown = [self.names[i][0] for i in matches or self.names]
        listed = ", ".join(f"**{name}**" for name in shown[:10])
        if len(shown) > 10:
            listed += f" (+{len(shown) - 10} more)"
        if not matches:
            return (
                f"I couldn't find a **{str(self.wanted).strip()}** {self.what} {self.where}, "
                f"so I left it as it is. What is there: {listed}."
            )
        if self.look_alike(matches):
            return (
                f"There are {len(shown)} links of the same name {self.where} (**{shown[0]}**). I left them as they "
                f"are, so please change the {self.what} you mean on the canvas."
            )
        return (
            f"There is more than one {self.what} {self.where}: {listed}. I left them as they are. "
            "Which one do you mean?"
        )


def _words(text: Any) -> List[str]:
    """Lowercased words, numbers and comparison signs of *text*; ``paymentReceived`` is two words."""
    spaced = re.sub(r"(?<=[^\W\d_A-Z])(?=[A-Z])", " ", re.sub(r"->|→", " ", str(text or "")))
    return re.findall(r"\d+(?:\.\d+)+|[^\W_]+|[<>=!&|]+", spaced.casefold())


def _core(text: Any) -> List[str]:
    return [word for word in _words(text) if word not in _FILLER]


def link_key(text: Any) -> str:
    """*text* without case, brackets and separators, to compare link names."""
    return "".join(_words(text))


_END_KEYS = (
    ("sourceState", "targetState"), ("sourceStateName", "targetStateName"),
    ("sourceClass", "targetClass"), ("source", "target"),
)
_NAME_KEYS = ("name", "trigger", "label", "intentName", "condition")


def adds_link(added: Dict[str, Any], mod: Dict[str, Any], wanted: Optional[str]) -> bool:
    """Whether the modification *added* creates the link that *mod* calls *wanted*."""
    def ends(entry: Dict[str, Any]) -> set:
        fields = {**(entry.get("changes") or {}), **(entry.get("target") or {})}
        return {frozenset(link_key(fields.get(k)) for k in keys) for keys in _END_KEYS if fields.get(keys[0])}

    names = [(added.get("changes") or {}).get(k) for k in _NAME_KEYS]
    return bool(ends(added) & ends(mod)) and link_key(wanted) in [link_key(n) for n in names if n]


_ELEMENT_KEYS = ("className", "stateName", "nodeId", "nodeName", "elementId", "elementName")


def removed_element_ids(mods: List[Dict[str, Any]], elements: Dict[str, Any]) -> set:
    """Ids of the elements that *mods* remove; their links go with them."""
    removed: set = set()
    for mod in mods:
        given = {k: v for k, v in (mod.get("target") or {}).items() if v}
        if mod.get("action") == "remove_element" and given and set(given) <= set(_ELEMENT_KEYS):
            removed.update(i for ref in given.values() for i in element_ids(elements, ref))
    return removed


def element_ids(elements: Dict[str, Any], ref: Any) -> List[str]:
    """Ids of the elements *ref* names: an element id, else a name in any case."""
    def key(name: Any) -> str:
        return " ".join(str(name or "").split()).casefold()

    if not key(ref):
        return []
    if ref in elements:
        return [ref]
    return [i for i, e in elements.items() if isinstance(e, dict) and key(e.get("name")) == key(ref)]


def link_end(link: Dict[str, Any], side: str) -> Any:
    """Id of the element at the ``source`` / ``target`` of *link*."""
    end = link.get(side)
    return end.get("element") if isinstance(end, dict) else end


def links_between(
    model: Dict[str, Any], sources: List[str], targets: List[str], *, either_way: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """The relationships of *model* from one of *sources* to one of *targets*, by id."""
    relationships = model.get("relationships")
    return {
        rid: rel for rid, rel in (relationships.items() if isinstance(relationships, dict) else ())
        if isinstance(rel, dict) and (
            (link_end(rel, "source") in sources and link_end(rel, "target") in targets)
            or (either_way and link_end(rel, "source") in targets and link_end(rel, "target") in sources)
        )
    }
