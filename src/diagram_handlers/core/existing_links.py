"""Which link between two elements a modification means.

Two elements may be joined by several links (transitions, relationships, flows,
dependencies), so their names alone do not tell which one to change.
"""

from dataclasses import dataclass, field
from itertools import permutations
import re
from typing import Any, Collection, Dict, List, Optional, Sequence


@dataclass
class LinkRequest:
    """One modification request, as far as existing links are concerned."""

    model: Optional[Dict[str, Any]]
    #: What to tell the user about the changes that were left out.
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExistingLinks:
    """The links a modification may mean."""

    what: str  # "transition", "relationship", ...
    where: str  # "from **Review** to **Done**"
    #: Link id -> the names it goes by; the first one is shown to the user.
    names: Dict[str, List[str]]
    #: The name the modification gives the link, if any.
    wanted: Optional[str] = None
    #: The two elements as the modification gives them; empty when it does not give both.
    ends: Sequence[str] = ()
    #: The one element the modification gives, when it means the links of that element.
    of: Optional[str] = None
    #: Whether a link reads from either end.
    either_way: bool = False
    #: Ids of the links that have no name of their own.
    unnamed: Collection[str] = ()

    def matches(self) -> List[str]:
        """Ids of the links ``wanted`` names, the closest spelling only; all of them when it is no name."""
        if not self.wanted or not self.names:
            return list(self.names)
        key = link_key(self.wanted)
        for fits in (
            lambda names: names[0] == self.wanted,
            lambda names: link_key(names[0]) == key,
            lambda names: key in map(link_key, names[1:]),
        ):
            found = [i for i, names in self.names.items() if fits(names)]
            if found:
                return found
        pairs = [mark.join(pair) for pair in permutations(self.ends) for mark in ("", "->")]
        no_name = key in map(link_key, ("none", self.what, *self.ends, *pairs))
        only_unnamed = len(self.names) == 1 and set(self.names) <= set(self.unnamed)
        return list(self.names) if self.ends and (no_name or only_unnamed) else []

    def look_alike(self, ids: List[str]) -> bool:
        return len({self.names[i][0] for i in ids}) == 1

    def question(self, matches: List[str], verb: str) -> str:
        """The note for the user when *matches* does not settle which link to delete or change (*verb*)."""
        shown = [self.names[i][0] for i in matches or self.names]
        listed = ", ".join(f"**{name}**" for name in shown[:10])
        if len(shown) > 10:
            listed += f" (+{len(shown) - 10} more)"
        if len(shown) == 1:
            return (
                f"The only {self.what} {self.where} is {listed}. "
                f'Say "{verb} {shown[0]}" if you mean that one.'
            )
        if not shown and self.of:
            return f"**{self.of}** has no {self.what}s to {verb}."
        if not matches:
            there = f" What is there: {listed}." if shown else ""
            return (
                f"I couldn't find a **{str(self.wanted).strip()}** {self.what} {self.where}, "
                f"so I left it as it is.{there}"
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

    def added_names(self, added: Dict[str, Any], end_keys: Sequence[str]) -> List[str]:
        """The names of the link that the change *added* draws, if it joins the same two elements."""
        changes = added.get("changes") or {}
        fields = {**changes, **(added.get("target") or {})}
        ends, own = [link_key(fields.get(key)) for key in end_keys], [link_key(end) for end in self.ends]
        if ends != own and not (self.either_way and ends[::-1] == own):
            return []
        names = [changes[key] for key in _NAME_KEYS if changes.get(key)] or ["no name"]
        return [f"{names[0]} [{changes['guard']}]", *names] if changes.get("guard") else names


#: The fields of ``changes`` that name a new link; its kind when it gets no name.
_NAME_KEYS = ("name", "roleName", "trigger", "label", "intentName", "condition", "relationshipType")


def link_key(name: Any) -> str:
    """*name* without case, spaces, underscores and "()", to compare link names. Signs and operators count."""
    return re.sub(r"[\s_]|\(\)", "", str(name or "").replace("→", "->")).casefold()


_ELEMENT_KEYS = ("className", "stateName", "nodeId", "nodeName", "elementId", "elementName")


def removed_element_ids(mods: List[Dict[str, Any]], elements: Dict[str, Any]) -> set:
    """Ids of the elements that *mods* remove; their links go with them."""
    removed: set = set()
    for mod in mods:
        given = {k: v for k, v in (mod.get("target") or {}).items() if v and k != "removeAll"}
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
