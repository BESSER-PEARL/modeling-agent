"""Which link between two elements a modification means.

Two elements may be joined by several links (transitions, relationships, flows,
dependencies), so their names alone do not tell which one to change.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ExistingLinks:
    """The links a modification may mean."""

    what: str  # "transition", "relationship", ...
    where: str  # "from **Review** to **Done**"
    #: Link id -> the names it goes by; the first one is shown to the user.
    names: Dict[str, List[str]]
    #: The name the modification gives the link, if any.
    wanted: Optional[str] = None
    #: The name the modification gives it from now on. The LLM may repeat it in ``wanted``.
    new_name: Optional[str] = None

    def choose(self) -> Tuple[Optional[str], str]:
        """``(link id, "")``, or ``(None, note for the user)`` when it is unclear which one is meant."""
        wanted = _key(self.wanted)
        matches = [i for i, names in self.names.items() if wanted in map(_key, names)] if wanted else list(self.names)
        if not matches and wanted == _key(self.new_name):
            wanted, matches = "", list(self.names)
        if len(matches) == 1:
            return matches[0], ""

        shown = [self.names[i][0] for i in matches or self.names]
        listed = ", ".join(f"**{name}**" for name in shown[:10])
        if len(shown) > 10:
            listed += f" (+{len(shown) - 10} more)"
        if not matches:
            return None, (
                f"I couldn't find a **{str(self.wanted).strip()}** {self.what} {self.where}, "
                f"so I left it as it is. What is there: {listed}."
            )
        note = f"There is more than one {self.what} {self.where}: {listed}. I left them as they are. "
        if len({_key(name) for name in shown}) == 1:
            return None, note + "They have the same name, so please change the one you mean on the canvas."
        return None, note + "Which one do you mean?"


def _key(name: Any) -> str:
    return " ".join(str(name or "").split()).casefold()


def element_ids(elements: Dict[str, Any], ref: Any) -> List[str]:
    """Ids of the elements *ref* names: an element id, else a name in any case."""
    if not _key(ref):
        return []
    if ref in elements:
        return [ref]
    return [i for i, e in elements.items() if isinstance(e, dict) and _key(e.get("name")) == _key(ref)]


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
