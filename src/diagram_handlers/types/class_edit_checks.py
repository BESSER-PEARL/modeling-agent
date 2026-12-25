"""Checks on the edits of a class diagram before they are sent to the editor.

A new diagram goes through the repairs of ``ClassDiagramHandler._build_system``;
an edit used to be sent as the model wrote it. The editor then creates an empty
class for a link to a class that does not exist, skips an attribute the class
already has while the reply says "Added", and stores a type or a name the
BUML conversion refuses. :meth:`ClassEditChecks._check_edits` reads the edits
in the order the editor applies them, repairs what has one right reading and
takes out the rest with the reason.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from schemas.class_diagram import numeric_kind
from utilities.model_context import OCL_HEADER_RE, ocl_constraint_blocks, relationship_kind

logger = logging.getLogger(__name__)

_INHERITANCE = "inheritance"


class WrongEdit(NamedTuple):
    """An edit that cannot be applied. *ask*: the model may know a better edit.
    *there*: the diagram already has what it asks for, so nothing is missing."""
    op: Dict[str, Any]
    reason: str
    ask: bool
    there: bool = False


def _is_identifier(name: str) -> bool:
    """A name BESSER's rule reader takes: plain letters, digits and the underscore, as in a new diagram.
    (``str.isidentifier`` also says yes to ``Élève``.)"""
    return re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) is not None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def rename_in_rule(rule: str, renamed: Dict[str, str], rest: Callable[[str], str] = str) -> str:
    """*rule* with the names of *renamed* replaced; its quoted texts are values and stay.
    *rest* is applied to everything outside the quotes afterwards."""
    if renamed:
        names = "|".join(re.escape(old) for old in sorted(renamed, key=len, reverse=True))
        pattern = re.compile(rf"(?<![\w'])(?:{names})(?![\w'])")
    return "".join(
        part if part.startswith("'") else rest(pattern.sub(lambda m: renamed[m.group(0)], part) if renamed else part)
        for part in re.split(r"('[^']*')", rule)
    )


class ClassEditChecks:
    """Mixin of ``ClassDiagramHandler``: uses its type tables and name helpers."""

    def _edit_state(self, model: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """What the checks read of *model*: classes with their members, parents and links."""
        elements = model.get("elements") if isinstance(model, dict) else None
        elements = elements if isinstance(elements, dict) else {}
        by_id = self._existing_classes(model)
        classes = {
            c["name"].lower(): {
                "name": c["name"], "enum": c["type"] == "Enumeration", "abstract": c["type"] == "AbstractClass",
                "members": set(c["members"]), "methods": set(c["methods"]), "types": {},
            }
            for c in by_id.values()
        }
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") == "ClassAttribute" and el.get("owner") in by_id:
                owner = classes[by_id[el["owner"]]["name"].lower()]
                member = self._clean_member_name(el.get("name"))
                owner["types"][member.lower()] = _text(el.get("attributeType"))
                if owner["enum"]:
                    owner.setdefault("literals", []).append(member)
        parents: Dict[str, set] = {}
        links: List[Dict[str, Any]] = []
        relationships = model.get("relationships") if isinstance(model, dict) else None
        for link_id, rel in (relationships.items() if isinstance(relationships, dict) else ()):
            ends = [
                by_id.get((rel.get(end) or {}).get("element"), {}).get("name", "").lower()
                for end in ("source", "target")
            ] if isinstance(rel, dict) else []
            if len(ends) != 2 or not all(ends):
                continue
            if rel.get("type") in ("ClassInheritance", "ClassGeneralization"):
                parents.setdefault(ends[0], set()).add(ends[1])
                links.append({"id": link_id, "ends": ends, "kind": _INHERITANCE, "name": "", "roles": ["", ""]})
            elif relationship_kind(rel):
                links.append({
                    "id": link_id, "ends": ends, "kind": relationship_kind(rel), "name": _text(rel.get("name")),
                    "roles": [_text((rel.get(end) or {}).get("role")) for end in ("source", "target")],
                })
        constraints = {(b["context"].lower(), b["label"].lower()): b["label"] for b in ocl_constraint_blocks(model or {})}
        return {"classes": classes, "parents": parents, "links": links, "constraints": constraints}

    def _known_type(self, type_name: str, state: Dict[str, Any], coming: Dict[str, bool]) -> Optional[str]:
        """'primitive', 'enum' or 'class' for a type the model can carry, else None."""
        key = type_name.lower()
        if key in self._PRIMITIVE_ATTR_TYPES or key in self._TYPE_ALIAS_NORMALISATION or type_name in self._EDITOR_TYPE_ALIASES:
            return "primitive"
        cls = state["classes"].get(key)
        if cls is not None:
            return "enum" if cls["enum"] else "class"
        if key in coming:
            return "enum" if coming[key] else "class"
        return None

    def _attribute_problem(
        self, owner: str, attribute: Dict[str, Any], state: Dict[str, Any], coming: Dict[str, bool],
    ) -> Optional[str]:
        """Why the type of a new or retyped attribute of a class cannot be stored."""
        type_name = _text(attribute.get("type"))
        if not type_name:
            return None
        kind = self._known_type(type_name, state, coming)
        name = _text(attribute.get("name")) or "the attribute"
        if kind == "class":
            return (
                f"**{owner}.{name}** has the class **{type_name}** as its type; an attribute holds a value or an "
                f"enumeration, so **{owner}** and **{type_name}** need a relationship instead."
            )
        if kind is None:
            return (
                f"**{owner}.{name}** has the type **{type_name}**, which the diagram does not have; "
                "a type is str, int, float, bool, date, datetime, time or one of the diagram's enumerations."
            )
        return None

    @staticmethod
    def _link_names(link: Dict[str, Any]) -> List[str]:
        return [n for n in (link["name"], *link["roles"]) if n]

    def _value_key(self, value: str) -> str:
        """What makes two spellings one value of an enumeration: case, accents and the
        blanks, hyphens and underscores between words do not count, other signs do (A+, A)."""
        return re.sub(r"(?<=\w)[\s_-]+(?=\w)", "", self._plain_letters(value)).lower()

    def _respell_values(self, values: List[Dict[str, Any]], respelled: Dict[str, str]) -> None:
        """Give the values of a new enumeration names that are identifiers. Where that makes
        two of them equal (A+ and A-), those keep their signs, with an underscore for a blank
        or a hyphen, which BESSER refuses in a name."""
        plain = {
            name: self._to_identifier(name, pascal=False) or name
            for name in (_text(value.get("name")) for value in values) if name
        }
        times = Counter(name.lower() for name in plain.values())
        for value in values:
            old = _text(value.get("name"))
            if old and not _is_identifier(old):
                new = plain[old] if times[plain[old].lower()] == 1 else re.sub(r"[\s-]+", "_", old)
                if new != old:
                    value["name"] = respelled[old] = new

    def _default_problem(
        self, owner: str, name: str, type_name: str, changes: Dict[str, Any], state: Dict[str, Any],
    ) -> Optional[str]:
        """Why the default an edit sets does not fit the attribute's type: a
        number for int and float, true or false for bool, a value of the
        enumeration. A value of an enumeration is written in *changes* as the
        enumeration spells it; any other type takes any text."""
        default = changes.get("defaultValue")
        if not isinstance(default, str) or not default.strip() or not type_name:
            return None
        value, fits = default.strip(), True
        kind = numeric_kind(type_name)
        enumeration = state["classes"].get(type_name.lower())
        if kind:
            try:
                fits = float(value) == float(value) and (kind == "float" or float(value).is_integer())
            except ValueError:
                fits = False
        elif type_name.lower() in ("bool", "boolean"):
            fits = value.lower() in ("true", "false")
        elif enumeration is not None and enumeration["enum"]:
            literal = value.rsplit(".", 1)[-1]
            literal = state["respelled"]["members"].get(literal, literal)
            literals = enumeration.get("literals", ())
            spelled = [m for m in literals if m.lower() == literal.lower()] or [
                m for m in literals if self._value_key(m) == self._value_key(literal)]
            fits = bool(spelled)
            if fits and spelled[0] != value.rsplit(".", 1)[-1]:
                changes["defaultValue"] = spelled[0]
        if fits:
            return None
        return f"**{owner}.{name}** is of type **{type_name}**, so its default cannot be **{value}**."

    def _check_edits(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
        respelled: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> List[WrongEdit]:
        """Take the edits that cannot be applied out of *spec* and say why.

        Names of new elements become identifiers in place. The edits are read in
        order: a class an earlier edit of the batch adds, renames or removes is
        seen as the editor will see it. An empty diagram is checked too. Edits
        the handler expands itself (refactorings) are not judged.
        *respelled* collects the new names (``classes``, ``members``) that became
        identifiers: the edits after them, a second answer included, still say
        the name as written.
        """
        mods = spec.get("modifications")
        mods = mods if isinstance(mods, list) else [spec.get("modification")]
        mods = [m for m in mods if isinstance(m, dict)]
        if not mods or not isinstance(current_model, dict) or not isinstance(current_model.get("elements"), dict):
            return []  # no model to check against (an empty diagram is one)
        state = self._edit_state(current_model)
        state["respelled"] = respelled = {} if respelled is None else respelled
        respelled.setdefault("classes", {})
        respelled.setdefault("members", {})
        # Names the batch adds anywhere: an attribute may be typed by an enumeration added after it.
        coming = {
            _text(m["changes"].get("className")).lower(): bool(m["changes"].get("isEnumeration")) or m.get("action") == "add_enum"
            for m in mods if isinstance(m.get("changes"), dict) and _text(m["changes"].get("className"))
        }
        kept: List[Dict[str, Any]] = []
        wrong: List[WrongEdit] = []
        for written in mods:
            self._follow_respelled(written, respelled["classes"])
            instead = self._as_new_members(written, state)
            for mod in instead if instead is not None else self._as_replacement(written, state) or [written]:
                problem = self._edit_problem(mod, state, coming)
                if problem is None:
                    kept.append(mod)
                else:
                    wrong.append(WrongEdit(mod, *problem))
                    logger.info("[ClassDiagram] Edit taken out (%s): %s", mod.get("action"), problem[0])
        for mod in kept:  # what an edit names may be added, and respelled, after it
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
            if isinstance(changes.get("constraint"), str):
                changes["constraint"] = rename_in_rule(changes["constraint"], respelled["members"])
            for holder in [changes, *(a for a in changes.get("attributes") or [] if isinstance(a, dict))]:
                if _text(holder.get("type")).lower() in coming:
                    self._default_problem("", "", _text(holder["type"]), holder, state)
        if wrong or len(kept) != len(mods) or any(a is not b for a, b in zip(kept, mods)):
            spec.pop("modification", None)
            spec.pop("modifications", None)
            if kept:
                self._replace_ops(spec, kept)
        return wrong

    @staticmethod
    def _follow_respelled(mod: Dict[str, Any], respelled: Dict[str, str]) -> None:
        """Point *mod* at the names earlier edits of the batch were given: the
        class it sits on or links, the type of an attribute, the context of a rule."""
        if not respelled:
            return
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        for key in ("className", "sourceClass", "targetClass"):
            if _text(target.get(key)) in respelled:
                target[key] = respelled[_text(target[key])]
        for holder in [changes, *(a for a in changes.get("attributes") or [] if isinstance(a, dict))]:
            if _text(holder.get("type")) in respelled:
                holder["type"] = respelled[_text(holder["type"])]
        if isinstance(changes.get("constraint"), str):
            changes["constraint"] = rename_in_rule(changes["constraint"], respelled)

    def _as_new_members(self, mod: Dict[str, Any], state: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """An enumeration added under the name of one the diagram has, or a
        class an earlier edit already added, is the addition of its members to
        that one: the editor skips the whole edit otherwise. ``None`` when
        *mod* is anything else."""
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        name = _text(changes.get("className"))
        existing = state["classes"].get(state["respelled"]["classes"].get(name, name).lower())
        if mod.get("action") != "add_class" or not existing or existing["enum"] != bool(changes.get("isEnumeration")):
            return None
        if not existing["enum"] and not existing.get("added"):
            return None
        members = [
            {"action": action, "target": {"className": existing["name"]},
             "changes": {"name": _text(member["name"])} if existing["enum"] else dict(member)}
            for key, action in (("attributes", "add_attribute"), ("methods", "add_method"))
            for member in changes.get(key) or [] if isinstance(member, dict) and _text(member.get("name"))
        ]
        # The one who repeats what an earlier edit added is not told that it is there.
        return [m for m in members if not (existing.get("added") and self._has_member(existing, m, state))]

    def _has_member(self, owner: Dict[str, Any], mod: Dict[str, Any], state: Dict[str, Any]) -> bool:
        """Whether *owner* has the attribute, value or method *mod* adds. BESSER keeps the
        names of attributes and methods apart, so ``total()`` stands beside ``total``."""
        name = _text(mod["changes"].get("name"))
        name = state["respelled"]["members"].get(name, name)
        if owner["enum"]:
            return self._value_key(name) in {self._value_key(v) for v in owner.get("literals", ())}
        return self._clean_member_name(name).lower() in owner["methods" if mod.get("action") == "add_method" else "members"]

    @staticmethod
    def _as_replacement(mod: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A constraint added under the name of one its class has replaces that
        one: the old block is removed first, as there is no edit of a
        constraint's text. Empty when *mod* is anything else."""
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        header = OCL_HEADER_RE.search(_text(changes.get("constraint"))) if mod.get("action") == "add_ocl_constraint" else None
        if header is None or not header.group("name"):
            return []
        label = state["constraints"].get((header.group("cls").lower(), header.group("name").lower()))
        if label is None:
            return []
        return [{"action": "remove_element", "target": {"className": header.group("cls"), "constraintName": label}}, mod]

    def _edit_problem(self, mod: Dict[str, Any], state: Dict[str, Any], coming: Dict[str, bool]) -> Optional[tuple]:
        """``(reason, ask)`` when *mod* cannot be applied on *state*; else None, with *state* moved on."""
        action = mod.get("action")
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        classes = state["classes"]
        if not isinstance(mod.get("target"), dict):
            return None  # a shape the handler built itself (an expanded refactoring)

        def cls(name: Any) -> Optional[Dict[str, Any]]:
            return classes.get(_text(name).lower())

        # An edit that sets nothing changes nothing, whatever the reply would say.
        # (A class "renamed" to the name it has is such an edit.)
        same_name = action == "modify_class" and _text(changes.get("name")) == _text(target.get("className"))
        if action in ("modify_class", "modify_relationship", "modify_method") and not any(
                value not in (None, "", []) for key, value in changes.items() if not (same_name and key == "name")):
            named = _text(target.get("methodName")) or _text(target.get("className")) or " and ".join(
                n for n in (_text(target.get("sourceClass")), _text(target.get("targetClass"))) if n)
            return f"I could not tell what to change on **{named or 'the diagram'}**: the edit sets nothing.", True

        def identifier(name: str, *, pascal: bool, known: str) -> str:
            """*name* as an identifier; the change is remembered for the edits that say it as written."""
            if not name or _is_identifier(name):
                return name
            new = self._to_identifier(name, pascal=pascal) or name
            if new != name:
                state["respelled"][known][name] = new
            return new

        def missing(name: str, what: str) -> tuple:
            return f"There is no class **{name}** in the diagram, so I did not {what}; it has to be added first.", True

        if action == "add_class":
            name = identifier(_text(changes.get("className")), pascal=True, known="classes")
            if name:
                changes["className"] = name
            is_enum = bool(changes.get("isEnumeration"))
            attributes = [a for a in changes.get("attributes") or [] if isinstance(a, dict)]
            if is_enum:
                self._respell_values(attributes, state["respelled"]["members"])
            for attribute in attributes:
                if _text(attribute.get("name")) and not is_enum:
                    attribute["name"] = identifier(_text(attribute["name"]), pascal=False, known="members")
                problem = None if is_enum else self._attribute_problem(name, attribute, state, coming) or (
                    self._default_problem(name, _text(attribute.get("name")), _text(attribute.get("type")), attribute, state))
                if problem:
                    return problem, True
            if name and cls(name) is None:
                classes[name.lower()] = {
                    "name": name, "enum": is_enum, "added": True,
                    "members": {self._clean_member_name(a.get("name")).lower() for a in attributes},
                    "methods": {self._clean_member_name(m.get("name")).lower()
                                for m in changes.get("methods") or [] if isinstance(m, dict)},
                    "types": {_text(a.get("name")).lower(): _text(a.get("type")) for a in attributes},
                    "literals": [_text(a.get("name")) for a in attributes],
                }
            return None

        if action in ("add_attribute", "add_method"):
            owner = cls(target.get("className"))
            if owner is None:
                named, member = _text(target.get("className")), _text(changes.get("name"))
                return missing(named, f"add **{member or 'a member'}** to it") if named else None
            member = _text(changes.get("name"))
            if not member:
                return None
            if not owner["enum"]:
                member = changes["name"] = identifier(member, pascal=False, known="members")
            if self._has_member(owner, mod, state):
                kind = "value" if owner["enum"] else "attribute" if action == "add_attribute" else "method"
                return f"**{owner['name']}** already has the {kind} **{member}**, so I did not add it again.", False, True
            if action == "add_attribute" and not owner["enum"]:
                problem = self._attribute_problem(owner["name"], changes, state, coming) or self._default_problem(
                    owner["name"], member, _text(changes.get("type")), changes, state)
                if problem:
                    return problem, True
                owner["types"][member.lower()] = _text(changes.get("type"))
            owner["methods" if action == "add_method" else "members"].add(self._clean_member_name(member).lower())
            if owner["enum"]:
                owner.setdefault("literals", []).append(member)
            return None

        if action == "modify_attribute":
            owner = cls(target.get("className"))
            if owner is not None and not owner["enum"] and _text(changes.get("type")):
                problem = self._attribute_problem(
                    owner["name"], {"name": target.get("attributeName"), "type": changes["type"]}, state, coming)
                if problem:
                    return problem, True
            new, old = _text(changes.get("name")), self._clean_member_name(_text(target.get("attributeName")))
            if not old:
                # No target name: the editor finds the attribute by changes.name, which is then no rename.
                old, new = new, ""
            if owner is not None and not owner["enum"]:
                type_name = _text(changes.get("type")) or owner["types"].get(old.lower(), "")
                problem = self._default_problem(owner["name"], old, type_name, changes, state)
                if problem:
                    return problem, True
                if _text(changes.get("type")):
                    owner["types"][old.lower()] = _text(changes["type"])
            if owner is not None and new:
                if new.lower() != old.lower() and new.lower() in owner["members"]:
                    return f"**{owner['name']}** already has a member named **{new}**, so I did not rename **{old}**.", False
                if not owner["enum"]:
                    new = changes["name"] = identifier(new, pascal=False, known="members")
                owner["members"].discard(old.lower())
                owner["members"].add(new.lower())
                owner["literals"] = [new if v.lower() == old.lower() else v for v in owner.get("literals", ())]
            return None

        if action == "modify_class":
            new, old = _text(changes.get("name")), _text(target.get("className"))
            existing = cls(old)
            wanted = changes.get("isAbstract")
            if existing is not None and isinstance(wanted, bool) and not existing["enum"]:
                others = [k for k, v in changes.items() if k != "isAbstract" and v not in (None, "", [])]
                if wanted == existing.get("abstract", False) and not others:
                    return f"**{existing['name']}** is {'already' if wanted else 'not'} abstract, so nothing changed.", False, True
                existing["abstract"] = wanted
            if not new:
                return None
            new = changes["name"] = identifier(new, pascal=True, known="classes")
            if new.lower() != old.lower() and cls(new) is not None:
                return f"The diagram already has a class **{cls(new)['name']}**, so I did not rename **{old}** to it.", False
            if cls(old) is not None:
                entry = classes.pop(old.lower())
                classes[new.lower()] = {**entry, "name": new}
                for child, line in list(state["parents"].items()):
                    state["parents"][child] = {new.lower() if p == old.lower() else p for p in line}
                if old.lower() in state["parents"]:
                    state["parents"][new.lower()] = state["parents"].pop(old.lower())
                for link in state["links"]:
                    link["ends"] = [new.lower() if e == old.lower() else e for e in link["ends"]]
            return None

        if action == "add_relationship":
            source, dest = _text(target.get("sourceClass")), _text(target.get("targetClass"))
            if not source or not dest:
                return None
            for name in (source, dest):
                if cls(name) is None:
                    return (
                        f"There is no class **{name}** in the diagram, so I did not link **{source}** and "
                        f"**{dest}**; it has to be added first.", True,
                    )
            ends = [source.lower(), dest.lower()]
            if _text(changes.get("relationshipType")).lower() == _INHERITANCE:
                if ends[0] == ends[1] or ends[0] in self._edit_ancestors(state["parents"], ends[1]):
                    return f"**{source}** cannot inherit from **{dest}**: that would make a class its own parent.", False
                if ends[1] in state["parents"].get(ends[0], ()):
                    return f"**{source}** already inherits from **{dest}**.", False, True
                state["parents"].setdefault(ends[0], set()).add(ends[1])
                state["links"].append({"id": None, "ends": ends, "kind": _INHERITANCE, "name": "", "roles": ["", ""]})
                return None
            kind = _text(changes.get("relationshipType")).lower() or "association"
            if kind == "association":
                # A side left blank is "any number", as in a new diagram: the editor
                # would make it "exactly one" (source) and so invent a mandatory end.
                for side in ("sourceMultiplicity", "targetMultiplicity"):
                    if not _text(changes.get(side)):
                        changes[side] = "0..*"
            new_link = {"id": None, "ends": ends, "kind": kind, "name": _text(changes.get("name")),
                        "roles": ["", _text(changes.get("roleName"))]}
            name = self._link_names(new_link)
            for link in state["links"]:
                names = self._link_names(link)
                same_name = {n.lower() for n in name} & {n.lower() for n in names}
                if set(link["ends"]) == set(ends) and link["kind"].endswith(kind) and (not name or same_name):
                    called = f" ({names[0]})" if names else ""
                    return (
                        f"**{source}** and **{dest}** are already linked by {'an' if kind[0] in 'ai' else 'a'} "
                        f"{kind}{called}; a second one needs a name of its own.", False, True,
                    )
            state["links"].append(new_link)
            return None

        if action == "modify_relationship":
            # Its classes and ends are in the stored direction by now.
            for link in state["links"]:
                if link["id"] and link["id"] == target.get("relationshipId"):
                    link["kind"] = _text(changes.get("relationshipType")).lower() or link["kind"]
                    link["name"] = _text(changes.get("name")) or link["name"]
                    link["roles"][1] = _text(changes.get("roleName")) or link["roles"][1]
            return None

        if action == "add_ocl_constraint":
            text = _text(changes.get("constraint"))
            header = OCL_HEADER_RE.search(text)
            if header is None:
                return (
                    "The constraint is not written as OCL (context Class inv name: expression), "
                    "so I did not add it.", True,
                )
            if cls(header.group("cls")) is None:
                return missing(header.group("cls"), "add a constraint on it")
            if header.group("name"):
                state["constraints"][(header.group("cls").lower(), header.group("name").lower())] = header.group("name")
            return None

        if action == "remove_element":
            # What the batch removes is gone for the edits after it (a link or a member replaced by a new one).
            owner, source, dest = (_text(target.get(k)).lower() for k in ("className", "sourceClass", "targetClass"))
            wanted = _text(target.get("relationshipName")).lower()
            member = _text(target.get("attributeName")) or _text(target.get("methodName"))
            if _text(target.get("constraintName")):
                state["constraints"].pop((owner, _text(target["constraintName"]).lower()), None)
            elif target.get("relationshipId") or (source and dest):
                # By the id of the link; one this batch added has none and goes by its classes and name.
                gone = [link for link in state["links"] if link["id"] == target.get("relationshipId")] if target.get(
                    "relationshipId") else [
                    link for link in state["links"] if set(link["ends"]) == {source, dest}
                    and (not wanted or link["kind"].endswith(wanted) or wanted in {n.lower() for n in self._link_names(link)})
                ]
                for link in gone:
                    state["links"].remove(link)
                    if link["kind"] == _INHERITANCE:
                        state["parents"].get(link["ends"][0], set()).discard(link["ends"][1])
            elif member and owner in classes:
                gone_name = self._clean_member_name(member).lower()
                classes[owner]["members" if _text(target.get("attributeName")) else "methods"].discard(gone_name)
                classes[owner]["literals"] = [v for v in classes[owner].get("literals", ()) if v.lower() != gone_name]
            elif owner and not any(target.get(k) for k in ("constraintName", "relationshipName", "relationshipId", "removeAll")):
                classes.pop(owner, None)
                state["parents"].pop(owner, None)
                state["links"] = [link for link in state["links"] if owner not in link["ends"]]
        return None

    def _unlinked_note(self, mods: List[Dict[str, Any]], current_model: Optional[Dict[str, Any]]) -> Optional[str]:
        """A sentence naming the classes the edits add to a diagram that has
        classes and link to none: said, and offered as the next step, never
        linked on a guess."""
        if not any(not c["enum"] for c in self._edit_state(current_model)["classes"].values()):
            return None
        linked = {
            _text((m.get("target") or {}).get(key)).lower()
            for m in mods if m.get("action") == "add_relationship" and isinstance(m.get("target"), dict)
            for key in ("sourceClass", "targetClass")
        }
        alone = [
            _text(m["changes"].get("className")) for m in mods
            if m.get("action") == "add_class" and isinstance(m.get("changes"), dict)
            and not m["changes"].get("isEnumeration") and _text(m["changes"].get("className"))
            and _text(m["changes"]["className"]).lower() not in linked
        ]
        if not alone:
            return None
        listed = " and ".join(f"**{name}**" for name in dict.fromkeys(alone))
        return f"{listed} {'is' if len(set(alone)) == 1 else 'are'} not linked to another class yet."

    @staticmethod
    def _edit_ancestors(parents: Dict[str, set], name: str) -> set:
        """Every class *name* inherits from, directly or not."""
        seen: set = set()
        todo = [name]
        while todo:
            for parent in parents.get(todo.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    todo.append(parent)
        return seen
