"""Checks on the edits of a class diagram before they are sent to the editor.

A new diagram goes through the repairs of ``ClassDiagramHandler._build_system``;
an edit used to be sent as the model wrote it. The editor then creates an empty
class for a link to a class that does not exist, skips an attribute the class
already has while the reply says "Added", and stores a type or a name the
BUML conversion refuses. :meth:`ClassEditChecks._check_edits` reads the edits
in the order the editor applies them, repairs what has one right reading and
takes out the rest with the reason. Whether a type or a default fits is asked
of the model as it is after all edits, so the order of the edits does not
matter.
"""

from __future__ import annotations

import copy
import logging
import re
from collections import Counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from schemas.class_diagram import numeric_kind, split_parameters
from utilities.model_context import OCL_HEADER_RE, ocl_constraint_blocks, relationship_kind

logger = logging.getLogger(__name__)

_INHERITANCE = "inheritance"


class WrongEdit(NamedTuple):
    """An edit that cannot be applied, or a part of one that was left out or changed (then *op* is
    another edit than those that are sent, or one of them). *ask*: the model may know a better edit.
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


def _split_default(type_text: Any) -> Tuple[str, str]:
    """The type and the default of a method parameter, which travel as one text: ``float = 0.1``."""
    type_name, _, default = _text(type_text).partition("=")
    return type_name.strip(), default.strip()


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

    # An edit is read again until the model it leads to stays the same; two readings are the rule.
    _MAX_READINGS = 6

    @staticmethod
    def _class_entry(uid: str, name: str, *, enum: bool, abstract: bool = False, added: bool = False) -> Dict[str, Any]:
        """What the checks know of one class. *uid* stays when it is renamed. ``values`` are the names of
        its attributes as spelled; ``renamed`` maps the lowercased old name of one to its new name."""
        return {"uid": uid, "name": name, "enum": enum, "abstract": abstract, "added": added, "changed": added,
                "attributes": {}, "methods": {}, "values": [], "renamed": {}}

    @staticmethod
    def _attribute_entry(name: str, type_name: Any, default: Any, op: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """One attribute; *op* is the edit that gave it its type and default, None for what the diagram has."""
        default = "" if default is None else str(default).strip()
        return {"name": name, "type": _text(type_name), "default": default,
                "type_op": op, "default_op": op if default else None}

    def _edit_state(self, model: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """What the checks read of *model*: classes with their members, parents and links."""
        elements = model.get("elements") if isinstance(model, dict) else None
        elements = elements if isinstance(elements, dict) else {}
        by_id = self._existing_classes(model)
        classes = {
            c["name"].lower(): self._class_entry(
                uid, c["name"], enum=c["type"] == "Enumeration", abstract=c["type"] == "AbstractClass")
            for uid, c in by_id.items()
        }
        for el in elements.values():
            if not isinstance(el, dict) or el.get("owner") not in by_id:
                continue
            owner = classes[by_id[el["owner"]]["name"].lower()]
            member = self._clean_member_name(el.get("name"))
            if el.get("type") == "ClassAttribute":
                owner["attributes"][member.lower()] = self._attribute_entry(
                    member, el.get("attributeType"), el.get("defaultValue"))
                owner["values"].append(member)
            elif el.get("type") == "ClassMethod":
                owner["methods"][member.lower()] = {
                    "name": member, "signature": _text(el.get("name")), "op": None, "fields": bool(el.get("signatureInFields"))}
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
        return {"classes": classes, "parents": parents, "links": links, "constraints": constraints, "removed": set()}

    @staticmethod
    def _outcome(state: Dict[str, Any]) -> tuple:
        """What other edits depend on in the model *state* describes: its classes, their values and links."""
        return (
            {c["uid"]: (c["name"], c["enum"], tuple(c["values"])) for c in state["classes"].values()},
            sorted(tuple(sorted(link["ends"])) for link in state["links"]),
        )

    @staticmethod
    def _class_at_end(name: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The class that *name* says now, as it is after all edits; None when it is gone or never there."""
        now, end = state["classes"].get(name.lower()), state["end"]["classes"]
        same = next((c for c in end.values() if c["uid"] == now["uid"]), None) if now else None
        return same or end.get(name.lower())

    def _known_type(self, type_name: str, state: Dict[str, Any]) -> Optional[str]:
        """'primitive', 'enum' or 'class' for a type the model can carry after all edits, else None."""
        key = type_name.lower()
        if key in self._PRIMITIVE_ATTR_TYPES or key in self._TYPE_ALIAS_NORMALISATION or type_name in self._EDITOR_TYPE_ALIASES:
            return "primitive"
        cls = self._class_at_end(type_name, state)
        return None if cls is None else "enum" if cls["enum"] else "class"

    def _stored_type(self, type_name: str, state: Dict[str, Any]) -> str:
        """The spelling of a known type under which the editor and BESSER find it."""
        key = type_name.lower()
        if not type_name or type_name in self._EDITOR_TYPE_ALIASES:
            return type_name
        if key in self._TYPE_ALIAS_NORMALISATION:
            return self._TYPE_ALIAS_NORMALISATION[key]
        if key in self._PRIMITIVE_ATTR_TYPES:
            return self._EDITOR_TYPE_ALIASES.get(key, key)
        cls = state["classes"].get(key) or (self._class_at_end(type_name, state) if state["end"] else None)
        return cls["name"] if cls else type_name

    def _attribute_problem(self, owner: str, attribute: Dict[str, Any], state: Dict[str, Any]) -> Optional[str]:
        """Why the type of a new or retyped attribute of a class cannot be stored."""
        type_name = _text(attribute.get("type"))
        if not type_name or state["end"] is None:
            return None
        kind = self._known_type(type_name, state)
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
        """What makes a text mean a value of an enumeration that is spelled otherwise: case, accents and
        the blanks, hyphens and underscores between words do not count, other signs do (A+, A)."""
        return re.sub(r"(?<=\w)[\s_-]+(?=\w)", "", self._plain_letters(value)).lower()

    def _same_value(self, name: str, value: str) -> bool:
        """Whether *name* says the *value* of an enumeration: :meth:`_value_key`, and the same numbers (1-5 is not 15)."""
        return self._value_key(name) == self._value_key(value) and re.findall(r"\d+", name) == re.findall(r"\d+", value)

    @staticmethod
    def _with_signs(name: str) -> str:
        return re.sub(r"[\s-]+|^(?=\d)", "_", name)

    def _respell_values(
        self, owner: str, values: List[Dict[str, Any]], state: Dict[str, Any], others: Sequence[str] = (),
    ) -> None:
        """Give new values of an enumeration names that are identifiers. Where that makes
        two of them equal (A+ and A-), or equal to one of the *others* it has, those keep their
        signs, with an underscore for a blank or a hyphen and before a digit, as BESSER wants it."""
        plain = {
            name: self._to_identifier(name, pascal=False) or name
            for name in (_text(value.get("name")) for value in values) if name
        }
        times = Counter(plain.values())
        taken = {other.lower() for other in others}  # the editor takes no value that differs from one only in case
        for value in values:
            old = _text(value.get("name"))
            if old and not _is_identifier(old):
                new = plain[old] if times[plain[old]] == 1 and plain[old].lower() not in taken else self._with_signs(old)
                state["respelled"]["values"][owner.lower(), old] = new
                if new != old:
                    value["name"] = state["respelled"]["members"][old] = new

    def _default_problem(
        self, owner: str, name: str, type_name: str, changes: Dict[str, Any], state: Dict[str, Any],
    ) -> Optional[str]:
        """Why the default an edit sets does not fit the attribute's type: a
        number for int and float, true or false for bool, a value of the
        enumeration. A value of an enumeration is written in *changes* as the
        enumeration spells it; any other type takes any text."""
        default = changes.get("defaultValue")
        if not isinstance(default, str) or not default.strip() or not type_name or state["end"] is None:
            return None
        value, fits = default.strip(), True
        kind = numeric_kind(type_name)
        enumeration = self._class_at_end(type_name, state)
        if kind:
            try:
                fits = float(value) == float(value) and (kind == "float" or float(value).is_integer())
            except ValueError:
                fits = False
        elif type_name.lower() in ("bool", "boolean"):
            fits = value.lower() in ("true", "false")
        elif enumeration is not None and enumeration["enum"]:
            literal = value.rsplit(".", 1)[-1]
            values, respelled = enumeration["values"], state["respelled"]
            literal = respelled["values"].get((enumeration["name"].lower(), literal)) or respelled["members"].get(literal, literal)
            for _ in enumeration["renamed"]:  # a value that got another name takes the default along
                if literal in values:
                    break
                literal = enumeration["renamed"].get(literal.lower(), literal)
            spelled = [v for v in values if v == literal] or [v for v in values if v.lower() == literal.lower()] or [
                v for v in values if v.lower() == self._with_signs(literal).lower()] or [
                v for v in values if self._value_key(v) == self._value_key(literal)]
            fits = bool(spelled)
            if fits and spelled[0] != value.rsplit(".", 1)[-1]:
                changes["defaultValue"] = spelled[0]
        if fits:
            return None
        return f"**{owner}.{name}** is of type **{type_name}**, so its default cannot be **{value}**."

    def _left_out_default(
        self, owner: str, name: str, type_name: str, changes: Dict[str, Any], mod: Dict[str, Any], state: Dict[str, Any],
    ) -> Optional[str]:
        """Why the edit *mod* is refused for the default *changes* sets, so that the model is asked for
        a better one. In the last answer the default alone is left out, and the rest of the edit stays."""
        problem = self._default_problem(owner, name, type_name, changes, state)
        if problem is None or not state["last"]:
            return problem
        state["said"].append(WrongEdit(mod, f"{problem[:-1]}; I left that default out.", False))
        changes["defaultValue"] = None
        return None

    def _take_better_defaults(self, refused: Sequence[Dict[str, Any]], answered: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """*answered* without the edits that only give a default to an attribute of a *refused* edit, which
        adds it: the default is put there, as the attribute is not in the diagram yet."""
        new = {
            (_text(m["target"].get("className")).lower() if m["action"] == "add_attribute" else _text(m["changes"].get("className")).lower(),
             _text(a.get("name")).lower()): a
            for m in refused if m.get("action") in ("add_attribute", "add_class") and isinstance(m.get("changes"), dict)
            for a in ([m["changes"]] if m["action"] == "add_attribute" else m["changes"].get("attributes") or [])
        }
        left = []
        for m in answered:
            target, changes = self._set_parts(m)
            attribute = new.get((_text(target.get("className")).lower(), _text(target.get("attributeName")).lower()))
            if m.get("action") == "modify_attribute" and attribute and set(changes) <= {"defaultValue"}:
                attribute["defaultValue"] = changes.get("defaultValue")
            else:
                left.append(m)
        return left

    def _check_edits(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
        respelled: Optional[Dict[str, Dict[str, str]]] = None, last: bool = False,
    ) -> List[WrongEdit]:
        """Take the edits that cannot be applied out of *spec* and say why.

        Names of new elements become identifiers in place. The edits are read in
        order: a class an earlier edit of the batch adds, renames or removes is
        seen as the editor will see it. What depends on the model after all
        edits (the type of an attribute, its default) is judged by the outcome of
        the reading before: they are read until the outcome stays the same. What
        the edits leave behind on other elements is repaired last
        (:meth:`_settle`). An empty diagram is checked too. Edits the handler
        expands itself (refactorings) are not judged.
        *respelled* collects the new names (``classes``, ``members``, and ``values`` by
        their enumeration) that became identifiers: the edits after them, a second
        answer included, still say the name as written. *last*: the model is not asked again, so an edit goes
        without the part of it that is wrong where it can (a default).
        """
        mods = spec.get("modifications")
        mods = mods if isinstance(mods, list) else [spec.get("modification")]
        mods = [m for m in mods if isinstance(m, dict)]
        if not mods or not isinstance(current_model, dict) or not isinstance(current_model.get("elements"), dict):
            return []  # no model to check against (an empty diagram is one)
        respelled = {} if respelled is None else respelled
        respelled.setdefault("classes", {})
        respelled.setdefault("members", {})
        respelled.setdefault("values", {})
        written = copy.deepcopy(mods)
        end: Optional[Dict[str, Any]] = None
        for _ in range(self._MAX_READINGS):
            for mod, first in zip(mods, written):  # the same objects: the caller knows its edits by them
                mod.clear()
                mod.update(copy.deepcopy(first))
            state = self._edit_state(current_model)
            state.update(respelled=respelled, end=end, last=last, said=[], mods=mods)
            kept, wrong = self._read_edits(mods, state)
            if end is not None and self._outcome(state) == self._outcome(end):
                break
            end = state
        for edit in wrong:
            logger.info("[ClassDiagram] Edit taken out (%s): %s", edit.op.get("action"), edit.reason)
        for mod in kept:  # what a rule names may be added, and respelled, after it
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
            if isinstance(changes.get("constraint"), str):
                changes["constraint"] = rename_in_rule(changes["constraint"], respelled["members"])
        wrong += self._settle(kept, state)
        if wrong or len(kept) != len(mods) or any(a is not b for a, b in zip(kept, mods)):
            spec.pop("modification", None)
            spec.pop("modifications", None)
            if kept:
                self._replace_ops(spec, kept)
        return wrong

    def _read_edits(self, mods: List[Dict[str, Any]], state: Dict[str, Any]) -> tuple:
        """``(edits to send, WrongEdits)`` of one reading of *mods*, with *state* moved on."""
        kept: List[Dict[str, Any]] = []
        wrong: List[WrongEdit] = []
        for number, written in enumerate(mods):
            state["number"], state["said"] = number, []
            self._follow_respelled(written, state["respelled"]["classes"])
            instead = self._as_new_members(written, state)
            sent = False
            for mod in instead if instead is not None else self._as_replacement(written, state) or [written]:
                problem = self._edit_problem(mod, state)
                if problem is None:
                    kept.append(mod)
                    sent = True
                else:
                    wrong.append(WrongEdit(mod, *problem))
            if sent:
                wrong += state["said"]
        return kept, wrong

    def _settle(self, kept: List[Dict[str, Any]], state: Dict[str, Any]) -> List[WrongEdit]:
        """Repair what the *kept* edits would leave in the model that BESSER refuses: the type
        of an attribute or a method that is gone, a type no method can have, and a default that is
        no value of its type any more. Appends the edits needed to *kept*."""
        state["end"], notes = state, []

        def edit(action: str, owner: str, key: str, name: str, op: Optional[Dict[str, Any]], **changes: Any) -> Dict[str, Any]:
            """Set *changes* with *op*, the edit that already changes this member, or with a new one."""
            if op is None or not str(op.get("action")).startswith("modify_"):
                op = {"action": action, "target": {"className": owner, key: name}, "changes": {}}
                kept.append(op)
            op["changes"].update(changes)
            return op

        for cls in list(state["classes"].values()):
            if cls["enum"]:
                continue
            for a in cls["attributes"].values():
                shown, enumeration = f"**{cls['name']}.{a['name']}**", state["classes"].get(a["type"].lower())
                if a["type_op"] is None and a["type"].lower() in state["removed"] and enumeration is None:
                    op = edit("modify_attribute", cls["name"], "attributeName", a["name"], None, type="str")
                    notes.append(WrongEdit(op, f"{shown} was of type **{a['type']}**, which is gone, so it holds text now.", False))
                elif a["default"] and a["default_op"] is None and (
                        a["type_op"] is not None or enumeration is not None and enumeration["changed"]):
                    stored = {"defaultValue": a["default"]}
                    if self._default_problem(cls["name"], a["name"], a["type"], stored, state):
                        op = edit("modify_attribute", cls["name"], "attributeName", a["name"], a["type_op"], defaultValue="")
                        notes.append(WrongEdit(
                            op, f"{shown} had the default **{a['default']}**, which does not fit **{a['type']}** any more, "
                            "so it has no default now.", False))
                    elif stored["defaultValue"] != a["default"]:
                        edit("modify_attribute", cls["name"], "attributeName", a["name"], a["type_op"], **stored)
            for m in cls["methods"].values():
                self._settle_method(cls["name"], m, state, edit, notes)
        return notes

    def _settle_method(
        self, owner: str, method: Dict[str, Any], state: Dict[str, Any], edit: Callable[..., Dict[str, Any]],
        notes: List[WrongEdit],
    ) -> None:
        """Give the parameters and the result of *method* a type BESSER can read: ``any``
        for one the model does not have. In a method the edits do not touch, only a type they remove is changed."""
        shown = f"**{owner}.{method['name']}**"
        said, stored = method.get("changes"), self._read_signature(method["signature"])

        def gone(type_name: str) -> bool:
            if method.get("changes") is not None:
                return self._known_type(type_name, state) is None
            return not state["removed"].isdisjoint(re.findall(r"\w+", type_name.lower()))

        if said is None:
            if not gone(method["signature"].partition("(")[2]):
                return
            said = stored
        defaults = {n: d or _split_default(p.get("type"))[1] for p in stored["parameters"] for n, d in [_split_default(p["name"])]}
        lost = []
        parameters = [dict(p) if isinstance(p, dict) else p for p in said.get("parameters") or []]
        for holder, key, what in [
            *((p, "type", f"the parameter **{p.get('name')}** of {shown}") for p in parameters if isinstance(p, dict)),
            (said, "returnType", f"the result of {shown}"),
        ]:
            type_name, default = _split_default(holder.get(key))
            if type_name and gone(type_name):
                holder[key] = "any"
                with_it = f", and its default **{default}** went with it" if default and not method["fields"] else ""
                lost.append(f"{what} is of type **any**: the diagram has no type **{type_name}**{with_it}.")
            elif key == "type" and method["fields"]:
                # The editor keeps the default such a parameter has, and takes the whole text for its type.
                name, untyped = _split_default(holder["name"])
                holder.update(name=name, **({key: type_name} if type_name else {}))
                if (default or untyped) != defaults.get(name, ""):
                    lost.append(f"The default of {what} is still {f'**{defaults[name]}**' if defaults.get(name) else 'empty'}: "
                                "I cannot change it here, set it in the class itself.")
        if parameters == (said.get("parameters") or []) and not lost:
            return
        op = method["op"]
        if method.get("changes") is None:
            op = edit("modify_method", owner, "methodName", method["name"], None, parameters=parameters, returnType=said["returnType"])
        elif said.get("parameters"):
            said["parameters"] = parameters
        notes += [WrongEdit(op, reason[0].upper() + reason[1:], False) for reason in lost]

    def _remember_method(
        self, owner: Dict[str, Any], changes: Dict[str, Any], op: Dict[str, Any], state: Dict[str, Any],
        before: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Put the method *changes* describes on *owner*, for :meth:`_settle`; *op* is the edit that
        holds it, *before* the method it edits."""
        before = before or {"name": "", "signature": "", "fields": False}
        name = self._clean_member_name(_text(changes.get("name")) or before["name"])
        for holder, key in [*((p, "type") for p in changes.get("parameters") or [] if isinstance(p, dict)), (changes, "returnType")]:
            if _text(holder.get(key)) and _text(holder[key]).lower() != "void":
                type_name, default = _split_default(holder[key])
                holder[key] = self._stored_type(type_name, state) + (f" = {default}" if default else "")
        given = {p.get("name"): p for p in changes.get("parameters") or [] if isinstance(p, dict)}
        had = {p["name"]: _split_default(p.get("type")) for p in self._read_signature(before["signature"])["parameters"]}
        if {n: _split_default(p.get("type"))[0] for n, p in given.items()} != {n: t for n, (t, _) in had.items()}:
            # The edit is about another parameter: a default it does not repeat stays.
            for n in given.keys() & had.keys():
                if had[n][1] and _text(given[n].get("type")) == had[n][0]:
                    given[n]["type"] = " = ".join(had[n])
        owner["methods"][name.lower()] = {**before, "name": name, "changes": changes, "op": op}

    @staticmethod
    def _read_signature(signature: str) -> Dict[str, Any]:
        """``parameters`` and ``returnType`` of a stored method, ``"+ f(a: int = 1): bool"``: the texts
        before and after the colon as written, so that the editor puts the same signature together."""
        inside, _, result = signature.partition("(")[2].rpartition(")")
        parameters = []
        for part in split_parameters(inside):
            # A colon after the "=" belongs to the default: t = {"a": 1}.
            name, _, type_name = part.partition(":") if ":" in part.partition("=")[0] else (part, "", "")
            if name.strip():
                parameters.append({"name": name.strip(), **({"type": type_name.strip()} if type_name.strip() else {})})
        return {"parameters": parameters, "returnType": result.strip().lstrip(":").strip() or None}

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
        that one: the editor skips the whole edit otherwise. An enumeration under the
        name of a class that can be one makes that class the enumeration first.
        ``None`` when *mod* is anything else."""
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        name = _text(changes.get("className"))
        existing = state["classes"].get(state["respelled"]["classes"].get(name, name).lower())
        if mod.get("action") != "add_class" or not existing:
            return None
        is_enum, first = bool(changes.get("isEnumeration")), []
        if is_enum:
            self._tidy_members(existing["name"], changes, state)
        if existing["enum"] != is_enum:
            if not is_enum or self._keeps_a_class(existing, changes, state):
                return None  # _edit_problem says why
            first = [{"action": "modify_class", "target": {"className": existing["name"]}, "changes": {"isEnumeration": True}}]
        elif not is_enum and not existing["added"]:
            return None
        members = [
            {"action": action, "target": {"className": existing["name"]},
             "changes": {"name": _text(member["name"])} if is_enum else dict(member)}
            for key, action in (("attributes", "add_attribute"), ("methods", "add_method"))
            for member in changes.get(key) or [] if isinstance(member, dict) and _text(member.get("name"))
        ]
        # The one who repeats what an earlier edit added is not told that it is there, unless it is spelled otherwise.
        quiet = existing["added"] or bool(first)

        def repeated(name: str) -> bool:
            return state["respelled"]["values"].get((existing["name"].lower(), name), name) in existing["values"]

        return first + [m for m in members if not (quiet and (
            repeated(m["changes"]["name"]) if is_enum else self._has_member(existing, m, state)))]

    def _keeps_a_class(self, existing: Dict[str, Any], changes: Dict[str, Any], state: Dict[str, Any]) -> str:
        """What the class *existing* has, after all edits, that an enumeration with the values
        of *changes* cannot have: other attributes, methods, relationships. Empty when it can be that enumeration."""
        end = state["end"] and next((c for c in state["end"]["classes"].values() if c["uid"] == existing["uid"]), None)
        if not end:
            return ""
        values = {self._value_key(_text(v.get("name"))) for v in changes.get("attributes") or [] if isinstance(v, dict)}
        others = [v for v in existing["values"] if v in end["values"] and self._value_key(v) not in values]
        methods = [m["name"] for key, m in existing["methods"].items() if key in end["methods"]]
        names = {key: c["name"] for key, c in state["end"]["classes"].items()}
        own = end["name"].lower()
        linked = [names.get(link["ends"][link["ends"][0] == own], "itself")
                  for link in state["end"]["links"] if own in link["ends"]]
        return " and ".join(
            f"{one if len(found) == 1 else many} {', '.join(f'**{n}**' for n in dict.fromkeys(found))}"
            for one, many, found in (("the attribute", "the attributes", others), ("the method", "the methods", methods),
                                     ("a relationship with", "relationships with", linked)) if found)

    def _as_identifier(self, name: str, state: Dict[str, Any], *, pascal: bool = False) -> str:
        """*name* as an identifier; the change is remembered for the edits that say it as written."""
        if not name or _is_identifier(name):
            return name
        new = self._to_identifier(name, pascal=pascal) or name
        if new != name:
            state["respelled"]["classes" if pascal else "members"][name] = new
        return new

    def _tidy_members(self, owner: str, changes: Dict[str, Any], state: Dict[str, Any]) -> None:
        """Give the members of a new class or enumeration names that are identifiers and
        leave out the ones whose name is there already: BESSER refuses a model with two."""
        is_enum = bool(changes.get("isEnumeration"))

        repeated: List[Tuple[Dict[str, Any], str]] = []

        def once(members: List[Any], key: Callable[[str], str], noun: str) -> List[Any]:
            seen: Dict[str, Dict[str, Any]] = {}
            left = []
            for member in members:
                name = _text(member.get("name")) if isinstance(member, dict) else ""
                if name and key(name) in seen:
                    repeated.append((seen[key(name)], noun))
                    continue
                if name:
                    seen[key(name)] = member
                left.append(member)
            return left

        attributes, methods = changes.get("attributes") or [], changes.get("methods") or []
        if is_enum:
            # Before their names change, as the same value twice would keep its signs, and after.
            attributes = once(attributes, str, "value")
            # What the diagram's enumeration has is left as written, for the reply; the rest stays apart from it.
            there = state["classes"].get(owner.lower())
            there = there if there and there["enum"] else None
            self._respell_values(owner, [
                a for a in attributes if isinstance(a, dict) and not (there and self._stored_value(there, _text(a.get("name")), state))
            ], state, there["values"] if there else ())
            changes["attributes"] = once(attributes, str, "value")
        else:
            for member in [*attributes, *methods]:
                if isinstance(member, dict) and _text(member.get("name")):
                    member["name"] = self._as_identifier(_text(member["name"]), state)
            for name, members, noun in (("attributes", attributes, "attribute"), ("methods", methods, "method")):
                if members:
                    changes[name] = once(members, lambda n: self._clean_member_name(n).lower(), noun)
        for reason in dict.fromkeys(
                f"**{owner}** was to get the {noun} **{member['name']}** more than once, so I added it once."
                for member, noun in repeated):
            state["said"].append(WrongEdit({"action": "add_class", "changes": {"className": owner}}, reason, False))

    def _stored_value(self, owner: Dict[str, Any], name: str, state: Dict[str, Any]) -> Optional[str]:
        """The value of the enumeration *owner* that a new value *name* is already. The editor takes none
        that differs from one only in case; a sign makes another value (A+ next to A)."""
        name = state["respelled"]["values"].get((owner["name"].lower(), name), name)
        same = {name.lower(), self._with_signs(name).lower()}
        return next((v for v in owner["values"] if v.lower() in same), None) or (None if _is_identifier(name) else next(
            (v for v in owner["values"] if self._same_value(name, v)), None))

    def _has_member(self, owner: Dict[str, Any], mod: Dict[str, Any], state: Dict[str, Any]) -> bool:
        """Whether *owner* has the attribute, value or method *mod* adds. BESSER keeps the
        names of attributes and methods apart, so ``total()`` stands beside ``total``."""
        name = _text(mod["changes"].get("name"))
        if owner["enum"]:
            return self._stored_value(owner, name, state) is not None
        name = state["respelled"]["members"].get(name, name)
        return self._clean_member_name(name).lower() in owner["methods" if mod.get("action") == "add_method" else "attributes"]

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

    def _edit_problem(self, mod: Dict[str, Any], state: Dict[str, Any]) -> Optional[tuple]:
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

        def missing(name: str, what: str) -> tuple:
            return f"There is no class **{name}** in the diagram, so I did not {what}; it has to be added first.", True

        if action == "add_class":
            name = self._as_identifier(_text(changes.get("className")), state, pascal=True)
            if name:
                changes["className"] = name
            is_enum, existing = bool(changes.get("isEnumeration")), cls(name)
            if existing is not None and existing["enum"] != is_enum:  # the editor skips it: the name is taken
                if existing["enum"]:
                    return f"**{name}** is an enumeration of the diagram, so I did not add a class of that name.", True
                has = self._keeps_a_class(existing, changes, state)
                return (f"**{existing['name']}** is a class of the diagram with {has}, which an enumeration cannot have, "
                        "so I did not make it one."), True
            self._tidy_members(name, changes, state)
            attributes = [a for a in changes.get("attributes") or [] if isinstance(a, dict)]
            if state["last"] and not is_enum:  # the class goes without the attribute that cannot be stored
                problems = [self._attribute_problem(name, a, state) for a in attributes]
                state["said"] += [WrongEdit(mod, f"{p[:-1]}; I left that attribute out.", False) for p in problems if p]
                attributes = [a for a, p in zip(attributes, problems) if not p]
                if any(problems):
                    changes["attributes"] = attributes
            entry = self._class_entry(f"new {state['number']}", name, enum=is_enum, abstract=bool(changes.get("isAbstract")), added=True)
            for attribute in attributes:
                member = self._clean_member_name(attribute.get("name"))
                if not is_enum:
                    problem = self._attribute_problem(name, attribute, state) or self._left_out_default(
                        name, member, _text(attribute.get("type")), attribute, mod, state)
                    if problem:
                        return problem, True
                    if _text(attribute.get("type")):
                        attribute["type"] = self._stored_type(_text(attribute["type"]), state)
                entry["attributes"][member.lower()] = self._attribute_entry(
                    member, attribute.get("type"), attribute.get("defaultValue"), mod)
                entry["values"].append(member)
            for method in changes.get("methods") or []:
                if isinstance(method, dict):
                    self._remember_method(entry, method, mod, state)
            if name and existing is None:
                classes[name.lower()] = entry
                state["removed"].discard(name.lower())
            return None

        if action in ("add_attribute", "add_method"):
            owner = cls(target.get("className"))
            if owner is None:
                named, member = _text(target.get("className")), _text(changes.get("name"))
                return missing(named, f"add **{member or 'a member'}** to it") if named else None
            member = _text(changes.get("name"))
            if not member:
                return None
            # The members of a class that a later edit makes an enumeration are its values already.
            end = self._class_at_end(owner["name"], state) if state["end"] else None
            is_value = owner["enum"] or bool(end and end["enum"])
            if not is_value:
                member = changes["name"] = self._as_identifier(member, state)
            if self._has_member(owner, mod, state):
                kind = "value" if owner["enum"] else "attribute" if action == "add_attribute" else "method"
                if owner["enum"]:
                    member = self._stored_value(owner, member, state)
                return f"**{owner['name']}** already has the {kind} **{member}**, so I did not add it again.", False, True
            if action == "add_method":
                self._remember_method(owner, changes, mod, state)
                return None
            if is_value:
                asked = [_text(m["changes"].get("name")) for m in state["mods"]  # A+ stays apart from an A that comes later
                         if m.get("action") == action and isinstance(m.get("changes"), dict) and isinstance(m.get("target"), dict)
                         and _text(m["target"].get("className")).lower() == owner["name"].lower()]
                self._respell_values(owner["name"], [changes], state, [
                    *owner["values"], *(n for n in asked if not self._same_value(member, n))])
                member = changes["name"]
            if not is_value:
                problem = self._attribute_problem(owner["name"], changes, state) or self._left_out_default(
                    owner["name"], member, _text(changes.get("type")), changes, mod, state)
                if problem:
                    return problem, True
                if _text(changes.get("type")):
                    changes["type"] = self._stored_type(_text(changes["type"]), state)
            name = self._clean_member_name(member)
            owner["attributes"][name.lower()] = self._attribute_entry(name, changes.get("type"), changes.get("defaultValue"), mod)
            owner["values"].append(member)
            return None

        if action == "modify_attribute":
            owner = cls(target.get("className"))
            new, old = _text(changes.get("name")), self._clean_member_name(_text(target.get("attributeName")))
            if not old:
                # No target name: the editor finds the attribute by changes.name, which is then no rename.
                old, new = new, ""
            if owner is None:
                return None
            has = old.lower() in owner["attributes"]
            attribute = owner["attributes"].get(old.lower()) or self._attribute_entry(old, "", "")
            if not owner["enum"]:
                problem = self._attribute_problem(owner["name"], {"name": old, "type": changes.get("type")}, state)
                if problem:
                    return problem, True
                if _text(changes.get("type")):
                    changes["type"] = self._stored_type(_text(changes["type"]), state)
                type_name = _text(changes.get("type")) or attribute["type"]
                more = any(v not in (None, "", []) for k, v in changes.items() if k != "defaultValue")
                problem = (self._left_out_default(owner["name"], old, type_name, changes, mod, state) if more
                           else self._default_problem(owner["name"], old, type_name, changes, state))
                if problem:
                    return problem, True
            if new:
                if new.lower() != old.lower() and new.lower() in owner["attributes"]:
                    return f"**{owner['name']}** already has a member named **{new}**, so I did not rename **{old}**.", False
                if not owner["enum"]:
                    new = changes["name"] = self._as_identifier(new, state)
                attribute["name"] = new
                owner["attributes"].pop(old.lower(), None)
                owner["values"] = [new if v.lower() == old.lower() else v for v in owner["values"]]
                owner["renamed"][old.lower()] = new
                owner["renamed"].pop(new.lower(), None)
                owner["changed"] = True
            if _text(changes.get("type")):
                attribute.update(type=_text(changes["type"]), type_op=mod)
            if changes.get("defaultValue") is not None:
                attribute.update(default=str(changes["defaultValue"]).strip(), default_op=mod)
            if has:
                owner["attributes"][attribute["name"].lower()] = attribute
            return None

        if action == "modify_method":
            owner = cls(target.get("className"))
            old = self._clean_member_name(_text(target.get("methodName")) or _text(changes.get("name")))
            if owner is not None and old.lower() in owner["methods"]:
                self._remember_method(owner, changes, mod, state, before=owner["methods"].pop(old.lower()))
            return None

        if action == "modify_class":
            new, old = _text(changes.get("name")), _text(target.get("className"))
            existing = cls(old)
            wanted = changes.get("isAbstract")
            if existing is not None and isinstance(wanted, bool) and not existing["enum"]:
                others = [k for k, v in changes.items() if k != "isAbstract" and v not in (None, "", [])]
                if wanted == existing["abstract"] and not others:
                    return f"**{existing['name']}** is {'already' if wanted else 'not'} abstract, so nothing changed.", False, True
                existing["abstract"] = wanted
            if new:
                new = changes["name"] = self._as_identifier(new, state, pascal=True)
                if new.lower() != old.lower() and cls(new) is not None:
                    return f"The diagram already has a class **{cls(new)['name']}**, so I did not rename **{old}** to it.", False
            if existing is None:
                return None
            if isinstance(changes.get("isEnumeration"), bool) and changes["isEnumeration"] != existing["enum"]:
                existing.update(enum=changes["isEnumeration"], changed=True)
            if new:
                classes.pop(old.lower())
                classes[new.lower()] = existing
                existing["name"] = new
                for attribute in (a for c in classes.values() for a in c["attributes"].values()):
                    if attribute["type"].lower() == old.lower():  # the editor renames it too
                        attribute["type"] = new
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
                if _text(target.get("attributeName")):
                    classes[owner]["attributes"].pop(gone_name, None)
                    classes[owner]["values"] = [v for v in classes[owner]["values"] if v.lower() != gone_name]
                    classes[owner]["changed"] = True
                else:
                    classes[owner]["methods"].pop(gone_name, None)
            elif owner and not any(target.get(k) for k in ("constraintName", "relationshipName", "relationshipId", "removeAll")):
                if classes.pop(owner, None) is not None:
                    state["removed"].add(owner)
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
