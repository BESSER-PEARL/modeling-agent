"""
Class Metadata Extraction
-------------------------
Helpers that extract structured class metadata from a ClassDiagram model.
Used by the GUI chart/table generator to bind components to real class and
attribute IDs.
"""

import re
import unicodedata
from typing import Any, Dict, List, Optional

from schemas.class_diagram import clean_max_length, clean_value_range

from .model_context import _clean_attr_name as _clean_attribute_name


_NUMERIC_TYPES = {"int", "float", "double", "decimal", "number", "long", "short"}
_STRING_TYPES = {"str", "string", "text", "char", "varchar"}
# Collected beside Class, as the editor's getClassMetadata does; an Interface is
# left out (its realization links are not associations).
_ABSTRACT_TYPES = {"AbstractClass"}


# As BESSER's generators/structural_utils.py: the words of a name, the last one that makes it a
# password, and the one word that may follow it. The generated API never returns such a field.
# Beyond BESSER's English words, those of the other languages people name a password in, without accents.
_NAME_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+|[^\W\d_a-zA-Z]+")
_PASSWORD_WORD = re.compile(
    r"(?:hashed|encrypted)?(?:password|passwd|pwd|pswd|psw|passphrase|passcode|passwort|kennwort|passwuert|motdepasse|mdp|"
    r"contrasena|contrasenya|contrasinal|pasahitza|parauladepas|clave(?:de)?acceso|clavesecreta|wachtwoord|senha|palavra(?:de)?passe|"
    r"paroladordine|paroladiaccesso|losenord|passord|adgangskode|kodeord|salasana|haslo|heslo|geslo|lozinka|jelszo|sifre|"
    r"slaptazodis|matkhau|katasandi|katalaluan|пароль|парола|лозинка|κωδικοςπροσβασης|συνθηματικο|סיסמה|סיסמא|كلمةالمرور|كلمةالسر|"
    r"密码|密碼|パスワード|비밀번호)(?:hash|digest)?")
# A password only as the whole name: "palabraClave" is a keyword
_PASSWORD_NAMES = {"clave"}
_PASSWORD_TRAILING_WORDS = {
    "confirm", "confirmation", "digest", "hash", "hashed", "new", "old", "bestatigen", "bestatigung", "wiederholen",
    "wiederholung", "neu", "alt", "confirmer", "nouveau", "ancien", "confirmar", "confirmacion", "repetir", "nueva", "actual",
    "bevestigen", "herhalen", "nieuw", "confirmacao", "nova", "atual", "repeat", "again", "current", "repetida", "confirma",
    "confirmacio", "actuel", "conferma", "nuova", "vecchia", "ripeti", "attuale",
}


def is_password_field(name: Any, type_name: Any) -> bool:
    """Whether an attribute holds a password or its hash: BESSER's ``is_password_field``, in more languages."""
    if not isinstance(name, str) or type_name in ("bool", "int", "float"):
        return False
    plain = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFD", name.replace("ł", "l")))
    words = [word.lower() for word in _NAME_WORDS.findall(unicodedata.normalize("NFC", plain))]
    if len(words) > 1 and words[-1].isdigit():  # "password2" is the one typed again
        words = words[:-1]
    if len(words) > 1 and words[-1] in _PASSWORD_TRAILING_WORDS:
        words = words[:-1]
    if words and words[-1] in _PASSWORD_NAMES and set(words[:-1]) <= _PASSWORD_TRAILING_WORDS:
        return True
    # A password can be several words: "mot de passe"
    ends = ["".join(words[-n:]) for n in (1, 2, 3)]
    return bool(words) and words[0] not in ("is", "has") and any(map(_PASSWORD_WORD.fullmatch, ends))


def _value_range_of(source: Dict[str, Any], attr_type: str) -> Dict[str, Any]:
    """``minValue`` / ``maxValue`` of an int or float attribute, only the ones that are set and fit its type."""
    low, high = clean_value_range(attr_type, source.get("minValue"), source.get("maxValue"))
    return {key: bound for key, bound in (("minValue", low), ("maxValue", high)) if bound is not None}


def _max_length_of(source: Dict[str, Any], attr_type: str) -> Dict[str, Any]:
    """``maxLength`` of a str attribute, only when it is set and fits its type."""
    length = clean_max_length(attr_type, source.get("maxLength"))
    return {} if length is None else {"maxLength": length}


def _parse_attribute_type(element: Dict[str, Any]) -> str:
    """Extract the attribute type from an element, handling legacy and new formats."""
    attr_type = element.get("attributeType")
    if isinstance(attr_type, str) and attr_type.strip():
        return attr_type.strip().lower()
    # Legacy format: parse from name like "+age: int"
    name = element.get("name")
    if isinstance(name, str) and ":" in name:
        return name.rsplit(":", 1)[1].strip().lower()
    return "unknown"


def _clean_method_name(raw: str) -> str:
    """Extract a clean method name, stripping visibility prefix and parameters."""
    cleaned = raw.strip()
    # Strip UML visibility prefix (+/-/#/~)
    if cleaned and cleaned[0] in "+-#~":
        cleaned = cleaned[1:].strip()
    # Strip parameters and return type
    if "(" in cleaned:
        cleaned = cleaned[:cleaned.index("(")].strip()
    # Strip trailing return type after colon
    if ":" in cleaned:
        cleaned = cleaned[:cleaned.index(":")].strip()
    return cleaned


def _parse_method_params(raw: str) -> List[str]:
    """Extract parameter names from a method signature like ``+doStuff(x: int, y: str): void``."""
    m = re.search(r"\(([^)]*)\)", raw)
    if not m:
        return []
    params_str = m.group(1).strip()
    if not params_str:
        return []
    names: List[str] = []
    for part in params_str.split(","):
        part = part.strip()
        if ":" in part:
            part = part[:part.index(":")].strip()
        # Strip visibility prefix
        if part and part[0] in "+-#~":
            part = part[1:].strip()
        if part and part.lower() not in ("self", "session"):
            names.append(part)
    return names


def _is_instance_method(raw: str) -> bool:
    """Return True if the raw method signature contains ``self`` or ``session`` as first param."""
    m = re.search(r"\(([^)]*)\)", raw)
    if not m:
        return False
    params_str = m.group(1).strip()
    if not params_str:
        return False
    first_param = params_str.split(",")[0].strip()
    if ":" in first_param:
        first_param = first_param[:first_param.index(":")].strip()
    if first_param and first_param[0] in "+-#~":
        first_param = first_param[1:].strip()
    return first_param.lower() in ("self", "session")


def extract_class_metadata(model: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract structured class metadata from a ClassDiagram model.

    Returns a list of dicts, each with::

        {
            "id": "<class element id>",
            "name": "ClassName",
            "isAbstract": False,  # True for an AbstractClass
            "attributes": [
                {"id": "<attr id>", "name": "attrName", "type": "int", "isNumeric": True, "isString": False},
                ...
            ],
            "methods": [
                {"id": "<method id>", "name": "methodName", "isInstanceMethod": True, "params": ["x", "y"]},
                ...
            ],
            "associationEnds": [
                {"relationshipId": "rid", "targetClassId": "cid", "targetClassName": "Other",
                 "role": "others", "isMany": True,
                 "displayAttributeId": "aid", "displayAttributeName": "name"},
                ...
            ]
        }

    This mirrors the frontend ``getClassMetadata`` / ``getMethodsByClassId`` /
    ``getEndsByClassId`` helpers so the backend handler can produce chart,
    table, and button components bound to real class/attribute/method IDs.
    """
    if not isinstance(model, dict):
        return []
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []

    # First pass: identify all classes (an abstract base too, so a subclass inherits from it)
    classes: Dict[str, Dict[str, Any]] = {}
    for eid, element in elements.items():
        if not isinstance(element, dict):
            continue
        if element.get("type") in {"Class"} | _ABSTRACT_TYPES:
            name = element.get("name")
            if isinstance(name, str) and name.strip():
                classes[eid] = {
                    "id": eid,
                    "name": name.strip(),
                    "isAbstract": element.get("type") in _ABSTRACT_TYPES,
                    "attributes": [],
                    "methods": [],
                    "associationEnds": [],
                }

    # Literals of each enumeration, by its lowercased name
    enum_ids = {
        eid: str(element.get("name", "")).strip().lower()
        for eid, element in elements.items()
        if isinstance(element, dict) and element.get("type") == "Enumeration"
    }
    enum_literals: Dict[str, List[str]] = {name: [] for name in enum_ids.values() if name}
    for element in elements.values():
        if not isinstance(element, dict) or element.get("type") != "ClassAttribute":
            continue
        enum_name = enum_ids.get(element.get("owner"))
        literal = _clean_attribute_name(element["name"]) if isinstance(element.get("name"), str) else ""
        if enum_name and literal:
            enum_literals[enum_name].append(literal)

    # Second pass: attach ClassAttribute elements to their owner class
    for eid, element in elements.items():
        if not isinstance(element, dict):
            continue
        if element.get("type") != "ClassAttribute":
            continue
        owner = element.get("owner")
        if not isinstance(owner, str) or owner not in classes:
            continue
        raw_name = element.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        attr_type = _parse_attribute_type(element)
        clean_name = _clean_attribute_name(raw_name)
        if not clean_name:
            continue
        classes[owner]["attributes"].append({
            "id": eid,
            "name": clean_name,
            "type": attr_type,
            "isNumeric": attr_type in _NUMERIC_TYPES,
            "isString": attr_type in _STRING_TYPES,
            # Which attributes a create form must supply
            "isId": bool(element.get("isId")),
            "isExternalId": bool(element.get("isExternalId")),
            "isOptional": bool(element.get("isOptional")),
            "isDerived": bool(element.get("isDerived")),
            "hasDefault": element.get("defaultValue") not in (None, ""),
            **_value_range_of(element, attr_type),
            **_max_length_of(element, attr_type),
        })
        if enum_literals.get(attr_type):
            classes[owner]["attributes"][-1]["enumLiterals"] = enum_literals[attr_type]

    # Third pass: attach ClassMethod elements to their owner class
    for eid, element in elements.items():
        if not isinstance(element, dict):
            continue
        if element.get("type") != "ClassMethod":
            continue
        owner = element.get("owner")
        if not isinstance(owner, str) or owner not in classes:
            continue
        raw_name = element.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        clean_name = _clean_method_name(raw_name)
        if not clean_name:
            continue
        classes[owner]["methods"].append({
            "id": eid,
            "name": clean_name,
            "isInstanceMethod": _is_instance_method(raw_name),
            "params": _parse_method_params(raw_name),
        })

    # Fourth pass: extract association ends from relationships
    relationships = model.get("relationships")
    if isinstance(relationships, dict):
        for rid, rel in relationships.items():
            if not isinstance(rel, dict):
                continue
            rel_type = rel.get("type", "")
            # Capture inheritance as metadata on the child class
            if rel_type == "ClassInheritance":
                source = rel.get("source")
                target = rel.get("target")
                if isinstance(source, dict) and isinstance(target, dict):
                    child_id = source.get("element")
                    parent_id = target.get("element")
                    if child_id in classes and parent_id in classes:
                        parent_name = classes[parent_id]["name"]
                        if "inheritsFrom" not in classes[child_id]:
                            classes[child_id]["inheritsFrom"] = []
                        classes[child_id]["inheritsFrom"].append(parent_name)
                continue
            _add_association_ends(classes, rid, rel)

    return list(classes.values())


# As the editor's NAVIGABLE_ASSOCIATION_TYPES: other links (OCL, realization) lead to no record.
_ASSOCIATION_TYPES = {"ClassBidirectional", "ClassUnidirectional", "ClassComposition", "ClassAggregation"}


def _add_association_ends(classes: Dict[str, Dict[str, Any]], rid: str, rel: Dict[str, Any]) -> None:
    """Give each class of an association the end it can navigate to, as the
    editor's ``getEndsByClassId`` does. An end without a role is called after
    the class it leads to."""
    source, target = rel.get("source"), rel.get("target")
    kind = rel.get("type")
    if kind not in _ASSOCIATION_TYPES or not isinstance(source, dict) or not isinstance(target, dict):
        return
    to_source = source.get("navigable", kind != "ClassUnidirectional") or kind == "ClassComposition"
    to_target = target.get("navigable", True) or not to_source
    for owner, end, navigable in ((source, target, to_target), (target, source, to_source)):
        owner_cls, end_cls = classes.get(owner.get("element")), classes.get(end.get("element"))
        if not navigable or not owner_cls or not end_cls:
            continue
        role = str(end.get("role") or "").strip() or end_cls["name"]
        # Without roles, both ends of a class linked to itself have the same name
        if any(e["relationshipId"] == rid and e["role"] == role for e in owner_cls["associationEnds"]):
            continue
        shown = _display_attribute(end_cls)
        owner_cls["associationEnds"].append({
            "relationshipId": rid,
            "targetClassId": end_cls["id"],
            "targetClassName": end_cls["name"],
            "role": role,
            "isMany": _is_many(end.get("multiplicity")),
            "isRequired": not str(end.get("multiplicity") or "1").strip().startswith(("0", "*", "n")),
            "displayAttributeId": shown.get("id"),
            "displayAttributeName": shown.get("name"),
        })


def _display_attribute(cls: Dict[str, Any]) -> Dict[str, Any]:
    """The attribute a link to *cls* is shown by."""
    attributes = cls["attributes"]
    return next((a for a in attributes if a.get("isString")), attributes[0] if attributes else {})


def _is_many(multiplicity: Any) -> bool:
    upper = str(multiplicity or "1").split("..")[-1].strip()
    return upper in ("*", "n") or (upper.isdigit() and int(upper) > 1)


def _added_attribute(attr: Any) -> Optional[Dict[str, Any]]:
    """Metadata of an attribute an edit adds, named by its name (see ``added_class_metadata``)."""
    attr_name = str(attr.get("name") or "").strip() if isinstance(attr, dict) else ""
    if not attr_name:
        return None
    attr_type = str(attr.get("type") or "str").strip().lower()
    return {
        "id": attr_name,
        "name": attr_name,
        "type": attr_type,
        "isNumeric": attr_type in _NUMERIC_TYPES,
        "isString": attr_type in _STRING_TYPES,
        "isId": bool(attr.get("isId")),
        "isExternalId": bool(attr.get("isExternalId")),
        "isOptional": bool(attr.get("isOptional")),
        "isDerived": bool(attr.get("isDerived")),
        "hasDefault": attr.get("defaultValue") not in (None, ""),
        **_value_range_of(attr, attr_type),
        **_max_length_of(attr, attr_type),
    }


def apply_class_edits(class_metadata: Optional[List[Dict[str, Any]]], modifications: Any) -> List[Dict[str, Any]]:
    """*class_metadata* as it reads once *modifications* are applied.

    *modifications* are the edits a class-diagram step of this turn sent to
    the editor; the request's copy of the diagram is the one the turn began
    with, so a later step of the same message ("add a phone to Team and show
    it in the Teams table") would not see them. Added, changed and removed
    classes, attributes and links are applied, in order; what an edit does not
    set stays. New elements are named by their name, as
    ``added_class_metadata`` does. Methods are not followed.
    """
    classes = [
        {**cls, "attributes": [dict(a) for a in cls.get("attributes") or []],
         "associationEnds": [dict(e) for e in cls.get("associationEnds") or []],
         **({"inheritsFrom": list(cls["inheritsFrom"])} if cls.get("inheritsFrom") else {})}
        for cls in class_metadata or []
    ]
    enums = {a["type"]: list(a["enumLiterals"]) for cls in classes for a in cls["attributes"] if a.get("enumLiterals")}

    def find(name: Any) -> Optional[Dict[str, Any]]:
        key = str(name or "").strip().lower()
        return next((cls for cls in classes if key and cls["name"].lower() == key), None)

    def attribute(cls: Dict[str, Any], name: Any) -> Optional[Dict[str, Any]]:
        key = str(name or "").strip().lower()
        return next((a for a in cls["attributes"] if key and a["name"].lower() == key), None)

    for mod in modifications if isinstance(modifications, list) else []:
        if not isinstance(mod, dict):
            continue
        action = mod.get("action")
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        owner = find(target.get("className"))
        source, dest = find(target.get("sourceClass")), find(target.get("targetClass"))
        kind = str(changes.get("relationshipType") or "").lower()
        enum = str(changes.get("className") or target.get("className") or "").strip().lower()
        if action == "add_class" and changes.get("isEnumeration"):
            enums[enum] = [str(v["name"]) for v in changes.get("attributes") or [] if isinstance(v, dict) and v.get("name")]
        elif action == "add_attribute" and not owner and enum in enums and changes.get("name"):
            enums[enum].append(str(changes["name"]))
        elif action == "add_class":
            classes += [cls for cls in added_class_metadata([mod]) if not find(cls["name"])]
        elif action == "add_attribute" and owner:
            meta = _added_attribute(changes)
            if meta and not attribute(owner, meta["name"]):
                owner["attributes"].append(meta)
        elif action == "modify_attribute" and owner:
            found = attribute(owner, target.get("attributeName")) or attribute(owner, changes.get("name"))
            if found:
                stated = {k: v for k, v in changes.items() if v is not None}
                merged = _added_attribute({**found, **stated}) or {}
                if "defaultValue" not in stated:
                    merged["hasDefault"] = bool(found.get("hasDefault"))
                merged["id"] = found["id"]
                found.clear()  # a range or a length that no longer holds goes
                found.update(merged)
        elif action == "modify_class" and owner:
            if changes.get("isAbstract") is not None:
                owner["isAbstract"] = bool(changes["isAbstract"])
            old, owner["name"] = owner["name"], str(changes.get("name") or "").strip() or owner["name"]
            for cls in classes:
                for end in cls["associationEnds"]:
                    if end.get("targetClassName") == old:
                        end["targetClassName"] = owner["name"]
                if old in (cls.get("inheritsFrom") or []):
                    cls["inheritsFrom"] = [owner["name"] if n == old else n for n in cls["inheritsFrom"]]
        elif action in ("modify_relationship", "remove_element") and (source and dest or target.get("relationshipId")):
            rid = target.get("relationshipId")
            # Without an id it is a link this batch added.
            ends = [(cls, end) for cls in classes for end in cls["associationEnds"] if (
                end.get("relationshipId") == rid if rid else
                {cls["id"], end.get("targetClassId")} == {source["id"], dest["id"]})]
            if action == "remove_element" or kind == "inheritance":
                for cls, end in ends:
                    cls["associationEnds"].remove(end)
                if not ends and source and dest and dest["name"] in (source.get("inheritsFrom") or []):
                    source["inheritsFrom"].remove(dest["name"])
                if action == "modify_relationship" and source and dest:
                    source["inheritsFrom"] = [*(source.get("inheritsFrom") or []), dest["name"]]
            elif source and dest:
                to_dest = next((e for cls, e in ends if cls is source and e.get("targetClassId") == dest["id"]), {})
                to_source = next((e for cls, e in ends if cls is dest and e is not to_dest), {})
                for end, count in ((to_dest, "targetMultiplicity"), (to_source, "sourceMultiplicity")):
                    if changes.get(count):
                        end["isMany"] = _is_many(changes[count])
                if changes.get("roleName"):
                    to_dest["role"] = str(changes["roleName"]).strip()
        elif action == "remove_element" and owner:
            if target.get("attributeName"):
                owner["attributes"] = [a for a in owner["attributes"] if a is not attribute(owner, target["attributeName"])]
            elif not any(target.get(k) for k in ("methodName", "constraintName", "relationshipName",
                                                 "relationshipId", "sourceClass", "targetClass")):
                classes.remove(owner)
                for cls in classes:
                    cls["associationEnds"] = [e for e in cls["associationEnds"] if e.get("targetClassId") != owner["id"]]
                    if owner["name"] in (cls.get("inheritsFrom") or []):
                        cls["inheritsFrom"].remove(owner["name"])
        elif action == "add_relationship" and source and dest:
            if kind == "inheritance":
                source["inheritsFrom"] = [*(source.get("inheritsFrom") or []), dest["name"]]
            elif kind in ("", "association", "composition", "aggregation"):
                rid = f"added-{source['name']}-{dest['name']}-{len(source['associationEnds'])}"
                # As the editor names the target end: the role, else the relationship's name.
                role = str(changes.get("roleName") or changes.get("name") or "").strip()
                for holder, end, name, count in ((source, dest, role, changes.get("targetMultiplicity")),
                                                 (dest, source, "", changes.get("sourceMultiplicity"))):
                    holder["associationEnds"].append({
                        "relationshipId": rid, "targetClassId": end["id"], "targetClassName": end["name"],
                        "role": name or end["name"], "isMany": _is_many(count),
                    })
    by_id = {cls["id"]: cls for cls in classes}
    for cls in classes:
        for attr in cls["attributes"]:
            if enums.get(attr.get("type")):
                attr["enumLiterals"] = enums[attr["type"]]
        for end in cls["associationEnds"]:
            other = by_id.get(end.get("targetClassId"))
            if other:
                shown = next((a for a in other["attributes"] if a["id"] == end.get("displayAttributeId")), None)
                shown = shown or _display_attribute(other)
                end.update(displayAttributeId=shown.get("id"), displayAttributeName=shown.get("name"))
    return classes


def added_class_metadata(modifications: Any) -> List[Dict[str, Any]]:
    """Metadata, as ``extract_class_metadata`` gives it, of the classes that
    *modifications* (a class-diagram edit) add.

    The editor gives a new class and its attributes ids of its own, so here
    each is named by its name: BESSER binds a ``data-source`` / field by id,
    else by name.
    """
    added: List[Dict[str, Any]] = []
    for mod in modifications if isinstance(modifications, list) else []:
        if not isinstance(mod, dict) or mod.get("action") != "add_class":
            continue
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        name = str(changes.get("className") or target.get("className") or "").strip()
        if not name or changes.get("isEnumeration"):
            continue
        attributes = [meta for meta in map(_added_attribute, changes.get("attributes") or []) if meta]
        added.append({
            "id": name,
            "name": name,
            "isAbstract": bool(changes.get("isAbstract")),
            "attributes": attributes,
            "methods": [],
            "associationEnds": [],
        })
    return added


def format_class_metadata_for_prompt(class_metadata: List[Dict[str, Any]]) -> str:
    """Format extracted class metadata into a compact string for LLM prompts.

    Produces something like::

        Available classes from the Class Diagram:
        - Class "Book" (id: abc123): name (str), pages (int), price (float)
          Methods: getTitle(), calculateDiscount(percent)
          Relationships → authors (many Author)
        - Class "Author" (id: def456): firstName (str), lastName (str), age (int)
    """
    if not class_metadata:
        return ""
    by_name = {c["name"]: c for c in class_metadata}

    def _inherited(cls: Dict[str, Any]) -> List[Dict[str, Any]]:
        out, seen, parents = [], {cls["name"]}, list(cls.get("inheritsFrom") or [])
        while parents:
            parent = by_name.get(parents.pop(0))
            if parent and parent["name"] not in seen:
                seen.add(parent["name"])
                out.extend(parent.get("attributes", []))
                parents.extend(parent.get("inheritsFrom") or [])
        return out

    def _describe(attrs: List[Dict[str, Any]]) -> str:
        return ", ".join(
            f"{a['name']} ({a['type']}: {' | '.join(a['enumLiterals'])})"
            if a.get("enumLiterals") else f"{a['name']} ({a['type']})"
            for a in attrs
        )

    lines = ["Available classes from the Class Diagram:"]
    for cls in class_metadata:
        attrs = cls.get("attributes", [])
        attrs_str = _describe(attrs) if attrs else "no attributes"
        inherited = _inherited(cls)
        if inherited:
            attrs_str += f"; inherited: {_describe(inherited)}"
        inherits = cls.get("inheritsFrom")
        inherit_str = f" extends {', '.join(inherits)}" if inherits else ""
        kind = "Abstract class" if cls.get("isAbstract") else "Class"
        lines.append(f"- {kind} \"{cls['name']}\"{inherit_str} (id: {cls['id']}): {attrs_str}")

        methods = cls.get("methods", [])
        if methods:
            method_parts = [f"{m['name']}()" for m in methods]
            lines.append(f"  Methods: {', '.join(method_parts)}")

        ends = cls.get("associationEnds", [])
        if ends:
            described = [
                f"{e.get('role') or e['targetClassName']} ({'many ' if e.get('isMany') else ''}{e['targetClassName']})"
                for e in ends
            ]
            lines.append(f"  Relationships → {', '.join(described)}")

    return "\n".join(lines)
