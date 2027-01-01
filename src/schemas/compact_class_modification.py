"""Compact structured-output schema for class-diagram edits.

Under strict structured outputs every key of :class:`ClassModificationResponse`
is written, so one ``add_attribute`` is mostly ``null``. Here an edit lists only
the fields it sets, as ``{field, value}`` pairs, and the members of a new class
are the strings of ``compact_class_diagram``. :func:`expand_compact_modifications`
converts the answer into the canonical models, whose validators then run.

The parameters of add_method / modify_method come from one method string in
``methods``: 'f()' means no parameters, an empty ``methods`` leaves them as they
are. A list of parameters could not tell these two apart.

Not expressible: ``code`` / ``implementationType`` on a method of a class added
in the same edit (add_method carries them).
"""

from __future__ import annotations

import re
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from schemas.class_diagram import (
    AttributeSpec,
    ClassModification,
    ClassModificationChanges,
    ClassModificationResponse,
)
from schemas.compact_class_diagram import _VISIBILITY, _parse_attribute, _parse_method


class CompactTargetField(BaseModel):
    field: Literal[
        "className", "attributeName", "methodName", "constraintName",
        "relationshipName", "sourceClass", "targetClass", "removeAll",
    ]
    value: str


class CompactChangeField(BaseModel):
    field: Literal[
        "name", "type", "visibility", "returnType", "relationshipType",
        "sourceMultiplicity", "targetMultiplicity", "roleName", "sourceRole", "className",
        "isDerived", "defaultValue", "isOptional", "isId", "isExternalId",
        "minValue", "maxValue", "maxLength", "precision", "scale", "isAbstract", "implementationType",
        "code", "isEnumeration", "constraint", "text",
    ]
    value: str


class CompactClassModification(BaseModel):
    action: Literal[
        "add_class", "modify_class",
        "add_attribute", "modify_attribute",
        "add_method", "modify_method",
        "add_relationship", "modify_relationship",
        "remove_element",
        "extract_class", "split_class", "merge_classes",
        "promote_attribute", "add_enum",
        "add_ocl_constraint",
    ] = Field(description=(
        "add_class only for a class that does not exist yet; add_relationship links two classes (for a "
        "Composition or Aggregation sourceClass is the PART, for an Inheritance the SUBCLASS); remove_element "
        "with className alone deletes the class."))
    target: List[CompactTargetField] = Field(default_factory=list, description=(
        "The EXISTING element to act on, names copied exactly from the current model; [] for add_class. "
        "relationshipName is the current name, or the kind when it has none. removeAll 'true' only to remove "
        "EVERY relationship between two classes, or of className."))
    changes: List[CompactChangeField] = Field(default_factory=list, description=(
        "The fields to set; [] for remove_element. name: name of a new member, or the new name in a rename; "
        "className: name of a new class; roleName / sourceRole: new name of the relationship end at targetClass / "
        "at sourceClass. "
        "relationshipType: Association, Inheritance, Composition, Aggregation, Realization or Dependency. "
        "sourceMultiplicity / targetMultiplicity: how many objects of that end's class ONE object of the other "
        "end has (1, 0..1, 0..*, 1..*); give both for a new relationship. "
        "visibility: public, private, protected or package. "
        "implementationType: none, code, bal, state_machine or quantum_circuit."))
    attributes: List[str] = Field(default_factory=list, description=(
        "Only for add_class, add_enum, extract_class, split_class and promote_attribute: one 'name: type' string "
        "per attribute; bare names for the literals of an enumeration or the attributes to move."))
    methods: List[str] = Field(default_factory=list, description=(
        "'name(param: type, ...) -> returnType' strings: every method of an add_class; for add_method / "
        "modify_method ONE string, whose parameters replace the current ones ([] leaves them)."))


class CompactClassModificationResponse(BaseModel):
    """Compact list of edits, expanded via expand_compact_modifications."""
    modifications: List[CompactClassModification] = Field(min_length=1)


def _set_fields(pairs) -> dict:
    """The fields the pairs set, the last pair of a field winning.

    'null' and an empty text leave a field as it is; an empty defaultValue clears the default.
    """
    fields = {pair.field: pair.value for pair in pairs}
    return {k: v for k, v in fields.items() if v.strip() != "null" and (v.strip() or k == "defaultValue")}


def _expand(op: CompactClassModification, target: dict, changes: dict) -> ClassModification:
    """The canonical form of one edit; raises ValueError when it has none."""
    given = dict(changes)
    methods = [m.strip() for m in op.methods if m.strip()]
    if op.action in ("add_method", "modify_method") and methods:
        if len(methods) > 1 or "(" not in methods[0]:
            raise ValueError("methods takes one 'name(param: type, ...) -> returnType' string for this action")
        method = _parse_method(methods[0])
        given["parameters"] = method.parameters
        # What the string states besides the parameters counts when no field sets it.
        if method.name != target.get("methodName"):
            given.setdefault("name", method.name)
        if "->" in methods[0]:
            given.setdefault("returnType", method.returnType)
        if methods[0][0] in _VISIBILITY:
            given.setdefault("visibility", method.visibility)
    elif methods:
        given["methods"] = [_parse_method(m) for m in methods]

    attributes = [a for a in op.attributes if a.strip()]
    if attributes and op.action in ("add_attribute", "modify_attribute"):
        raise ValueError("attributes is not for this action, set name, type and the rest in changes")
    if attributes:
        is_enum = op.action == "add_enum" or changes.get("isEnumeration", "").lower() == "true"
        # A value is taken whole: +1, 16:9 and C# have no visibility, type or default. Only the type
        # a model sometimes writes behind one ("CLOSED: str") goes.
        given["attributes"] = [
            AttributeSpec(name=re.sub(r"(?<=\S):\s+str(ing)?$", "", a.strip())[:50]) if is_enum else _parse_attribute(a, False) for a in attributes]

    # An edit that sets nothing keeps an empty changes object: the handler reports it.
    no_changes = op.action == "remove_element" and not given
    return ClassModification(
        action=op.action, target=target,
        changes=None if no_changes else ClassModificationChanges(**given),
    )


def _reason(error: ValueError) -> str:
    if not isinstance(error, ValidationError):
        return str(error)
    return "; ".join(
        (f"{e['loc'][-1]} {str(e['input'])[:80]!r}: " if e["loc"] else "") + e["msg"].removeprefix("Value error, ")
        for e in error.errors()
    )


def expand_compact_modifications(
    compact: CompactClassModificationResponse,
) -> Tuple[Optional[ClassModificationResponse], List[str]]:
    """The canonical edits, and one sentence per edit that was left out because it has no canonical form.

    The response is None when no edit is left.
    """
    modifications: List[ClassModification] = []
    problems: List[str] = []
    for number, op in enumerate(compact.modifications, 1):
        target, changes = _set_fields(op.target), _set_fields(op.changes)
        try:
            modifications.append(_expand(op, target, changes))
        except ValueError as error:
            names = [*target.values(), changes.get("className"), changes.get("name")]
            label = " ".join([op.action, ", ".join(n for n in names if n)]).strip()
            problems.append(f"Modification {number} ({label}) was left out: {_reason(error)}.")
    return (ClassModificationResponse(modifications=modifications) if modifications else None), problems
