"""
Model Context Summaries
-----------------------
Functions that produce human-readable summaries of diagram models for LLM
prompts.  Both compact (one-line counts) and detailed (structural content)
variants live here so every handler and the workspace-context builder can
share the same logic.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from schemas.class_diagram import clean_value_range, digits_problem, is_text_type

from .whole_part import whole_part_kind

# v3 class-like element types (abstract / interface / enum are stereotyped
# classes in v4 and come back as their own v3 types).
CLASS_ELEMENT_TYPES = frozenset({"Class", "AbstractClass", "Interface", "Enumeration"})
# Object boxes: v3 wire form is "ObjectName"; "Object" is the legacy spelling.
OBJECT_ELEMENT_TYPES = frozenset({"ObjectName", "Object"})

# ---------------------------------------------------------------------------
# Compact (one-line) model summary
# ---------------------------------------------------------------------------


def compact_model_summary(model_data: Any, diagram_type: str) -> str:
    """Return a one-line human-readable summary of a diagram model."""
    if not isinstance(model_data, dict):
        return f"{diagram_type}: no structured model available."

    if diagram_type == "AgentDiagram":
        # Agent intents/components may live in ``components`` (new format),
        # ``elements`` or ``agentComponents``; count states + components across all.
        agent_elements = agent_model_elements(model_data)
        relationships = model_data.get("relationships")
        if agent_elements or isinstance(relationships, dict):
            counted = [
                el for el in agent_elements.values()
                if isinstance(el, dict) and el.get("type") in _AGENT_COUNTED_TYPES
            ]
            rel_count = len(relationships) if isinstance(relationships, dict) else 0
            return (
                f"{diagram_type}: {len(counted)} element(s), "
                f"{rel_count} relationship(s)."
            )

    if diagram_type in {"ClassDiagram", "ObjectDiagram", "StateMachineDiagram", "BPMN", "ComponentDiagram", "DeploymentDiagram"}:
        elements = model_data.get("elements")
        relationships = model_data.get("relationships")
        if isinstance(elements, dict) and isinstance(relationships, dict):
            if diagram_type == "ClassDiagram":
                # Count actual classes (not attributes/methods) for a clearer summary
                class_names = [
                    el.get("name") for el in elements.values()
                    if isinstance(el, dict) and el.get("type") in CLASS_ELEMENT_TYPES
                    and isinstance(el.get("name"), str) and el["name"].strip()
                ]
                class_count = len(class_names)
                if class_count > 0:
                    preview = ", ".join(class_names[:6])
                    extra = f" (+{class_count - 6} more)" if class_count > 6 else ""
                    return (
                        f"{diagram_type}: {class_count} class(es): "
                        f"{preview}{extra} and "
                        f"{len(relationships)} relationship(s)."
                    )
            elif diagram_type == "StateMachineDiagram":
                # Count actual states only — exclude the StateInitialNode
                # pseudostate and per-state StateBody/StateFallbackBody/
                # StateCodeBlock sub-elements.
                state_names = [
                    el.get("name") for el in elements.values()
                    if isinstance(el, dict) and el.get("type") == "State"
                    and isinstance(el.get("name"), str) and el["name"].strip()
                ]
                state_count = len(state_names)
                if state_count > 0:
                    preview = ", ".join(state_names[:6])
                    extra = f" (+{state_count - 6} more)" if state_count > 6 else ""
                    return (
                        f"{diagram_type}: {state_count} state(s): "
                        f"{preview}{extra} and "
                        f"{len(relationships)} transition(s)."
                    )
            elif diagram_type == "ObjectDiagram":
                # Count actual objects only — exclude attribute sub-elements.
                object_names = [
                    el.get("name") for el in elements.values()
                    if isinstance(el, dict) and el.get("type") in OBJECT_ELEMENT_TYPES
                    and isinstance(el.get("name"), str) and el["name"].strip()
                ]
                object_count = len(object_names)
                if object_count > 0:
                    preview = ", ".join(object_names[:6])
                    extra = f" (+{object_count - 6} more)" if object_count > 6 else ""
                    return f"{diagram_type}: {object_count} object(s): {preview}{extra}."
            return (
                f"{diagram_type}: {len(elements)} element(s), "
                f"{len(relationships)} relationship(s)."
            )

    if diagram_type == "UserDiagram":
        elements = model_data.get("elements")
        relationships = model_data.get("relationships")
        if isinstance(elements, dict):
            box_names = [
                el.get("className") or el.get("name")
                for el in elements.values()
                if isinstance(el, dict) and el.get("type") == "UserModelName"
            ]
            rel_count = len(relationships) if isinstance(relationships, dict) else 0
            preview = ", ".join(n for n in box_names[:6] if n)
            extra = f" (+{len(box_names) - 6} more)" if len(box_names) > 6 else ""
            return (
                f"{diagram_type}: {len(box_names)} profile box(es)"
                + (f": {preview}{extra}" if preview else "")
                + f" and {rel_count} link(s)."
            )

    if diagram_type == "GUINoCodeDiagram":
        pages = model_data.get("pages")
        if isinstance(pages, list):
            return f"{diagram_type}: {len(pages)} page(s)."

    if diagram_type == "QuantumCircuitDiagram":
        cols = model_data.get("cols")
        if isinstance(cols, list):
            return f"{diagram_type}: {len(cols)} circuit column(s)."

    return f"{diagram_type}: model metadata available."


# ---------------------------------------------------------------------------
# Private per-diagram-type summarisers
# ---------------------------------------------------------------------------


def _clean_attr_name(raw: str) -> str:
    """Strip visibility prefix (+/-/#/~) and type suffix from an attribute name."""
    name = raw.strip()
    if name and name[0] in "+-#~":
        name = name[1:].strip()
    if ":" in name:
        name = name.split(":", 1)[0].strip()
    return name


def enum_value_name(raw: Any) -> str:
    """A value of an enumeration as it is stored: the signs of +1 and 16:9 are part of it. Only
    the row of an older diagram, ``+ LOW: str``, has a visibility and a type to cut off."""
    text = raw.strip() if isinstance(raw, str) else ""
    row = re.match(r"\+\s+([^:]+)", text)
    return row.group(1).strip() if row else text


# Edges in a class diagram that are not associations between classes.
_NON_ASSOCIATION_LINKS = frozenset({"ClassOCLLink", "ClassLinkRel", "Link"})
_GENERALIZATION_TYPES = {"ClassInheritance", "ClassGeneralization", "ClassRealization"}
_RELATIONSHIP_KINDS = {
    "ClassComposition": "composition", "ClassAggregation": "aggregation",
    "ClassBidirectional": "association", "ClassUnidirectional": "directed association",
    "ClassDependency": "dependency", "ClassAssociation": "association",
}
# The header of one OCL block, as BESSER's ocl_parser._HEADER_RE reads it:
# ``context Class[::op(params)] inv|pre|post [name]:``.
OCL_HEADER_RE = re.compile(
    r"\bcontext\s+(?P<cls>\w+)(?:::(?P<op>\w+)\s*\([^)]*\))?"
    r"\s+(?P<kw>inv|pre|post)\b(?:\s+(?P<name>\w+))?\s*:",
    re.IGNORECASE,
)


def ocl_constraint_blocks(model: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every OCL constraint of a class diagram, one entry per ``context`` block.

    One ``ClassOCLConstraint`` box may hold several blocks (the generator puts
    all invariants of a class in one box). ``label`` is how a block is named in
    a ``remove_element`` (``target.constraintName``): its own name, else
    ``Class::op pre`` / ``Class inv``. The editor's ClassDiagramModifier
    labels blocks the same way.
    """
    elements = model.get("elements") if isinstance(model, dict) else None
    if not isinstance(elements, dict):
        return []
    blocks: List[Dict[str, str]] = []
    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "ClassOCLConstraint":
            continue
        text = el.get("constraint")
        if not isinstance(text, str):
            continue
        headers = list(OCL_HEADER_RE.finditer(text))
        for i, m in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            owner = f"{m.group('cls')}::{m.group('op')}" if m.group("op") else m.group("cls")
            blocks.append({
                "label": m.group("name") or f"{owner} {m.group('kw').lower()}",
                "context": m.group("cls"),
                "text": " ".join(text[m.start():end].split()),
                "element_id": eid,
            })
    return blocks


def attribute_type_text(attribute: Dict[str, Any], attr_type: str) -> str:
    """``str(50)`` for a str attribute with a maximum length, ``float(10,2)`` for a float one with
    precision and scale, else the type as it is.

    The same notation the compact class schema reads, so the model the LLM reads
    and the spec it answers with agree.
    """
    length = attribute.get("maxLength")
    if (is_text_type(attr_type) and isinstance(length, int) and not isinstance(length, bool)
            and length >= 1):
        return f"{attr_type}({length})"
    precision, scale = attribute.get("precision"), attribute.get("scale")
    if precision is not None and digits_problem(attr_type, precision, scale) is None:
        return f"{attr_type}({precision})" if scale is None else f"{attr_type}({precision},{scale})"
    return attr_type


def value_range_suffix(attribute: Dict[str, Any]) -> str:
    """`` [0..130]`` (``[18..]`` / ``[..100]`` with one bound) for an int / float attribute with a range.

    The same notation the compact class schema writes, so the model the LLM reads
    and the spec it answers with agree. Empty without a bound, and for any other type.
    """
    low, high = clean_value_range(
        attribute.get("attributeType"), attribute.get("minValue"), attribute.get("maxValue"))
    if low is None and high is None:
        return ""
    return f" [{'' if low is None else low}..{'' if high is None else high}]"


_VISIBILITY_MARKS = {"private": "- ", "protected": "# ", "package": "~ "}


def attribute_marks(attribute: Dict[str, Any]) -> tuple:
    """``(prefix, suffix)`` for what an attribute carries besides its type, in
    the notation the compact class schema reads: '/' derived, '- ' private,
    '?' optional, '!' identifier, ' {id}' primary key, ' = value' default.
    Empty for a plain public attribute, so most lines read as before. Without
    them the edit call could not see what it is asked to change back."""
    prefix = _VISIBILITY_MARKS.get(attribute.get("visibility"), "") + ("/" if attribute.get("isDerived") is True else "")
    suffix = ("?" if attribute.get("isOptional") is True else "") + ("!" if attribute.get("isExternalId") is True else "")
    if attribute.get("isId") is True:
        suffix += " {id}"
    default = attribute.get("defaultValue")
    if default is not None and str(default).strip():
        suffix += f" = {str(default).strip()}"
    return prefix, suffix


def _role(end: Dict[str, Any]) -> str:
    role = end.get("role")
    return role.strip() if isinstance(role, str) else ""


def _more(items: List[Any], cap: Optional[int]) -> str:
    """`` (+N more)`` when *cap* (None: no cap) leaves items out."""
    return f" (+{len(items) - cap} more)" if cap is not None and len(items) > cap else ""


def _summarize_class_diagram(
    model: Dict[str, Any], *, max_classes: Optional[int] = 20, max_attrs: Optional[int] = 10,
) -> List[str]:
    """Summarize a ClassDiagram model: classes, attributes, methods, relationships.
    ``None`` for a cap lists every class or member."""
    elements = model.get("elements")
    relationships = model.get("relationships")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []

    # Collect classes (incl. abstract classes, interfaces and enumerations)
    class_data: Dict[str, Dict[str, Any]] = {}  # id -> {name, kind, attrs, methods}
    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") not in CLASS_ELEMENT_TYPES:
            continue
        name = el.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        class_data[eid] = {
            "name": name.strip(), "kind": el.get("type"), "attrs": [], "methods": [],
        }

    # Attach attributes and methods
    for eid, el in elements.items():
        if not isinstance(el, dict):
            continue
        owner = el.get("owner")
        if not isinstance(owner, str) or owner not in class_data:
            continue
        el_type = el.get("type")
        raw_name = el.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        if el_type == "ClassAttribute" and class_data[owner]["kind"] == "Enumeration":
            class_data[owner]["attrs"].append(enum_value_name(raw_name))
        elif el_type == "ClassAttribute":
            attr_type = el.get("attributeType", "")
            clean = _clean_attr_name(raw_name)
            if not attr_type and ":" in raw_name:
                attr_type = raw_name.rsplit(":", 1)[1].strip()
            type_str = f": {attribute_type_text(el, attr_type)}" if attr_type else ""
            prefix, suffix = attribute_marks(el)
            class_data[owner]["attrs"].append(f"{prefix}{clean}{type_str}{value_range_suffix(el)}{suffix}")
        elif el_type == "ClassMethod":
            # The whole signature without the visibility mark: cutting at the first
            # colon turned "cancel(reason: str): bool" into "cancel(reason".
            signature = raw_name.strip().lstrip("+-#~").strip()
            class_data[owner]["methods"].append(signature if "(" in signature else _clean_attr_name(raw_name))

    # Explicit class COUNT header first — so factual queries ("how many
    # classes?") are answered from a stated number, and relationships are
    # never miscounted as classes. Enumerations are listed separately.
    _KIND_TAG = {"AbstractClass": " (abstract)", "Interface": " (interface)"}
    enum_items = [(cid, cd) for cid, cd in class_data.items() if cd["kind"] == "Enumeration"]
    class_items = [(cid, cd) for cid, cd in class_data.items() if cd["kind"] != "Enumeration"]
    names_preview = ", ".join(cd["name"] for _, cd in class_items[:max_classes]) + _more(class_items, max_classes)
    lines.append(f"Classes ({len(class_items)}): {names_preview}")
    for cid, cd in class_items[:max_classes]:
        parts = [f"  - {cd['name']}{_KIND_TAG.get(cd['kind'], '')}"]
        if cd["attrs"]:
            attrs_str = ", ".join(cd["attrs"][:max_attrs]) + _more(cd["attrs"], max_attrs)
            parts.append(f"attributes: {attrs_str}")
        if cd["methods"]:
            parts.append(f"methods: {', '.join(cd['methods'][:max_attrs])}{_more(cd['methods'], max_attrs)}")
        lines.append(" | ".join(parts))
    if enum_items:
        enums = ", ".join(
            f"{cd['name']} {{{', '.join(cd['attrs'])}}}" if cd["attrs"] else cd["name"]
            for _, cd in enum_items[:max_classes]
        ) + _more(enum_items, max_classes)
        lines.append(f"Enumerations ({len(enum_items)}): {enums}")
    names = {eid: cd["name"] for eid, cd in class_data.items()}

    # Relationships — separate generalizations (inheritance) from associations
    # so "is X a subclass of Y?" is answerable and the two are never conflated.
    gens: List[str] = []
    assocs: List[str] = []
    # An association class hangs on its association by a ClassLinkRel edge.
    link_classes: Dict[str, str] = {}
    for rel in relationships.values() if isinstance(relationships, dict) else ():
        if isinstance(rel, dict) and rel.get("type") == "ClassLinkRel":
            ends = [(rel.get(end) or {}).get("element") for end in ("source", "target")]
            for end, other in (ends, ends[::-1]):
                if end in relationships and other in names:
                    link_classes[end] = names[other]
    if isinstance(relationships, dict):
        for rid, rel in relationships.items():
            if not isinstance(rel, dict) or rel.get("type") in _NON_ASSOCIATION_LINKS:
                continue
            source = rel.get("source")
            target = rel.get("target")
            if not isinstance(source, dict) or not isinstance(target, dict):
                continue
            src_name = names.get(source.get("element", ""), source.get("element", ""))
            tgt_name = names.get(target.get("element", ""), target.get("element", ""))
            rtype = rel.get("type", "ClassBidirectional")
            if rtype in _GENERALIZATION_TYPES:
                # Apollon inheritance arrow points child -> parent.
                gens.append(f"{src_name} extends {tgt_name}")
            else:
                label = relationship_kind(rel)
                # Point a directed association of the v4 editor at its navigable end.
                if label == "directed association" and rtype != "ClassUnidirectional" and source.get("navigable") is True:
                    source, target = target, source
                    src_name, tgt_name = tgt_name, src_name
                if whole_part_kind(rtype):
                    # The editor draws the diamond at the TARGET end, which is
                    # the whole (BESSER-PEARL/BESSER#746). Say so in words: a
                    # bare "Brand -> BrandURL (composition)" was read as Brand
                    # owning BrandURL whatever the drawing showed.
                    label = (f"{label}: {tgt_name} is the whole, {src_name} its part, "
                             f"diamond at {tgt_name}")
                # One multiplicity per END, each tagged with its class: the old
                # "[1..0..*]" read as a single range.
                # The role of an end follows its multiplicity: "Order 0..* role orders".
                ends = [
                    " ".join(part for part in (n, m, f"role {role}" if role else "") if part)
                    for n, m, role in ((src_name, source.get("multiplicity", ""), _role(source)),
                                       (tgt_name, target.get("multiplicity", ""), _role(target)))
                    if m or role
                ]
                mult = f" [{', '.join(ends)}]" if ends else ""
                rel_name = rel.get("name", "")
                name_str = f' "{rel_name}"' if rel_name else ""
                linked = f" with association class {link_classes[rid]}" if rid in link_classes else ""
                assocs.append(f"{src_name} -> {tgt_name} ({label}){mult}{name_str}{linked}")
    if gens:
        lines.append(f"Generalizations ({len(gens)}): " + "; ".join(gens[:_SECTION_CAP]))
    if assocs:
        more = f" (+{len(assocs) - _SECTION_CAP} more)" if len(assocs) > _SECTION_CAP else ""
        lines.append(f"Relationships ({len(assocs)}): " + "; ".join(assocs[:_SECTION_CAP]) + more)

    constraints = ocl_constraint_blocks(model)
    if constraints:
        lines.append(f"OCL constraints ({len(constraints)}):")
        for con in constraints[:30]:
            text = con["text"] if len(con["text"]) <= 160 else con["text"][:157] + "..."
            lines.append(f"  - {con['label']}: {text}")
        if len(constraints) > 30:
            lines.append(f"  (+{len(constraints) - 30} more)")

    return lines


# Lines per section (elements, relationships) of a summary: an edit prompt must
# see every relationship of a mid-size model to change one.
_SECTION_CAP = 100


def _capped(lines: List[str], noun: str) -> List[str]:
    """*lines* cut at ``_SECTION_CAP``, with a count of the lines cut."""
    if len(lines) <= _SECTION_CAP:
        return lines
    return lines[:_SECTION_CAP] + [f"  …and {len(lines) - _SECTION_CAP} more {noun}"]


def relationship_kind(rel: Dict[str, Any]) -> str:
    """What a user calls a class-diagram relationship of this type; "" for a line that is none (an OCL link)."""
    kind = rel.get("type")
    if kind in _NON_ASSOCIATION_LINKS:
        return ""
    if kind in _GENERALIZATION_TYPES:
        return "inheritance"
    label = _RELATIONSHIP_KINDS.get(kind, "association")
    # The v4 editor sends a directed association as ClassBidirectional with one end not navigable.
    ends = [rel.get(end) if isinstance(rel.get(end), dict) else {} for end in ("source", "target")]
    if label == "association" and {end.get("navigable") for end in ends} == {True, False}:
        return "directed association"
    return label


def _summarize_state_machine(model: Dict[str, Any], *, max_items: int = _SECTION_CAP) -> List[str]:
    """Summarize a StateMachineDiagram model: real states, bodies, transitions.

    Only genuine ``State`` elements are counted/listed as states — the editor
    also creates a ``StateInitialNode`` pseudostate plus per-state
    ``StateBody``/``StateFallbackBody``/``StateCodeBlock`` sub-elements, none
    of which are states themselves (mirrors how the class-diagram summary
    excludes attributes/methods from the class count).
    """
    elements = model.get("elements")
    relationships = model.get("relationships")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    element_names: Dict[str, str] = {}  # id -> name (any element, for transition lookups)
    state_data: Dict[str, Dict[str, Any]] = {}  # id -> {name, bodies, fallbacks, entry, exit, do}
    initial_count = 0
    final_count = 0

    for eid, el in elements.items():
        if not isinstance(el, dict):
            continue
        el_type = el.get("type")
        name = el.get("name") or ""
        if el_type == "State":
            if not name.strip():
                continue
            element_names[eid] = name.strip()
            state_data[eid] = {
                "name": name.strip(), "bodies": [], "fallbacks": [],
                "entry": el.get("entryAction", "") or "",
                "exit": el.get("exitAction", "") or "",
                "do": el.get("doActivity", "") or "",
            }
        elif el_type == "StateInitialNode":
            initial_count += 1
            element_names[eid] = name or "(initial)"
        elif el_type == "StateFinalNode":
            final_count += 1
            element_names[eid] = name or "(final)"

    # Attach per-state body/fallback function names (owner-based, mirrors
    # how the class-diagram summary attaches attributes/methods to classes).
    for el in elements.values():
        if not isinstance(el, dict):
            continue
        owner = el.get("owner")
        if not isinstance(owner, str) or owner not in state_data:
            continue
        el_type = el.get("type")
        body_name = el.get("name")
        if not isinstance(body_name, str) or not body_name.strip():
            continue
        if el_type == "StateBody":
            state_data[owner]["bodies"].append(body_name.strip())
        elif el_type == "StateFallbackBody":
            state_data[owner]["fallbacks"].append(body_name.strip())

    # Explicit state COUNT header first — so factual queries ("how many
    # states?") are answered from a stated number instead of the LLM
    # counting listed lines (which would include the StateInitialNode
    # pseudostate as an extra "state").
    state_items = list(state_data.items())
    names_preview = ", ".join(sd["name"] for _, sd in state_items[:max_items])
    if len(state_items) > max_items:
        names_preview += f" (+{len(state_items) - max_items} more)"
    lines.append(f"States ({len(state_items)}): {names_preview}")
    for _, sd in state_items[:max_items]:
        parts = [f"  - {sd['name']}"]
        if sd["bodies"]:
            parts.append(f"body: {', '.join(sd['bodies'])}")
        if sd["fallbacks"]:
            parts.append(f"fallback: {', '.join(sd['fallbacks'])}")
        if sd["entry"]:
            parts.append(f"entry={sd['entry']}")
        if sd["exit"]:
            parts.append(f"exit={sd['exit']}")
        if sd["do"]:
            parts.append(f"do={sd['do']}")
        lines.append(" | ".join(parts))

    if initial_count or final_count:
        bits = []
        if initial_count:
            bits.append(f"{initial_count} initial pseudostate(s)")
        if final_count:
            bits.append(f"{final_count} final pseudostate(s)")
        lines.append("Pseudostates (not counted as states): " + ", ".join(bits))

    # Transitions
    transitions: List[str] = []
    if isinstance(relationships, dict):
        for rel in relationships.values():
            if not isinstance(rel, dict):
                continue
            source = rel.get("source")
            target = rel.get("target")
            if not isinstance(source, dict) or not isinstance(target, dict):
                continue
            src_id = source.get("element", "")
            tgt_id = target.get("element", "")
            src_name = element_names.get(src_id, elements.get(src_id, {}).get("name", src_id))
            tgt_name = element_names.get(tgt_id, elements.get(tgt_id, {}).get("name", tgt_id))
            trigger = rel.get("name", "") or rel.get("trigger", "")
            guard = rel.get("guard", "")
            effect = rel.get("effect", "")
            parts = [f"Transition: {src_name} -> {tgt_name}"]
            detail_parts: List[str] = []
            if trigger:
                detail_parts.append(trigger)
            if guard:
                detail_parts.append(f"[{guard}]")
            if effect:
                detail_parts.append(f"/{effect}")
            if detail_parts:
                parts[0] += f" {' '.join(detail_parts)}"
            transitions.append(parts[0])

    if transitions:
        lines.append(f"Transitions ({len(transitions)}):")
        lines.extend(_capped(transitions, "transition(s)"))
    return lines


def _summarize_object_diagram(model: Dict[str, Any], *, max_objects: int = 15) -> List[str]:
    """Summarize an ObjectDiagram model: objects with attribute values."""
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    for el in elements.values():
        if not isinstance(el, dict) or el.get("type") not in OBJECT_ELEMENT_TYPES:
            continue
        name = el.get("name", "Unnamed")
        class_name = el.get("className", "")
        class_part = f": {class_name}" if class_name else ""
        attrs: List[str] = []
        for attr_id in el.get("attributes", []) or []:
            attr = elements.get(attr_id)
            if not isinstance(attr, dict):
                continue
            attr_name = attr.get("name", "")
            attr_value = attr.get("value", "")
            if attr_name:
                attrs.append(f"{attr_name}={attr_value}" if attr_value else attr_name)
        summary = f"Object {name}{class_part}"
        if attrs:
            attr_list = attrs[:8]
            if len(attrs) > 8:
                attr_list.append(f"…+{len(attrs) - 8} more")
            summary += f" | attributes: {', '.join(attr_list)}"
        lines.append(summary)

    if len(lines) > max_objects:
        overflow = len(lines) - max_objects
        lines = lines[:max_objects]
        lines.append(f"  …and {overflow} more object(s)")
    return lines + _named_links(model)


def _summarize_user_profile(model: Dict[str, Any], *, max_boxes: int = 15) -> List[str]:
    """Summarize a UserDiagram model: profile boxes with their criteria rows.

    Each box is a ``UserModelName`` element; its ``UserModelAttribute`` children
    already embed the operator+value in their ``name`` (e.g. ``age < 18``).
    """
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    for el in elements.values():
        if not isinstance(el, dict) or el.get("type") != "UserModelName":
            continue
        class_name = el.get("className") or el.get("name", "Profile")
        instance = el.get("name", "")
        instance_part = f" ({instance})" if instance and instance != class_name else ""
        criteria: List[str] = []
        for attr_id in el.get("attributes", []) or []:
            attr = elements.get(attr_id)
            if isinstance(attr, dict) and attr.get("name"):
                criteria.append(str(attr["name"]).strip())
        summary = f"Box {class_name}{instance_part}"
        if criteria:
            shown = criteria[:8]
            if len(criteria) > 8:
                shown.append(f"…+{len(criteria) - 8} more")
            summary += f" | criteria: {', '.join(shown)}"
        lines.append(summary)

    if len(lines) > max_boxes:
        overflow = len(lines) - max_boxes
        lines = lines[:max_boxes]
        lines.append(f"  …and {overflow} more box(es)")
    return lines + _named_links(model)


def _named_links(model: Dict[str, Any]) -> List[str]:
    """The links between the objects of a model, with the name a removal needs."""
    elements, relationships = model.get("elements") or {}, model.get("relationships")
    links: List[str] = []
    for rel in relationships.values() if isinstance(relationships, dict) else ():
        ends = [rel.get(end) if isinstance(rel, dict) else None for end in ("source", "target")]
        boxes = [elements.get(end.get("element")) if isinstance(end, dict) else None for end in ends]
        if all(isinstance(box, dict) for box in boxes):
            name = f' "{rel["name"]}"' if rel.get("name") else ""
            links.append(f"Link: {boxes[0].get('name')} -> {boxes[1].get('name')}{name}")
    return _capped(links, "link(s)")


def _summarize_gui_model(model: Dict[str, Any]) -> List[str]:
    """Summarize a GUINoCodeDiagram model: pages and section types."""
    pages = model.get("pages")
    if not isinstance(pages, list):
        return []

    lines: List[str] = []
    for page in pages[:10]:
        if not isinstance(page, dict):
            continue
        page_name = page.get("name", "Unnamed")
        section_count = 0
        frames = page.get("frames")
        if isinstance(frames, list) and frames:
            comp = frames[0].get("component") if isinstance(frames[0], dict) else None
            if isinstance(comp, dict):
                components = comp.get("components")
                if isinstance(components, list):
                    section_count = len(components)
        lines.append(f"Page {page_name} ({section_count} section(s))")

    if len(pages) > 10:
        lines.append(f"  …and {len(pages) - 10} more page(s)")
    return lines


# Agent component element types (LLMs, intents, RAG DBs, tools, ...).  In the
# editor's new format they live in ``model["components"]``; older projects keep
# them in ``model["elements"]`` and a legacy schema used a top-level
# ``agentComponents`` map.  Mirrors BESSER's agent_diagram_processor.
_AGENT_COMPONENT_LABELS: List[Tuple[str, str]] = [
    ("AgentIntent", "Intents"),
    ("AgentLLM", "LLMs"),
    ("AgentRagElement", "RAG databases"),
    ("AgentTool", "Tools"),
    ("AgentSkill", "Skills"),
    ("AgentWorkspace", "Workspaces"),
    ("AgentGUI", "GUIs"),
]
_AGENT_STATE_TYPES = ("AgentState", "AgentReasoningState")
_AGENT_COUNTED_TYPES = set(_AGENT_STATE_TYPES) | {t for t, _ in _AGENT_COMPONENT_LABELS}
_AGENT_TRANSITION_TYPES = {"AgentStateTransition", "AgentStateTransitionInit", "AgentTransition"}


def agent_model_elements(model: Dict[str, Any]) -> Dict[str, Any]:
    """Return every agent element regardless of storage format.

    Merges ``elements`` (old projects keep intents/components on the canvas),
    then ``agentComponents`` (legacy schema), then ``components`` (new format);
    later sections win on duplicate ids — the same precedence BESSER's backend
    processor and the editor use.
    """
    merged: Dict[str, Any] = {}
    for key in ("elements", "agentComponents", "components"):
        section = model.get(key)
        if isinstance(section, dict):
            merged.update(section)
    return merged


def _endpoint_id(endpoint: Any) -> str:
    """Relationship endpoints are ``{"element": id, ...}`` in Apollon JSON; accept plain ids too."""
    if isinstance(endpoint, dict):
        endpoint = endpoint.get("element")
    return endpoint if isinstance(endpoint, str) else ""


def _join_names(names: List[str], limit: int = 10) -> str:
    text = ', '.join(names[:limit])
    if len(names) > limit:
        text += f" …+{len(names) - limit} more"
    return text


def _reasoning_note(el: Dict[str, Any]) -> str:
    """One line for a reasoning state: it runs an LLM loop instead of sending replies."""
    parts = ["reasoning state (LLM loop, no replies)"]
    llm = el.get("llm_name")
    parts.append(f"llm: {llm}" if isinstance(llm, str) and llm.strip() else "llm: agent default")
    if el.get("max_steps") is not None:
        parts.append(f"max steps: {el['max_steps']}")
    for key, label in (("enable_task_planning", "task planning"), ("stream_steps", "streams steps")):
        if isinstance(el.get(key), bool):
            parts.append(f"{label}: {'on' if el[key] else 'off'}")
    prompt = el.get("system_prompt")
    if isinstance(prompt, str) and prompt.strip():
        parts.append(f"system prompt: {prompt.strip()[:80]}")
    fallback = el.get("fallback_message")
    if isinstance(fallback, str) and fallback.strip():
        parts.append(f"fallback message: {fallback.strip()[:80]}")
    return ", ".join(parts)


def agent_transition_trigger(rel: Dict[str, Any]) -> str:
    """What an agent transition waits for, named as in the summary: its intent, condition or event; "" if none."""
    predefined = rel.get("predefined") if isinstance(rel.get("predefined"), dict) else {}
    kind, value = predefined.get("predefinedType"), predefined.get("conditionValue")
    if kind == "when_variable_operation_matched" and isinstance(value, dict):
        return " ".join(str(value.get(key) or "?") for key in ("variable", "operator", "targetValue"))
    custom = rel.get("custom") if isinstance(rel.get("custom"), dict) else {}
    return predefined.get("intentName") or kind or custom.get("event") or ""


def _summarize_agent_diagram(model: Dict[str, Any], *, max_items: int = 20) -> List[str]:
    """Summarize an AgentDiagram model: states (with reply bodies), intents
    (with training phrases), the other components (LLMs, RAG DBs, tools,
    skills, workspaces, GUIs) and transitions.

    Reads every storage format via ``agent_model_elements``. Only genuine
    states/components are counted — the ``StateInitialNode`` pseudostate and
    the ``AgentStateBody`` / ``AgentIntentBody`` sub-elements are not. Training
    phrases are surfaced so "which intent handles hello" is answerable here.
    """
    relationships = model.get("relationships")
    elements = agent_model_elements(model)
    if not elements:
        return []

    lines: List[str] = []
    state_data: Dict[str, Dict[str, Any]] = {}   # id -> {name, replies}
    intent_data: Dict[str, Dict[str, Any]] = {}  # id -> {name, phrases}

    for eid, el in elements.items():
        if not isinstance(el, dict):
            continue
        name = el.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if el.get("type") in _AGENT_STATE_TYPES:
            state_data[eid] = {"name": name.strip(), "replies": [], "reasoning": _reasoning_note(el)
                               if el.get("type") == "AgentReasoningState" else ""}
        elif el.get("type") == "AgentIntent":
            intent_data[eid] = {"name": name.strip(), "phrases": []}

    def _body_text(body_id: Any) -> str:
        body = elements.get(body_id) if isinstance(body_id, str) else None
        text = body.get("name") if isinstance(body, dict) else None
        return text.strip() if isinstance(text, str) else ""

    # Attach reply bodies / training phrases: by ``owner`` on the body, or by
    # the id list on the parent (``actions``/``bodies``/``ownedElements``).
    for el in elements.values():
        if not isinstance(el, dict):
            continue
        owner = el.get("owner")
        text = el.get("name")
        if not isinstance(text, str) or not text.strip():
            continue
        if el.get("type") == "AgentStateBody" and owner in state_data:
            state_data[owner]["replies"].append(text.strip())
        elif el.get("type") == "AgentIntentBody" and owner in intent_data:
            intent_data[owner]["phrases"].append(text.strip())
    for eid, sd in state_data.items():
        el = elements[eid]
        for body_id in el.get("actions") or el.get("bodies") or []:
            text = _body_text(body_id)
            if text and text not in sd["replies"]:
                sd["replies"].append(text)
    for eid, idata in intent_data.items():
        el = elements[eid]
        for body_id in el.get("bodies") or el.get("ownedElements") or []:
            text = _body_text(body_id)
            if text and text not in idata["phrases"]:
                idata["phrases"].append(text)

    # Explicit COUNT headers first — mirrors the class-diagram summary so
    # factual queries ("how many intents?") are answered from a stated
    # number instead of the LLM guessing from a flat element dump.
    state_items = list(state_data.values())
    if state_items:
        names_preview = _join_names([sd["name"] for sd in state_items], max_items)
        lines.append(f"States ({len(state_items)}): {names_preview}")
        for sd in state_items[:max_items]:
            if sd["reasoning"]:
                lines.append(f"  - {sd['name']} | {sd['reasoning']}")
            elif sd["replies"]:
                lines.append(f"  - {sd['name']} | replies: {'; '.join(sd['replies'][:5])}")
            else:
                lines.append(f"  - {sd['name']}")

    intent_items = list(intent_data.values())
    if intent_items:
        names_preview = _join_names([idata["name"] for idata in intent_items], max_items)
        lines.append(f"Intents ({len(intent_items)}): {names_preview}")
        for idata in intent_items[:max_items]:
            if idata["phrases"]:
                lines.append(f"  - {idata['name']} | training phrases: {', '.join(idata['phrases'][:8])}")
            else:
                lines.append(f"  - {idata['name']}")

    for comp_type, label in _AGENT_COMPONENT_LABELS:
        if comp_type == "AgentIntent":
            continue  # listed above with training phrases
        names: List[str] = []
        for e in elements.values():
            if not isinstance(e, dict) or e.get("type") != comp_type:
                continue
            # AgentGUI components are referenced by gui_id (gui_reply.guiId).
            name = (e.get("gui_id") if comp_type == "AgentGUI" else None) or e.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        if names:
            suffix = ", gui_id" if comp_type == "AgentGUI" else ""
            lines.append(f"{label} ({len(names)}{suffix}): {_join_names(names, max_items)}")

    # Transitions, annotated with the intent that triggers each one so
    # "which intent leads to X" is answerable directly from this line.
    if isinstance(relationships, dict):
        transitions: List[str] = []
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") not in _AGENT_TRANSITION_TYPES:
                continue
            source = elements.get(_endpoint_id(rel.get("source")))
            target = elements.get(_endpoint_id(rel.get("target")))
            if not isinstance(source, dict) or not isinstance(target, dict):
                continue
            src_name = source.get("name") or ("initial" if source.get("type") == "StateInitialNode" else "?")
            tgt_name = target.get("name") or "?"
            predefined = rel.get("predefined")
            trigger = agent_transition_trigger(rel)
            if isinstance(predefined, dict) and predefined.get("intentName"):
                trigger = f"on intent: {trigger}"
            detail = f" ({trigger})" if trigger else ""
            transitions.append(f"{src_name} -> {tgt_name}{detail}")
        if transitions:
            trans_str = "; ".join(transitions[:_SECTION_CAP])
            more = f" (+{len(transitions) - _SECTION_CAP} more)" if len(transitions) > _SECTION_CAP else ""
            lines.append(f"Transitions ({len(transitions)}): {trans_str}{more}")

    return lines

def _summarize_bpmn(model: Dict[str, Any]) -> List[str]:
    """Summarize BPMN pools, lanes, nodes, and flows for safe LLM modifications.

    WME stores pools and lanes as BPMNPool/BPMNSwimlane elements. Node owner
    contains the actual WME lane id, so the context must expose both lane
    identity and AgenticSwarm metadata before asking the LLM to modify it.
    """
    elements = model.get("elements")
    relationships = model.get("relationships")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    names: Dict[str, str] = {}
    lane_names: Dict[str, str] = {}
    pool_names: Dict[str, str] = {}

    # Pools first: this makes the hierarchy visible before its nodes.
    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "BPMNPool":
            continue
        name = el.get("name") or ""
        pool_names[eid] = name
        display = f" {name}" if name else ""
        lines.append(f"Pool: [{eid}]{display}")

    # Lanes second. `BPMNSwimlane` remains the WME storage element type;
    # user-facing text and generated specifications call it a lane.
    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "BPMNSwimlane":
            continue
        name = el.get("name") or ""
        lane_names[eid] = name
        role = el.get("role") or "unspecified"
        multiplicity = el.get("multiplicity", 1)
        agentic = str(el.get("isAgentic") is True).lower()
        display = f" {name}" if name else ""
        lines.append(
            f"Lane: [{eid}]{display} "
            f"(role={role}, agentic={agentic}, multiplicity={multiplicity})"
        )

    # Normal BPMN flow nodes. Pools and lanes were already reported above.
    for eid, el in elements.items():
        if not isinstance(el, dict):
            continue

        el_type = el.get("type", "")
        if (
            not el_type.startswith("BPMN")
            or el_type in ("BPMNFlow", "BPMNPool", "BPMNSwimlane")
        ):
            continue

        name = el.get("name") or ""
        names[eid] = name
        details: List[str] = [el_type.replace("BPMN", "")]

        if el_type == "BPMNTask" and el.get("taskType") not in (None, "default"):
            details.append(f"taskType={el['taskType']}")
        elif el_type == "BPMNGateway" and el.get("gatewayType"):
            details.append(f"gatewayType={el['gatewayType']}")

        owner = el.get("owner")
        if isinstance(owner, str) and owner in lane_names:
            details.append(f"lane={lane_names[owner] or owner}")
        elif isinstance(owner, str) and owner in pool_names:
            details.append(f"pool={pool_names[owner] or owner}")

        if el.get("isAgentic") is True:
            details.append("agentic=true")
            details.append(f"trust={el.get('trustScore', 0)}")

            if el_type == "BPMNTask":
                details.append(f"reflection={el.get('reflectionMode', 'none')}")
                if el.get("agentDiagramRef"):
                    details.append("agentDiagramRef=set")

            if el_type == "BPMNGateway":
                details.append(f"role={el.get('gatewayRole', 'diverging')}")
                governance = "set" if str(el.get("governanceDsl") or "").strip() else "unset"
                details.append(f"governanceDsl={governance}")

        display = f" {name}" if name else ""
        lines.append(f"[{eid}]{display} ({', '.join(details)})")

    lines = _capped(lines, "BPMN element(s)")
    flows: List[str] = []
    if isinstance(relationships, dict):
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") != "BPMNFlow":
                continue

            source = rel.get("source")
            target = rel.get("target")
            if not isinstance(source, dict) or not isinstance(target, dict):
                continue

            source_id = source.get("element", "")
            target_id = target.get("element", "")
            source_name = names.get(source_id, "")
            target_name = names.get(target_id, "")
            source_display = (
                f"[{source_id}] {source_name}" if source_name else f"[{source_id}]"
            )
            target_display = (
                f"[{target_id}] {target_name}" if target_name else f"[{target_id}]"
            )
            label = rel.get("name", "")
            suffix = f" [{label}]" if label else ""
            flows.append(f"Flow: {source_display} -> {target_display}{suffix}")

    if flows:
        lines.append(f"Flows ({len(flows)}):")
        lines.extend(_capped(flows, "flow(s)"))
    return lines

# Mapping of Quirk-style gate symbols to human-readable names.
_QUIRK_SYMBOL_MAP: Dict[str, str] = {
    # Half Turns
    "H": "H (Hadamard)", "X": "X (Pauli-X/NOT)", "Y": "Y (Pauli-Y)", "Z": "Z (Pauli-Z)",
    "Swap": "SWAP",
    # Quarter Turns
    "S": "S (π/2 phase)", "Z^-½": "S† (−π/2 phase)",
    "V": "V (√X)", "X^-½": "V† (−√X)",
    "Y^½": "√Y", "Y^-½": "√Y†",
    # Eighth Turns
    "Z^¼": "T (π/4 phase)", "Z^-¼": "T† (−π/4 phase)",
    "X^¼": "√√X", "X^-¼": "√√X†",
    "Y^¼": "√√Y", "Y^-¼": "√√Y†",
    # Spinning (time-dependent)
    "Z^t": "Z^t (spinning)", "Z^-t": "Z^-t (spinning)",
    "Y^t": "Y^t (spinning)", "Y^-t": "Y^-t (spinning)",
    "X^t": "X^t (spinning)", "X^-t": "X^-t (spinning)",
    # Parametrized Rotations
    "Exp(-iXt)": "Exp(-iXt)", "Exp(-iYt)": "Exp(-iYt)", "Exp(-iZt)": "Exp(-iZt)",
    # Frequency
    "QFT": "QFT", "QFT†": "QFT†",
    "Grad": "Phase Gradient", "Grad†": "Phase Gradient†",
    "Grad⁻¹": "Phase Gradient⁻¹", "Grad⁻¹†": "Phase Gradient⁻¹†",
    # Arithmetic
    "+=1": "INC (+1)", "-=1": "DEC (−1)",
    "+=A": "ADD (+A)", "-=A": "SUB (−A)", "*=A": "MUL (×A)",
    "+AB": "ADD_AB", "-AB": "SUB_AB", "×A⁻¹": "MUL_INV",
    # Modular Arithmetic
    "+A mod R": "MOD_ADD", "-A mod R": "MOD_SUB",
    "*A mod R": "MOD_MUL", "/A mod R": "MOD_INV_MUL",
    "+1 mod R": "MOD_INC", "-1 mod R": "MOD_DEC",
    "*B mod R": "MOD_MUL_B", "*B A⁻¹ mod R": "MOD_MUL_B_INV",
    # Compare / Logic
    "A < B": "COMPARE (<)", "A > B": "GREATER_THAN",
    "A ≤ B": "LESS_EQUAL", "A ≥ B": "GREATER_EQUAL",
    "A = B": "EQUAL (=)", "A ≠ B": "NOT_EQUAL (≠)",
    "Input < A": "CMP_A_LT", "Input > A": "CMP_A_GT", "Input = A": "CMP_A_EQ",
    "Count 1s": "COUNT_1S", "Cycle": "CYCLE_BITS", "⊕": "XOR",
    # Order
    "Reverse": "REVERSE_BITS", "<<": "ROTATE_LEFT", ">>": "ROTATE_RIGHT",
    # Scalar
    "i": "PHASE_I", "-i": "PHASE_MINUS_I",
    "√i": "PHASE_√I", "√-i": "PHASE_√−I",
    # Probes / Displays
    "Measure": "MEASURE", "Measure X": "MEASURE_X", "Measure Y": "MEASURE_Y",
    "Chance": "PROB", "Amps": "AMP", "Bloch": "BLOCH", "Density": "DENSITY",
    # Control dots (Unicode bullet = frontend, asterisk = legacy handler)
    "\u2022": "● (control)", "\u25E6": "◦ (anti-control)", "*": "● (control)",
    # Legacy symbol compat (old handler used ASCII fractions)
    "Z^1/2": "S (π/2 phase)", "Z^-1/2": "S† (−π/2 phase)",
    "Z^1/4": "T (π/4 phase)", "Z^-1/4": "T† (−π/4 phase)",
    "QFT_dag": "QFT†",
}

# Short symbol map for compact gate counting
_QUIRK_SHORT_MAP: Dict[str, str] = {
    "H": "H", "X": "X", "Y": "Y", "Z": "Z", "Swap": "SWAP",
    "S": "S", "Z^-½": "S†", "V": "V", "X^-½": "V†",
    "Y^½": "√Y", "Y^-½": "√Y†",
    "Z^¼": "T", "Z^-¼": "T†",
    "X^¼": "√√X", "X^-¼": "√√X†", "Y^¼": "√√Y", "Y^-¼": "√√Y†",
    "Z^t": "Z^t", "Z^-t": "Z^-t", "Y^t": "Y^t", "Y^-t": "Y^-t",
    "X^t": "X^t", "X^-t": "X^-t",
    "Exp(-iXt)": "e^-iXt", "Exp(-iYt)": "e^-iYt", "Exp(-iZt)": "e^-iZt",
    "QFT": "QFT", "QFT†": "QFT†",
    "Grad": "Grad", "Grad†": "Grad†", "Grad⁻¹": "Grad⁻¹", "Grad⁻¹†": "Grad⁻¹†",
    "+=1": "INC", "-=1": "DEC", "+=A": "ADD", "-=A": "SUB", "*=A": "MUL",
    "+AB": "ADD_AB", "-AB": "SUB_AB", "×A⁻¹": "MUL_INV",
    "+A mod R": "MOD+", "-A mod R": "MOD-", "*A mod R": "MOD*", "/A mod R": "MOD/",
    "+1 mod R": "MOD_INC", "-1 mod R": "MOD_DEC",
    "*B mod R": "MOD*B", "*B A⁻¹ mod R": "MOD*B⁻¹",
    "A < B": "<", "A > B": ">", "A ≤ B": "≤", "A ≥ B": "≥",
    "A = B": "=", "A ≠ B": "≠",
    "Input < A": "CMP<A", "Input > A": "CMP>A", "Input = A": "CMP=A",
    "Count 1s": "#1s", "Cycle": "Cycle", "⊕": "XOR",
    "Reverse": "Rev", "<<": "ROL", ">>": "ROR",
    "i": "φ_i", "-i": "φ_-i", "√i": "φ_√i", "√-i": "φ_√-i",
    "Measure": "MEASURE", "Measure X": "MEAS_X", "Measure Y": "MEAS_Y",
    "Chance": "PROB", "Amps": "AMP", "Bloch": "BLOCH", "Density": "DENSITY",
    "\u2022": "●", "\u25E6": "◦", "*": "●",
    # Legacy compat
    "Z^1/2": "S", "Z^-1/2": "S†", "Z^1/4": "T", "Z^-1/4": "T†",
    "QFT_dag": "QFT†",
}


def _gate_name(symbol: str) -> str:
    if symbol.startswith("__FUNC__"):
        return f"FUNC({symbol[8:]})"
    if symbol.startswith("<<") and len(symbol) > 2:
        return f"INTERLEAVE(h={symbol[2:]})"
    return _QUIRK_SYMBOL_MAP.get(symbol, symbol)


def lost_gates(before: Any, after: Any) -> List[str]:
    """The gates the circuit *before* has and *after* has fewer of, as ``"2 × H (Hadamard)"``.

    A gate that only moved is not lost.
    """
    def name_of(cell: Any) -> str:
        symbol = str(cell)
        return f"{symbol[8:]} (function)" if symbol.startswith("__FUNC__") else _gate_name(symbol)

    def count(model: Any) -> Counter:
        gates: Counter = Counter()
        for col in (model.get("cols") if isinstance(model, dict) else None) or []:
            names = Counter(name_of(cell) for cell in col if cell not in (1, None)) if isinstance(col, list) else Counter()
            names["SWAP"] = (names["SWAP"] + 1) // 2  # drawn as a pair of cells
            gates += names
        return gates

    return [f"{number} × {name}" for name, number in (count(before) - count(after)).most_common()]


def _summarize_quantum_circuit(model: Dict[str, Any], *, max_cols: Optional[int] = 30) -> List[str]:
    """Summarize a QuantumCircuitDiagram model with rich detail for LLM analysis.

    Includes qubit count, column-by-column gate listing, and a gate histogram
    so the LLM can identify which algorithm is implemented.
    """
    cols = model.get("cols")
    if not isinstance(cols, list):
        return []

    qubit_count = model.get("qubitCount", 0)
    if not isinstance(qubit_count, int) or qubit_count < 1:
        for col in cols:
            if isinstance(col, list):
                qubit_count = max(qubit_count, len(col))

    lines: List[str] = [f"Qubits: {qubit_count}, Columns (time steps): {len(cols)}"]

    # Gate histogram for high-level analysis
    gate_counts: Dict[str, int] = {}
    has_control = False
    has_measurement = False
    controlled_pairs: List[str] = []

    for col_idx, col in enumerate(cols):
        if not isinstance(col, list):
            continue
        # Detect control-target pairs in this column
        control_rows: List[int] = []
        target_rows: Dict[int, str] = {}
        for row_idx, cell in enumerate(col):
            if cell == 1 or cell is None:
                continue
            symbol = str(cell)
            # Handle special serialized symbols before map lookup
            if symbol.startswith("__FUNC__"):
                short = f"FUNC({symbol[8:]})"
            elif symbol.startswith("<<") and len(symbol) > 2:
                short = "INTERLEAVE"
            else:
                short = _QUIRK_SHORT_MAP.get(symbol, symbol)
            if short == "●":
                control_rows.append(row_idx)
                has_control = True
            elif short in {"MEASURE", "MEAS_X", "MEAS_Y"}:
                has_measurement = True
                gate_counts["MEASURE"] = gate_counts.get("MEASURE", 0) + 1
                target_rows[row_idx] = short
            else:
                gate_counts[short] = gate_counts.get(short, 0) + 1
                target_rows[row_idx] = short

        # Record controlled-gate relationships
        if control_rows and target_rows:
            for cr in control_rows:
                for tr, tg in target_rows.items():
                    if tg != "MEASURE":
                        controlled_pairs.append(f"q{cr}→q{tr} (C-{tg})")

    # Gate summary line
    if gate_counts:
        gate_parts = [f"{name}×{count}" for name, count in sorted(gate_counts.items())]
        lines.append(f"Gate counts: {', '.join(gate_parts)}")

    if controlled_pairs:
        lines.append(f"Controlled gates: {', '.join(controlled_pairs[:10])}")

    # Column-by-column detail
    metadata = model.get("gateMetadata") if isinstance(model.get("gateMetadata"), dict) else {}
    for col_idx, col in enumerate(cols[:max_cols]):
        if not isinstance(col, list):
            continue
        gate_entries: List[str] = []
        for row_idx, cell in enumerate(col):
            if cell == 1 or cell is None:
                continue
            readable = _gate_name(str(cell))
            data = metadata.get(f"{col_idx}_{row_idx}")
            height = data.get("height") if isinstance(data, dict) else None
            spans = f" on {height} qubits" if isinstance(height, int) and height > 1 else ""
            gate_entries.append(f"q{row_idx}: {readable}{spans}")
        if gate_entries:
            lines.append(f"Col {col_idx}: {', '.join(gate_entries)}")

    if max_cols is not None and len(cols) > max_cols:
        lines.append(f"... and {len(cols) - max_cols} more column(s)")

    # High-level pattern hints to help the LLM identify algorithms
    hints: List[str] = []
    h_count = gate_counts.get("H", 0)
    if h_count > 0 and has_control and has_measurement:
        if h_count >= qubit_count and len(controlled_pairs) >= 1:
            hints.append("Pattern suggests: may involve superposition + entanglement + measurement")
    if h_count >= 2 * qubit_count:
        hints.append("Multiple H layers detected (common in Grover's diffusion or QFT)")
    if hints:
        lines.append("Analysis hints: " + "; ".join(hints))

    return lines


def _summarize_component_diagram(model: Dict[str, Any]) -> List[str]:
    """Summarize a ComponentDiagram model: subsystems, components, dependencies."""
    elements = model.get("elements")
    relationships = model.get("relationships")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    names: Dict[str, str] = {}

    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "Subsystem":
            continue
        name = el.get("name") or ""
        names[eid] = name
        stereotype = el.get("stereotype", "subsystem")
        owner = el.get("owner")
        owner_str = f" [in {names.get(owner, owner)}]" if owner else ""
        lines.append(f"[{eid}] {name} (Subsystem:{stereotype}{owner_str})")

    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "Component":
            continue
        name = el.get("name") or ""
        names[eid] = name
        stereotype = el.get("stereotype", "solution")
        owner = el.get("owner")
        owner_name = names.get(owner, "") if owner else ""
        owner_str = f" [in {owner_name}]" if owner_name else ""
        lines.append(f"[{eid}] {name} (Component:{stereotype}{owner_str})")

    lines = _capped(lines, "element(s)")
    dependencies: List[str] = []
    if isinstance(relationships, dict):
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") != "ComponentDependency":
                continue
            source = rel.get("source", {})
            target = rel.get("target", {})
            s_id = source.get("element", "") if isinstance(source, dict) else ""
            t_id = target.get("element", "") if isinstance(target, dict) else ""
            s_name = names.get(s_id, s_id)
            t_name = names.get(t_id, t_id)
            stereotype = rel.get("stereotype", "uses")
            dependencies.append(f"Dependency: [{s_id}] {s_name} --{stereotype}--> [{t_id}] {t_name}")

    if dependencies:
        lines.append(f"Dependencies ({len(dependencies)}):")
        lines.extend(_capped(dependencies, "dependency(ies)"))
    return lines


def _summarize_deployment_diagram(model: Dict[str, Any]) -> List[str]:
    """Summarize a DeploymentDiagram model: nodes, artifacts, components, dependencies."""
    elements = model.get("elements")
    relationships = model.get("relationships")
    if not isinstance(elements, dict):
        return []

    lines: List[str] = []
    names: Dict[str, str] = {}

    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "DeploymentNode":
            continue
        name = el.get("name") or ""
        names[eid] = name
        stereotype = el.get("stereotype", "node")
        lines.append(f"[{eid}] {name} (Node:{stereotype})")

    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "DeploymentArtifact":
            continue
        name = el.get("name") or ""
        names[eid] = name
        owner = el.get("owner")
        owner_name = names.get(owner, "") if owner else ""
        owner_str = f" [in {owner_name}]" if owner_name else ""
        lines.append(f"[{eid}] {name} (Artifact{owner_str})")

    for eid, el in elements.items():
        if not isinstance(el, dict) or el.get("type") != "DeploymentComponent":
            continue
        name = el.get("name") or ""
        names[eid] = name
        stereotype = el.get("stereotype", "solution")
        lines.append(f"[{eid}] {name} (Component:{stereotype})")

    lines = _capped(lines, "element(s)")
    dependencies: List[str] = []
    if isinstance(relationships, dict):
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") != "DeploymentDependency":
                continue
            source = rel.get("source", {})
            target = rel.get("target", {})
            s_id = source.get("element", "") if isinstance(source, dict) else ""
            t_id = target.get("element", "") if isinstance(target, dict) else ""
            s_name = names.get(s_id, s_id)
            t_name = names.get(t_id, t_id)
            label = f" [{rel['name']}]" if rel.get("name") else ""
            dependencies.append(f"Dependency: [{s_id}] {s_name} ---> [{t_id}] {t_name}{label}")

    if dependencies:
        lines.append(f"Dependencies ({len(dependencies)}):")
        lines.extend(_capped(dependencies, "dependency(ies)"))
    return lines


# ---------------------------------------------------------------------------
# "Is this diagram non-trivial?" — used by describe-model to skip empty
# / seed-content diagrams so they don't drown out diagrams the user built.
# ---------------------------------------------------------------------------


def _quantum_circuit_is_nontrivial(model: Dict[str, Any]) -> bool:
    """Decide whether a quantum circuit was deliberately authored by the user.

    The editor often inserts ambient default content (e.g. a few qubits with a
    handful of single-qubit gates) when a tab is created.  We treat a circuit
    as trivial unless it has at least one of:

    - more than 3 gate operations total, OR
    - at least one entangling / multi-qubit gate (control dot + target, SWAP,
      multi-qubit functional block, etc.), OR
    - at least one measurement gate (suggests a real experiment), OR
    - more than 6 occupied columns (a wide circuit is unlikely to be seed).

    A circuit with 0 gates is always trivial.
    """
    cols = model.get("cols")
    if not isinstance(cols, list) or not cols:
        return False

    gate_total = 0
    occupied_cols = 0
    has_control = False
    has_swap = False
    has_measurement = False
    has_multiqubit_func = False

    for col in cols:
        if not isinstance(col, list):
            continue
        col_has_gate = False
        swaps_in_col = 0
        controls_in_col = 0
        targets_in_col = 0
        for cell in col:
            if cell == 1 or cell is None:
                continue
            symbol = str(cell)
            col_has_gate = True
            gate_total += 1
            if symbol == "•" or symbol == "*":
                has_control = True
                controls_in_col += 1
            elif symbol == "◦":
                has_control = True
                controls_in_col += 1
            elif symbol == "Swap":
                swaps_in_col += 1
                has_swap = True
            elif symbol in {"Measure", "Measure X", "Measure Y"}:
                has_measurement = True
            elif symbol.startswith("__FUNC__") or symbol.startswith("<<"):
                has_multiqubit_func = True
            else:
                targets_in_col += 1
        if col_has_gate:
            occupied_cols += 1
        # A column with both controls and targets is an actual entangling op.
        if controls_in_col >= 1 and targets_in_col >= 1:
            has_control = True
        if swaps_in_col >= 2:
            has_swap = True

    if gate_total == 0:
        return False

    if has_control or has_swap or has_measurement or has_multiqubit_func:
        return True

    if gate_total > 3:
        return True

    if occupied_cols > 6:
        return True

    return False


def is_diagram_nontrivial(model_data: Any, diagram_type: str) -> bool:
    """Return True if a diagram contains user-authored content worth describing.

    Used by the describe-model flow so empty / seed diagrams are skipped
    instead of being enumerated as "0 elements" noise.

    Rules (conservative — when in doubt, prefer True):

    - ClassDiagram: at least one user-named class.
    - StateMachineDiagram / AgentDiagram / ObjectDiagram: at least one
      element the user added (any element is enough).
    - GUINoCodeDiagram: at least one page.
    - UserDiagram: at least one profile box (``UserModelName``); the editor
      seeds an empty one in every project.
    - QuantumCircuitDiagram: see :func:`_quantum_circuit_is_nontrivial` —
      filters out the 0-gate / sparse-default circuits the editor seeds.
    - Unknown types: True if the model dict is non-empty.
    """
    if not isinstance(model_data, dict) or not model_data:
        return False

    if diagram_type == "ClassDiagram":
        elements = model_data.get("elements")
        if not isinstance(elements, dict):
            return False
        for el in elements.values():
            if (
                isinstance(el, dict)
                and el.get("type") in CLASS_ELEMENT_TYPES
                and isinstance(el.get("name"), str)
                and el["name"].strip()
            ):
                return True
        return False

    if diagram_type == "ObjectDiagram":
        elements = model_data.get("elements")
        if not isinstance(elements, dict):
            return False
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") in OBJECT_ELEMENT_TYPES:
                return True
        return False

    if diagram_type == "StateMachineDiagram":
        elements = model_data.get("elements")
        if not isinstance(elements, dict):
            return False
        # Any State element counts; pure initial/final markers without a
        # named state are seed content.
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") == "State":
                return True
        return False

    if diagram_type == "AgentDiagram":
        elements = model_data.get("elements")
        if not isinstance(elements, dict):
            return False
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") in {
                "AgentState", "AgentReasoningState", "AgentIntent", "AgentStateBody", "AgentIntentBody",
            }:
                return True
        return False

    if diagram_type == "UserDiagram":
        elements = model_data.get("elements")
        return isinstance(elements, dict) and any(
            isinstance(el, dict) and el.get("type") == "UserModelName" for el in elements.values()
        )

    if diagram_type == "GUINoCodeDiagram":
        pages = model_data.get("pages")
        return isinstance(pages, list) and len(pages) > 0

    if diagram_type == "QuantumCircuitDiagram":
        return _quantum_circuit_is_nontrivial(model_data)

    # Unknown diagram type — be permissive.
    return True


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def detailed_model_summary(
    model_data: Any, diagram_type: str, *, every_class: bool = False, every_column: bool = False,
) -> str:
    """Return a multi-line structural summary of a diagram model for LLM context.

    Unlike ``compact_model_summary`` (which returns just counts), this function
    includes class names, attributes, methods, relationships, state names,
    transitions, object attribute values, quantum gates, etc.  It is designed
    to be appended to LLM prompts so the model understands what already exists.

    All diagram types are handled by a single entry point — no need for
    per-handler summarisation code.

    *every_class* (ClassDiagram only) lists every class and member instead of
    the first 20 classes and 10 members per class: for the class-edit call,
    which cannot edit what it cannot see. *every_column* does the same for the
    columns of a QuantumCircuitDiagram after the first 30.
    """
    if not isinstance(model_data, dict):
        return f"{diagram_type}: no model data."

    if diagram_type == "ClassDiagram":
        caps = {"max_classes": None, "max_attrs": None} if every_class else {}
        lines = _summarize_class_diagram(model_data, **caps)
        if lines:
            return "Current class diagram:\n- " + "\n- ".join(lines)

    elif diagram_type == "StateMachineDiagram":
        lines = _summarize_state_machine(model_data)
        if lines:
            return "Current state machine:\n- " + "\n- ".join(lines)

    elif diagram_type == "ObjectDiagram":
        lines = _summarize_object_diagram(model_data)
        if lines:
            return "Current object diagram:\n- " + "\n- ".join(lines)

    elif diagram_type == "GUINoCodeDiagram":
        lines = _summarize_gui_model(model_data)
        if lines:
            return "Current GUI model:\n- " + "\n- ".join(lines)

    elif diagram_type == "QuantumCircuitDiagram":
        lines = _summarize_quantum_circuit(model_data, **({"max_cols": None} if every_column else {}))
        if lines:
            return "Current quantum circuit:\n- " + "\n- ".join(lines)

    elif diagram_type == "AgentDiagram":
        lines = _summarize_agent_diagram(model_data)
        if lines:
            return "Current agent diagram:\n- " + "\n- ".join(lines)

    elif diagram_type == "BPMN":
        lines = _summarize_bpmn(model_data)
        if lines:
            return "Current BPMN process:\n- " + "\n- ".join(lines)

    elif diagram_type == "UserDiagram":
        lines = _summarize_user_profile(model_data)
        if lines:
            return "Current user profile:\n- " + "\n- ".join(lines)
    elif diagram_type == "ComponentDiagram":
        lines = _summarize_component_diagram(model_data)
        if lines:
            return "Current component diagram:\n- " + "\n- ".join(lines)

    elif diagram_type == "DeploymentDiagram":
        lines = _summarize_deployment_diagram(model_data)
        if lines:
            return "Current deployment diagram:\n- " + "\n- ".join(lines)

    # Fallback to compact
    return compact_model_summary(model_data, diagram_type)
