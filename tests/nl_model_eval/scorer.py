"""Structural scorer for the NL-to-model corpus (E3).

Compares a class-diagram spec (the agent's ``systemSpec``) with the hand
model of the same prose and returns one score in [0, 1] plus its parts.
No LLM, no BESSER: pure functions over two dicts. See README.md.
"""

from __future__ import annotations

import copy
import itertools
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

from pydantic import ValidationError

from schemas.class_diagram import SystemClassSpec

SPECS_DIR = Path(__file__).parent / "specs"
SETS = ("s45", "s55")
_ASSOCIATION_KINDS = ("Association", "Composition", "Aggregation")
_TYPE_FAMILIES = {
    "string": "string", "str": "string", "text": "string",
    "int": "int", "integer": "int", "long": "int",
    "float": "float", "double": "float", "decimal": "float", "number": "float",
    "bool": "bool", "boolean": "bool",
    "date": "date", "datetime": "datetime", "timestamp": "datetime", "time": "time",
}
_PRIMITIVES = {"String", "int", "float", "bool", "Date", "datetime", "time"}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# ---------------------------------------------------------------------------
# The corpus
# ---------------------------------------------------------------------------

def load_specs(only: Optional[str] = None) -> List[dict]:
    """Every spec file, sorted by id; *only* keeps a set name or an id substring."""
    specs = []
    for path in sorted(SPECS_DIR.glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["id"] != path.stem:
            raise SystemExit(f"{path.name}: id {spec['id']!r} differs from the file name")
        if spec["set"] not in SETS:
            raise SystemExit(f"{path.name}: set must be one of {SETS}")
        if only is None or only == spec["set"] or only in spec["id"]:
            specs.append(spec)
    return specs


def check_model(model: dict) -> List[str]:
    """What is wrong with a hand model, in words; empty when it is sound.

    It must parse as the agent's ``SystemClassSpec``, name every class once,
    use only identifiers, type attributes with a primitive or a declared
    enumeration, relate declared classes only, connect a pair of classes at
    most once and name both ends of every association.
    """
    problems = []
    try:
        SystemClassSpec.model_validate(model)
    except ValidationError as error:
        problems.append(f"not a SystemClassSpec: {error.errors()[0]['msg']}")
    names = [cls["className"] for cls in model.get("classes", [])]
    enums = {cls["className"] for cls in model.get("classes", []) if cls.get("isEnumeration")}
    for name in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"class {name} is declared twice")
    for cls in model.get("classes", []):
        for attr in cls.get("attributes", []):
            where = f"{cls['className']}.{attr['name']}"
            if not _IDENTIFIER.match(attr["name"]):
                problems.append(f"{where} is not an identifier")
            if not cls.get("isEnumeration") and attr.get("type") not in _PRIMITIVES | enums:
                problems.append(f"{where} has type {attr.get('type')!r}, neither a primitive nor a declared enumeration")
        if not _IDENTIFIER.match(cls["className"]):
            problems.append(f"class {cls['className']!r} is not an identifier")
    pairs = []
    for rel in model.get("relationships", []):
        for end in (rel["source"], rel["target"], rel.get("associationClass")):
            if end is not None and (end not in names or end in enums):
                problems.append(f"relationship {rel['source']} -> {rel['target']} names {end}, not a declared class")
        if rel.get("type", "Association") in _ASSOCIATION_KINDS:
            pairs.append(frozenset((rel["source"], rel["target"])))
            if not rel.get("name") or not rel.get("sourceRole"):
                problems.append(f"association {rel['source']} -> {rel['target']} leaves an end unnamed")
    for pair in {p for p in pairs if pairs.count(p) > 1}:
        problems.append(f"{' and '.join(sorted(pair))} are connected more than once")
    return problems


def check_aliases(reference: dict, aliases: Optional[Dict[str, List[str]]]) -> List[str]:
    """What is wrong with a spec's aliases; empty when they are sound. Each
    key names a reference class or ``Class.attribute``, and no alternative is
    another reference class or another attribute of that class: such an
    alias merges two reference elements into one, unseen by the score."""
    problems = []
    classes = {_norm(cls["className"]): cls for cls in reference.get("classes", [])}
    for key, alternatives in (aliases or {}).items():
        owner, _, attribute = key.partition(".")
        cls = classes.get(_norm(owner))
        if cls is None:
            problems.append(f"alias {key}: no reference class {owner}")
            continue
        taken = {_norm(a["name"]) for a in cls.get("attributes", [])} if attribute else set(classes)
        if attribute and _norm(attribute) not in taken:
            problems.append(f"alias {key}: no attribute {attribute} on {owner}")
            continue
        for alternative in alternatives:
            if _norm(alternative) in taken - {_norm(attribute or owner)}:
                problems.append(f"alias {key}: {alternative} is another reference element")
    return problems


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _norm(name: object) -> str:
    return re.sub(r"[^0-9a-z]", "", str(name or "").lower())


def _multiplicity(value: object) -> str:
    text = str(value or "1").strip().lower().replace(" ", "")
    return {"*": "0..*", "n": "0..*", "0..n": "0..*", "many": "0..*",
            "1..n": "1..*", "1..1": "1", "0..0": "0"}.get(text, text)


class _Names:
    """Reference names, and the aliases a spec allows for them."""

    def __init__(self, reference: dict, aliases: Optional[Dict[str, List[str]]]) -> None:
        self.classes: Dict[str, str] = {}
        self.attributes: Dict[str, Dict[str, str]] = {}
        for cls in reference.get("classes", []):
            self.classes[_norm(cls["className"])] = cls["className"]
        for key, alternatives in (aliases or {}).items():
            owner, _, attribute = key.partition(".")
            for alternative in [key.split(".")[-1], *alternatives]:
                if attribute:
                    self.attributes.setdefault(owner, {})[_norm(alternative)] = attribute
                else:
                    self.classes[_norm(alternative)] = owner

    def cls(self, name: str) -> str:
        return self.classes.get(_norm(name), "?" + _norm(name))

    def type_family(self, type_name: object) -> str:
        if type_name is None:
            return "none"
        return _TYPE_FAMILIES.get(_norm(type_name)) or self.cls(str(type_name))


def _view(model: dict, names: _Names) -> dict:
    classes, enums, associations, generalizations = {}, {}, [], []
    for cls in model.get("classes", []):
        name = names.cls(cls["className"])
        if cls.get("isEnumeration"):
            enums[name] = {_norm(literal["name"]) for literal in cls.get("attributes", [])}
        else:
            classes[name] = [(a["name"], names.type_family(a.get("type"))) for a in cls.get("attributes", [])]
    for rel in model.get("relationships", []):
        kind = rel.get("type", "Association")
        source, target = names.cls(rel["source"]), names.cls(rel["target"])
        if kind == "Inheritance":
            generalizations.append((source, target))
        elif kind in _ASSOCIATION_KINDS:
            composition = kind == "Composition"
            associations.append({
                "pair": tuple(sorted((source, target))),
                "ends": sorted([(source, _multiplicity(rel.get("sourceMultiplicity"))),
                                (target, _multiplicity(rel.get("targetMultiplicity")))]),
                "kind": ("composition", target) if composition else ("association",),
                "via": names.cls(rel["associationClass"]) if rel.get("associationClass") else None,
            })
    return {"classes": classes, "enums": enums, "associations": associations,
            "generalizations": generalizations}


def _f1(matched: int, n_reference: int, n_candidate: int) -> Optional[dict]:
    if n_reference == n_candidate == 0:
        return None
    precision = matched / n_candidate if n_candidate else 0.0
    recall = matched / n_reference if n_reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _match_attributes(owner: str, reference: list, candidate: list, names: _Names) -> list:
    """Pairs (reference attribute, candidate attribute): the same name or an
    alias first, then a name one contains, when that reading is unique."""
    aliases = names.attributes.get(owner, {})
    left = {_norm(name): (name, family) for name, family in reference}
    right = {_norm(aliases.get(_norm(name), name)): (name, family) for name, family in candidate}
    pairs = [(left.pop(key), right.pop(key)) for key in list(left) if key in right]
    for key in list(left):
        hits = [other for other in right if key in other or other in key]
        if len(hits) == 1 and len([k for k in left if hits[0] in k or k in hits[0]]) == 1:
            pairs.append((left.pop(key), right.pop(hits[0])))
    return pairs


def _association_detail(reference: dict, candidate: dict) -> float:
    ends = sum(a == b for a, b in zip(reference["ends"], candidate["ends"]))
    kind = reference["kind"] == candidate["kind"] and reference["via"] == candidate["via"]
    return (ends + kind) / 3


def _best_assignment(reference: list, candidate: list) -> List[tuple]:
    if len(reference) <= len(candidate):
        options = (list(zip(reference, order)) for order in itertools.permutations(candidate, len(reference)))
    else:
        options = (list(zip(order, candidate)) for order in itertools.permutations(reference, len(candidate)))
    return max(options, key=lambda pairs: sum(_association_detail(r, c) for r, c in pairs))


def score(candidate: dict, reference: dict, aliases: Optional[Dict[str, List[str]]] = None) -> dict:
    """``{"score", "components", "diff"}``: the mean of the components that
    apply (an F1 applies when either side has items, an accuracy when items
    matched), each component, and what is missing or extra."""
    names = _Names(reference, aliases)
    ref, cand = _view(reference, names), _view(candidate, names)
    components: Dict[str, Optional[dict]] = {}
    diff: Dict[str, list] = {"missing": [], "extra": []}

    shared = set(ref["classes"]) & set(cand["classes"])
    components["classes"] = _f1(len(shared), len(ref["classes"]), len(cand["classes"]))
    diff["missing"] += sorted(set(ref["classes"]) - shared)
    diff["extra"] += sorted(set(cand["classes"]) - shared)

    matched_attributes, typed = 0, []
    for owner in sorted(shared):
        pairs = _match_attributes(owner, ref["classes"][owner], cand["classes"][owner], names)
        matched_attributes += len(pairs)
        typed += [r[1] == c[1] for r, c in pairs]
        found = {r[0] for r, _ in pairs}
        diff["missing"] += [f"{owner}.{n}" for n, _ in ref["classes"][owner] if n not in found]
        used = {c[0] for _, c in pairs}
        diff["extra"] += [f"{owner}.{n}" for n, _ in cand["classes"][owner] if n not in used]
    components["attributes"] = _f1(matched_attributes, sum(map(len, ref["classes"].values())),
                                   sum(map(len, cand["classes"].values())))
    components["attribute_types"] = {"accuracy": sum(typed) / len(typed)} if typed else None

    details = []
    for pair in sorted({a["pair"] for a in ref["associations"] + cand["associations"]}):
        left = [a for a in ref["associations"] if a["pair"] == pair]
        right = [a for a in cand["associations"] if a["pair"] == pair]
        if left and right:
            details += [_association_detail(r, c) for r, c in _best_assignment(left, right)]
        if len(left) > len(right):
            diff["missing"].append(" -- ".join(pair))
        elif len(right) > len(left):
            diff["extra"].append(" -- ".join(pair))
    components["associations"] = _f1(len(details), len(ref["associations"]), len(cand["associations"]))
    components["association_ends"] = {"accuracy": sum(details) / len(details)} if details else None

    ref_gen, cand_gen = set(ref["generalizations"]), set(cand["generalizations"])
    components["generalizations"] = _f1(len(ref_gen & cand_gen), len(ref_gen), len(cand_gen))
    diff["missing"] += [f"{s} < {t}" for s, t in sorted(ref_gen - cand_gen)]
    diff["extra"] += [f"{s} < {t}" for s, t in sorted(cand_gen - ref_gen)]

    def enum_items(enums: dict) -> set:
        return {(name,) for name in enums} | {(name, literal) for name, literals in enums.items() for literal in literals}

    ref_enum, cand_enum = enum_items(ref["enums"]), enum_items(cand["enums"])
    components["enumerations"] = _f1(len(ref_enum & cand_enum), len(ref_enum), len(cand_enum))
    diff["missing"] += [".".join(item) for item in sorted(ref_enum - cand_enum)]
    diff["extra"] += [".".join(item) for item in sorted(cand_enum - ref_enum)]

    values = [c["f1"] if "f1" in c else c["accuracy"] for c in components.values() if c is not None]
    return {"score": round(sum(values) / len(values), 6) if values else 0.0,
            "components": components, "diff": diff}


# ---------------------------------------------------------------------------
# Calibration: seeded defects (each must score lower) and rewrites that
# change nothing in the model (each must keep 1.0)
# ---------------------------------------------------------------------------

_UNRELATED = "Zzunrelated"


def _plain(model: dict) -> List[dict]:
    return [cls for cls in model["classes"] if not cls.get("isEnumeration")]


def _first(items, test=lambda item: True):
    return next((item for item in items if test(item)), None)


def _drop_class(model):
    name = _plain(model)[0]["className"]
    model["classes"] = [c for c in model["classes"] if c["className"] != name]
    model["relationships"] = [r for r in model["relationships"]
                              if name not in (r["source"], r["target"], r.get("associationClass"))]
    return model


def _rename_class(model):
    name = _plain(model)[0]["className"]
    for cls in model["classes"]:
        if cls["className"] == name:
            cls["className"] = _UNRELATED
    for rel in model["relationships"]:
        for key in ("source", "target", "associationClass"):
            if rel.get(key) == name:
                rel[key] = _UNRELATED
    return model


def _drop_attribute(model):
    cls = _first(_plain(model), lambda c: c["attributes"])
    cls["attributes"].pop(0)
    return model


def _retype_attribute(model):
    attr = _first(a for c in _plain(model) for a in c["attributes"])
    attr["type"] = "String" if _TYPE_FAMILIES.get(_norm(attr["type"])) == "int" else "int"
    return model


def _association(model):
    return _first(model["relationships"], lambda r: r.get("type", "Association") in _ASSOCIATION_KINDS)


def _drop_association(model):
    model["relationships"].remove(_association(model))
    return model


def _change_multiplicity(model):
    rel = _association(model)
    rel["targetMultiplicity"] = "1" if _multiplicity(rel["targetMultiplicity"]) == "0..*" else "0..*"
    return model


def _add_class(model):
    model["classes"].append({"className": _UNRELATED, "attributes": [{"name": "note", "type": "String"}]})
    return model


def _invert_generalization(model):
    rel = _first(model["relationships"], lambda r: r.get("type") == "Inheritance")
    if rel is None:
        return None
    rel["source"], rel["target"] = rel["target"], rel["source"]
    return model


def _drop_enum_literal(model):
    enum = _first(model["classes"], lambda c: c.get("isEnumeration") and c["attributes"])
    if enum is None:
        return None
    enum["attributes"].pop(0)
    return model


def _drop_enumeration(model):
    enum = _first(model["classes"], lambda c: c.get("isEnumeration"))
    if enum is None:
        return None
    model["classes"].remove(enum)
    for attr in (a for c in model["classes"] for a in c["attributes"]):
        if attr.get("type") == enum["className"]:
            attr["type"] = "String"
    return model


def _composition_to_association(model):
    rel = _first(model["relationships"], lambda r: r.get("type") == "Composition")
    if rel is None:
        return None
    rel["type"] = "Association"
    return model


def _detach_association_class(model):
    rel = _first(model["relationships"], lambda r: r.get("associationClass"))
    if rel is None:
        return None
    rel["associationClass"] = None
    return model


def _on_copy(change: Callable[[dict], Optional[dict]]) -> Callable[[dict], Optional[dict]]:
    return lambda model: change(copy.deepcopy(model))


PERTURBATIONS: Dict[str, Callable[[dict], Optional[dict]]] = {
    name: _on_copy(change) for name, change in {
        "drop_class": _drop_class,
        "rename_class": _rename_class,
        "add_class": _add_class,
        "drop_attribute": _drop_attribute,
        "retype_attribute": _retype_attribute,
        "drop_association": _drop_association,
        "change_multiplicity": _change_multiplicity,
        "invert_generalization": _invert_generalization,
        "drop_enum_literal": _drop_enum_literal,
        "drop_enumeration": _drop_enumeration,
        "composition_to_association": _composition_to_association,
        "detach_association_class": _detach_association_class,
    }.items()
}


def _reorder(model):
    model["classes"].reverse()
    model["relationships"].reverse()
    for cls in model["classes"]:
        cls["attributes"].reverse()
    return model


def _recase(model):
    snake = lambda name: re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()  # noqa: E731
    for cls in model["classes"]:
        for attr in cls["attributes"]:
            attr["name"] = attr["name"].lower() if cls.get("isEnumeration") else snake(attr["name"])
    return model


def _respell_types(model):
    spelling = {"String": "str", "int": "integer", "bool": "boolean", "float": "double"}
    for attr in (a for c in model["classes"] for a in c["attributes"]):
        attr["type"] = spelling.get(attr.get("type"), attr.get("type"))
    return model


def _reverse_associations(model):
    for rel in model["relationships"]:
        if rel.get("type", "Association") == "Association":
            rel["source"], rel["target"] = rel["target"], rel["source"]
            rel["sourceMultiplicity"], rel["targetMultiplicity"] = rel["targetMultiplicity"], rel["sourceMultiplicity"]
            rel["name"], rel["sourceRole"] = rel.get("sourceRole"), rel.get("name")
    return model


EQUIVALENT_REWRITES: Dict[str, Callable[[dict], dict]] = {
    name: _on_copy(change) for name, change in {
        "reorder": _reorder,
        "recase": _recase,
        "respell_types": _respell_types,
        "reverse_associations": _reverse_associations,
    }.items()
}
