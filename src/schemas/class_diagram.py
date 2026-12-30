"""Pydantic schemas for Class Diagram structured outputs.

Field descriptions are used by OpenAI Structured Outputs to guide generation.
"""

from __future__ import annotations

from typing import List, Literal, Optional, get_args

import logging
import math
import re

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from schemas.requirements import RealizationSpec

logger = logging.getLogger(__name__)


class MethodParameterSpec(BaseModel):
    name: str = Field(min_length=1, max_length=50, description="Parameter name in camelCase")
    type: str = Field(default="String", description="Parameter type: String, int, boolean, float, Date, or a custom class name")


_INT_TYPE_NAMES = {"int", "integer", "long", "short", "byte", "biginteger"}
_FLOAT_TYPE_NAMES = {"float", "double", "decimal", "number", "bigdecimal", "real"}
_STR_TYPE_NAMES = {"str", "string"}


def numeric_kind(type_name: Optional[str]) -> Optional[str]:
    """'int' or 'float' for an attribute type that can carry a value range, else None."""
    name = type_name.strip().lower() if isinstance(type_name, str) else ""
    if name in _INT_TYPE_NAMES:
        return "int"
    if name in _FLOAT_TYPE_NAMES:
        return "float"
    return None


def _as_number(bound) -> Optional[float]:
    """A whole number stays an int (130.0 -> 130); anything that is not a finite number -> None."""
    if isinstance(bound, bool) or not isinstance(bound, (int, float)):
        return None
    if isinstance(bound, int):
        return bound
    if not math.isfinite(bound):
        return None
    return int(bound) if bound.is_integer() else bound


def clean_value_range(type_name: Optional[str], minimum, maximum):
    """The bounds the metamodel accepts for an attribute of ``type_name``.

    Only int and float attributes carry a range, an int takes whole-number
    bounds, and a minimum above the maximum is no range at all: a bound that
    does not fit is dropped (None) rather than sent on, because the editor's
    backend refuses the whole model for it. A dropped bound is logged.
    """
    kind = numeric_kind(type_name)
    low, high = (None, None) if kind is None else (_as_number(minimum), _as_number(maximum))
    if kind == "int":
        low = low if isinstance(low, int) else None
        high = high if isinstance(high, int) else None
    if low is not None and high is not None and low > high:
        low, high = None, None
    if (minimum is not None and low is None) or (maximum is not None and high is None):
        logger.warning(
            "[ValueRange] dropped a bound that does not fit: type %r, minValue %r, maxValue %r -> [%s..%s]",
            type_name, minimum, maximum, "" if low is None else low, "" if high is None else high,
        )
    return low, high


def _as_length(value) -> Optional[int]:
    """A whole number of at least 1 stays an int (50.0 -> 50); anything else -> None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        value = int(value)
    return value if value >= 1 else None


def is_text_type(type_name: Optional[str]) -> bool:
    """Whether an attribute type is the editor's ``str`` (the only type that carries a maximum length)."""
    return isinstance(type_name, str) and type_name.strip().lower() in _STR_TYPE_NAMES


def clean_max_length(type_name: Optional[str], length):
    """The maximum length the metamodel accepts for an attribute of ``type_name``.

    Only a str attribute carries one, and it is a whole number of at least 1: a
    length that does not fit is dropped (None) rather than sent on, because the
    editor's backend refuses the whole model for it. A dropped length is logged.
    """
    kept = _as_length(length) if is_text_type(type_name) else None
    if length is not None and kept is None:
        logger.warning("[MaxLength] dropped a length that does not fit: type %r, maxLength %r", type_name, length)
    return kept


_LENGTH_TYPE_RE = re.compile(r"^(?P<base>[A-Za-z_]\w*)\s*\(\s*(?P<length>\d+)\s*\)$")


def split_length(type_):
    """Cut a '(n)' length off a str type: 'str(50)' -> ('str', 50). Any other type is kept as it is."""
    m = _LENGTH_TYPE_RE.match(type_ or "")
    if not m or not is_text_type(m.group("base")):
        return type_, None
    return m.group("base"), int(m.group("length"))


def is_decimal_type(type_name: Optional[str]) -> bool:
    """Whether an attribute type is a decimal number (the only type that carries ``precision`` and ``scale``)."""
    return isinstance(type_name, str) and type_name.strip().lower() in _FLOAT_TYPE_NAMES | {"numeric"}


def digits_problem(type_name: Optional[str], precision, scale) -> Optional[str]:
    """Why an attribute of ``type_name`` cannot carry this pair ('type', 'total' or 'fit'), else None.

    ``precision`` is the number of digits in all (at least 1), ``scale`` how many of them come after the
    point (0 to precision). A scale needs a precision; a precision alone means a scale of 0.
    """
    if precision is None and scale is None:
        return None
    if not is_decimal_type(type_name):
        return "type"
    if precision is None:
        return "total"
    whole = all(isinstance(n, int) and not isinstance(n, bool) for n in (precision, scale or 0))
    return None if whole and precision >= 1 and 0 <= (scale or 0) <= precision else "fit"


# What every database a model can be generated for accepts (38 digits in all: Oracle and SQL Server;
# 30 after the point: MySQL and MariaDB).
MAX_PRECISION, MAX_SCALE = 38, 30


def stated_digits_problem(type_name: Optional[str], stated: dict, precision, scale) -> Optional[str]:
    """``digits_problem`` for a pair of which the user states the numbers in *stated*, or 'many' when one of
    those is more than a database can hold. A stored number is not judged: it was not asked for now."""
    problem = digits_problem(type_name, precision, scale)
    if problem is None and ((stated.get("precision") or 0) > MAX_PRECISION or (stated.get("scale") or 0) > MAX_SCALE):
        return "many"
    return problem


_DIGITS_TYPE_RE = re.compile(r"^(?P<base>[A-Za-z]+)\s*\(\s*(?P<precision>\d+)\s*(?:,\s*(?P<scale>\d+)\s*)?\)$")


def split_digits(type_):
    """Cut the digits off a type: 'float(10,2)' -> ('float', 10, 2), 'float(10)' -> ('float', 10, None).
    'str(10,2)' is cut too, so that the handler can refuse it by name. Any other type is kept as it is."""
    m = _DIGITS_TYPE_RE.match(type_ or "")
    if not m or not (is_decimal_type(m.group("base")) or m.group("scale") and (
            numeric_kind(m.group("base")) or is_text_type(m.group("base")))):
        return type_, None, None
    return m.group("base"), int(m.group("precision")), int(m.group("scale")) if m.group("scale") else None


class _DigitsSpec(BaseModel):
    """The digits of a decimal attribute. The values stay as they were written: the handler, which knows the
    attribute, repairs or refuses them (``_keep_digits_valid``). Unset ones are not written at all."""

    @model_serializer(mode="wrap")
    def _leave_out_unset_digits(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None or k not in ("precision", "scale")}

    def _read_digits(self) -> None:
        self.type, precision, scale = split_digits(self.type)
        if self.precision is None and self.scale is None:
            self.precision, self.scale = precision, scale


_CLOSING = {"(": ")", "[": "]", "{": "}", "<": ">"}


def split_parameters(text: str) -> List[str]:
    """The parameters of a method, split at the commas outside quotes and brackets, as BESSER reads them:
    the apostrophe of ``it's`` opens no text, and a quote or bracket that stays open is a character like any other."""
    parts, open_ = [""], []
    for token in re.finditer(r"""(?<!\w)(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|.""", text, re.DOTALL):
        sign = token.group()
        if sign == "," and not open_:
            parts.append("")
            continue
        if open_ and sign == open_[-1]:
            open_.pop()
        elif sign in _CLOSING and _CLOSING[sign] in text[token.end():]:
            open_.append(_CLOSING[sign])
        parts[-1] += sign
    return parts


class AttributeSpec(_DigitsSpec):
    name: str = Field(min_length=1, max_length=50, description="Attribute name in camelCase")
    type: Optional[str] = Field(default=None, description="Data type: a PRIMITIVE (String, int, bool, float, Date, datetime) or an ENUM name only. Do NOT use another class as an attribute type — model 'X has a Y' (Y is a class) as a relationship, not an attribute. Null for enum literals.")
    visibility: Literal["public", "private", "protected", "package"] = Field(default="public", description="UML visibility")
    isDerived: bool = Field(default=False, description="Whether this is a derived/computed attribute.")
    defaultValue: Optional[str] = Field(default=None, description="Default value for the attribute.")
    isOptional: bool = Field(default=False, description="Whether this attribute is optional/nullable.")
    isExternalId: bool = Field(default=False, description="True only when the user states or clearly implies that this attribute identifies the object (says it identifies it, is unique or is used to look it up, or names it as the thing's own code, number or reference: room number, ISBN). False when the user said nothing of the kind. Usually ONE per class: the flagged attributes of a class together form its key, so two flags make the values unique only as a pair.")
    isId: bool = Field(default=False, description="True only when the user explicitly asks for this attribute to be the primary key (the id). At most ONE per class. False otherwise; a natural identifier the user names (room number, ISBN) is isExternalId, not isId.")
    minValue: Optional[float] = Field(default=None, description="Inclusive lower bound of an int or float attribute (age must be at least 18 => 18). Null when the user states none, and always null for any other type. Whole number on an int attribute.")
    maxValue: Optional[float] = Field(default=None, description="Inclusive upper bound of an int or float attribute (capacity at most 8 => 8). Null when the user states none, and always null for any other type. Whole number on an int attribute.")

    maxLength: Optional[int] = Field(default=None, description="Maximum number of characters of a str attribute (name is at most 50 characters => 50). Null when the user states none, and always null for any other type. A whole number of at least 1.")
    precision: Optional[int] = Field(default=None, description="Most digits a float attribute has in all. Null unless the user states it.")
    scale: Optional[int] = Field(default=None, description="How many of the precision digits come after the point.")

    @model_validator(mode='after')
    def _keep_valid_value_range(self) -> 'AttributeSpec':
        """Drop a range or a length the attribute's type cannot carry (see ``clean_value_range``, ``clean_max_length``)."""
        self.type, length = split_length(self.type)
        self._read_digits()
        self.maxLength = length if self.maxLength is None else self.maxLength
        self.minValue, self.maxValue = clean_value_range(self.type, self.minValue, self.maxValue)
        self.maxLength = clean_max_length(self.type, self.maxLength)
        return self


class MethodSpec(BaseModel):
    name: str = Field(min_length=1, max_length=50, description="Method name in camelCase only (e.g. getName, calculateTotal). No parameters or return type here.")
    returnType: str = Field(default="void", description="Return type only (e.g. str, int, void). No colon prefix.")
    visibility: Literal["public", "private", "protected", "package"] = Field(default="public", description="UML visibility")
    parameters: List[MethodParameterSpec] = Field(default_factory=list, description="Method parameters, empty if none")
    isAbstract: bool = Field(default=False, description="Whether this is an abstract method.")
    implementationType: Literal["none", "code", "bal", "state_machine", "quantum_circuit"] = Field(
        default="none",
        description="Implementation type (e.g. none, code, bal, state_machine, quantum_circuit)."
    )
    code: Optional[str] = Field(default=None, description="Python implementation code for the method, including the full def statement.")


class SingleClassSpec(BaseModel):
    """A single UML class with attributes and optional methods."""
    className: str = Field(min_length=1, max_length=30, description="Class name in PascalCase, ONE word only (e.g. User, Order, Payment)")
    attributes: List[AttributeSpec] = Field(default_factory=list, description="Class attributes.")
    methods: List[MethodSpec] = Field(default_factory=list, description="Class methods for core domain behavior.")
    isAbstract: bool = Field(default=False, description="Whether this is an abstract class.")
    isEnumeration: bool = Field(default=False, description="Whether this is an enumeration.")


_MULTIPLICITY_RE = re.compile(r"^(\d+|\*)(\.\.(\d+|\*))?$")


def normalize_multiplicity(v) -> str:
    """A multiplicity as BESSER's parser reads it: 1, 0..1, 0..*, 1..* or n..m.

    LLMs write many/N/n/0..n/* and the like, which the BUML multiplicity parser
    rejects: the whole diagram -> BUML conversion aborts and the user sees an
    opaque INTERNAL error. A missing value is 1; an unknown word is 0..*, the
    reading that never invents a mandatory end.
    """
    if v is None:
        return "1"
    s = str(v).strip().lower().replace(" ", "")
    if s in ("", "?"):
        return "1"
    if s in ("*", "n", "many", "0..n", "0..*", "*..*", "n..n", "0..many"):
        return "0..*"
    if s in ("1..n", "1..*", "1..many", "+"):
        return "1..*"
    s = s.replace("..n", "..*").replace("..many", "..*")
    return s if _MULTIPLICITY_RE.match(s) else "0..*"


class RelationshipSpec(BaseModel):
    type: Literal[
        "Association", "Inheritance", "Composition", "Aggregation",
        "Realization", "Dependency",
    ] = Field(default="Association", description="Relationship type (e.g. Association, Inheritance, Composition, Aggregation).")
    source: str = Field(description="Source class name (Inheritance: the SUBCLASS; Composition/Aggregation: the PART)")
    target: str = Field(description="Target class name (Inheritance: the SUPERCLASS; Composition/Aggregation: the WHOLE that owns the part, where the diamond is drawn)")
    sourceMultiplicity: str = Field(default="1", description="Source multiplicity: 1, 0..1, 0..*, or 1..*")
    targetMultiplicity: str = Field(default="*", description="Target multiplicity: 1, 0..1, 0..*, or 1..*")
    name: Optional[str] = Field(default=None, description="Name of the TARGET end (the role the source class navigates by), also used as the relationship name")
    sourceRole: Optional[str] = Field(
        default=None,
        description="Name of the SOURCE end (the role the target class navigates by). "
                    "Name both ends: a blank end falls back to the lowercased class "
                    "name, and those defaults collide across an inheritance hierarchy.",
    )
    associationClass: Optional[str] = Field(
        default=None,
        description="For an Association with per-link attributes, the name of the "
                    "class in classes that owns those attributes. Attach that class "
                    "to this association ONLY, not through two extra associations. "
                    "Null for an ordinary relationship.",
    )

    @field_validator("sourceMultiplicity", "targetMultiplicity", mode="before")
    @classmethod
    def _normalize_multiplicity(cls, v):
        return normalize_multiplicity(v)


class OCLConstraintSpec(BaseModel):
    """A single OCL invariant capturing a business rule the user explicitly stated.

    Used to record constraints that cannot be expressed by multiplicities or
    attribute types alone (uniqueness, multiplicity-beyond-cardinality, value
    ranges). The ``expression`` is a full OCL invariant in BESSER's B-OCL
    syntax (``context <Class> inv [name]: <expression>``).
    """
    context: str = Field(
        description="The PascalCase name of the class this invariant constrains "
                    "(the OCL context class). Must be one of the classes above.",
    )
    expression: str = Field(
        description="A full OCL invariant in B-OCL syntax, e.g. "
                    "'context Speaker inv oneSessionPerSlot: "
                    "self.sessions->forAll(s1, s2 | s1 <> s2 implies s1.timeSlot <> s2.timeSlot)'. "
                    "Capture ONLY rules the user explicitly stated.",
    )
    name: Optional[str] = Field(
        default=None,
        description="Optional short invariant name (e.g. 'oneSessionPerSlot').",
    )


class SystemClassSpec(BaseModel):
    """A complete class diagram with multiple classes and relationships."""
    systemName: str = Field(default="", description="Descriptive system name")
    classes: List[SingleClassSpec] = Field(min_length=1, description="All classes in the system.")
    relationships: List[RelationshipSpec] = Field(default_factory=list, description="Relationships between classes.")
    constraints: List[OCLConstraintSpec] = Field(
        default_factory=list,
        description="OCL invariants for business rules the user EXPLICITLY stated "
                    "(uniqueness of a further attribute, multiplicity-beyond-cardinality, a comparison "
                    "of two attributes). A plain bound on one int or float attribute is that "
                    "attribute's minValue / maxValue, not a constraint. "
                    "Leave EMPTY when the user stated no such rule — never invent constraints.",
    )
    realizations: List[RealizationSpec] = Field(
        default_factory=list,
        description="For each listed requirement the diagram realizes, the elements that realize it. "
                    "EMPTY when no requirements are listed.",
    )

    @model_validator(mode="after")
    def validate_association_classes(self) -> "SystemClassSpec":
        classes = {cls.className: cls for cls in self.classes}
        attached = set()
        for rel in self.relationships:
            name = rel.associationClass
            if name is None:
                continue
            if rel.type != "Association":
                raise ValueError("associationClass must attach to an Association")
            for referenced in (rel.source, rel.target, name):
                if referenced not in classes or classes[referenced].isEnumeration:
                    raise ValueError(f"Association class references unknown/non-class {referenced!r}")
            if name in (rel.source, rel.target) or classes[name].isAbstract:
                raise ValueError("associationClass must be a separate, concrete class")
            if name in attached:
                raise ValueError(f"Association class {name!r} must attach to exactly one association")
            attached.add(name)
        return self


# -- Modification schemas --

# Hallucinated "placeholder" tokens the LLM invents for required name fields it
# has no real value for (e.g. add_class.target.className). Matched
# case-insensitively as a substring so any of these anywhere in the name flags
# it as junk (e.g. "...ClassNamePlaceholderHere",
# "ChatbotHandlerClassNamePlaceholder").
# NOTE: substring-matched, so keep these specific enough not to collide with a
# legitimate domain class name (e.g. a real "Todo" class). Avoid bare tokens
# like "todo"/"tbd"/"xxx".
_PLACEHOLDER_TOKENS = (
    "placeholder",
    "classnamehere",
    "classname here",
    "namehere",
    "yourclassname",
    "yourclass",
    "<name>",
    "<class>",
    "<classname>",
    "enterclassname",
    "insertclassname",
    "exampleclassname",
    "newclassname",
)


def _is_placeholder(value: str | None) -> bool:
    """Return True if *value* looks like a hallucinated placeholder token.

    Case-insensitive substring match against ``_PLACEHOLDER_TOKENS`` so a leak
    like ``RolePermissionAssociationClassNamePlaceholderHere`` or
    ``ChatbotHandlerClassNamePlaceholder`` is caught even when the LLM prefixes
    or suffixes it with a real-looking word.
    """
    if not value or not isinstance(value, str):
        return False
    low = value.strip().lower()
    return any(tok in low for tok in _PLACEHOLDER_TOKENS)


def _clean_name(value: str | None) -> str | None:
    """Strip JSON artifacts (}, ], etc.) and null out hallucinated placeholders.

    First removes trailing JSON syntax the LLM may leak into a name, then nulls
    the value entirely if it matches a placeholder token — so a leak can never
    reach the applied model or the success message.
    """
    if not value:
        return value
    cleaned = re.sub(r'[{}\[\],]+$', '', value).strip() or None
    if _is_placeholder(cleaned):
        return None
    return cleaned


class ClassModificationTarget(BaseModel):
    className: Optional[str] = Field(default=None, description="Target class name")
    attributeName: Optional[str] = Field(default=None, description=(
        "Name of an EXISTING attribute of the class, copied exactly from the current model "
        "(the name only, without its type). Set for modify_attribute, remove_element of an "
        "attribute and promote_attribute; null for add_attribute, whose new name goes in changes.name."
    ))
    methodName: Optional[str] = Field(default=None, description=(
        "Name of an EXISTING method of the class, copied exactly from the current model "
        "(the name only, without parameters or return type). Set for modify_method and "
        "remove_element of a method; null for add_method, whose new name goes in changes.name."
    ))
    constraintName: Optional[str] = Field(default=None, description=(
        "Name of an EXISTING OCL constraint, copied exactly from the 'OCL constraints' list of "
        "the current model (the text before the colon). Set for remove_element of a constraint, "
        "with className = the constraint's context class; null otherwise. Removing a constraint "
        "never removes its class."
    ))
    relationshipName: Optional[str] = Field(default=None, description=(
        "Name of the EXISTING relationship to modify or remove, copied from the quotes in the current model; "
        "its kind (association, composition, inheritance, ...) when it has no name. Never its new name."
    ))
    sourceClass: Optional[str] = Field(default=None, description="Source class for relationship modifications")
    targetClass: Optional[str] = Field(default=None, description="Target class for relationship modifications")
    removeAll: Optional[bool] = Field(
        default=None,
        description=(
            "Removal of a relationship: true only when the user asks to remove EVERY relationship between "
            "sourceClass and targetClass, or, with className alone, every relationship of that class (the class "
            "stays). Never to delete a class."
        ),
    )

    @model_validator(mode='after')
    def strip_json_artifacts(self) -> 'ClassModificationTarget':
        """Remove trailing JSON syntax artifacts from name fields."""
        self.className = _clean_name(self.className)
        self.attributeName = _clean_name(self.attributeName)
        self.methodName = _clean_name(self.methodName)
        self.constraintName = _clean_name(self.constraintName)
        self.relationshipName = _clean_name(self.relationshipName)
        self.sourceClass = _clean_name(self.sourceClass)
        self.targetClass = _clean_name(self.targetClass)
        return self


class ClassModificationChanges(_DigitsSpec):
    name: Optional[str] = Field(default=None, max_length=50, description=(
        "The name being set: for add_attribute / add_method the new member's name, for "
        "modify_attribute / modify_method / modify_class the new name when renaming (null "
        "otherwise), for modify_relationship the new relationship label, for merge_classes the "
        "class that remains. A bare identifier: camelCase for attributes and methods, PascalCase "
        "for classes."
    ))
    type: Optional[str] = Field(default=None, description="New type for attribute/parameter changes")
    visibility: Optional[Literal["public", "private", "protected", "package"]] = None
    returnType: Optional[str] = None
    parameters: Optional[List[MethodParameterSpec]] = None
    relationshipType: Optional[Literal[
        "Association", "Inheritance", "Composition", "Aggregation",
        "Realization", "Dependency",
    ]] = None
    sourceMultiplicity: Optional[str] = Field(default=None, description=(
        "Multiplicity at the sourceClass end: how many sourceClass objects ONE targetClass object has "
        "(1, 0..1, 0..* or 1..*). Give both multiplicities for a new relationship; null leaves it as it is."
    ))
    targetMultiplicity: Optional[str] = Field(default=None, description=(
        "Multiplicity at the targetClass end: how many targetClass objects ONE sourceClass object has "
        "(1, 0..1, 0..* or 1..*). Give both multiplicities for a new relationship; null leaves it as it is."
    ))
    roleName: Optional[str] = Field(
        default=None,
        max_length=50,
        description=(
            "New name for the association END at the TARGET class side (the "
            "role/end name, e.g. 'headedDepartment') for modify_relationship. "
            "Use this — NOT 'name' — when renaming an association end or role; "
            "'name' renames the relationship label itself."
        ),
    )
    sourceRole: Optional[str] = Field(
        default=None,
        max_length=50,
        description=(
            "New name for the association END at the SOURCE class side for modify_relationship: the name "
            "written after 'role' at sourceClass in the current model. roleName is the end at targetClass."
        ),
    )
    className: Optional[str] = Field(default=None, max_length=30, description="Class name in PascalCase for add_class action (ONE word only, e.g. User, Order)")
    attributes: Optional[List[AttributeSpec]] = Field(default=None, description="Attributes for add_class action")
    methods: Optional[List[MethodSpec]] = Field(default=None, description="Methods for add_class action")
    isDerived: Optional[bool] = Field(default=None, description="Set derived status for attribute")
    defaultValue: Optional[str] = Field(default=None, description="Set default value for attribute")
    isOptional: Optional[bool] = Field(default=None, description="Set optional status for attribute")
    isId: Optional[bool] = Field(default=None, description="modify_attribute / add_attribute: true makes the attribute the primary key of its class (at most one per class), false removes that mark. Null leaves it as it is.")
    isExternalId: Optional[bool] = Field(default=None, description="modify_attribute / add_attribute: true marks the attribute as an identifier the user names (natural key: room number, ISBN), false removes that mark. Null leaves it as it is.")
    minValue: Optional[float] = Field(default=None, description="modify_attribute / add_attribute: the inclusive lower bound of an int or float attribute (age must be at least 18 => 18). Whole number on an int attribute. Null leaves it as it is.")
    maxValue: Optional[float] = Field(default=None, description="modify_attribute / add_attribute: the inclusive upper bound of an int or float attribute (capacity at most 8 => 8). Whole number on an int attribute. Null leaves it as it is.")
    maxLength: Optional[int] = Field(default=None, description="modify_attribute / add_attribute: the maximum number of characters of a str attribute (name is at most 50 characters => 50). A whole number of at least 1; 0 removes the maximum length the attribute has. Null leaves it as it is.")
    precision: Optional[int] = Field(default=None, description="modify_attribute / add_attribute: most digits a float attribute has in all; 0 removes precision and scale.")
    scale: Optional[int] = Field(default=None, description="How many of the precision digits come after the point.")
    isAbstract: Optional[bool] = Field(default=None, description="Set abstract status for class")
    implementationType: Optional[Literal["none", "code", "bal", "state_machine", "quantum_circuit"]] = Field(default=None, description="Implementation type for method.")
    code: Optional[str] = Field(default=None, description="Python code for method implementation")
    isEnumeration: Optional[bool] = Field(default=None, description="Set enumeration status for class")
    constraint: Optional[str] = Field(default=None, description="Full BOCL block ('context Class (inv|pre|post) [name]: body') for add_ocl_constraint")
    text: Optional[str] = Field(default=None, description="Plain-language description surfaced when an OCL constraint fails (used by add_ocl_constraint)")

    @field_validator('visibility', 'relationshipType', 'implementationType', mode='before')
    @classmethod
    def _match_word_without_case(cls, v, info):
        """'composition' is Composition. The compact edit form sends these as plain text,
        so there the provider does not enforce the allowed words."""
        words = [w for option in get_args(cls.model_fields[info.field_name].annotation) for w in get_args(option)]
        return next((w for w in words if isinstance(v, str) and w.lower() == v.strip().lower()), v)

    @field_validator('sourceMultiplicity', 'targetMultiplicity', mode='before')
    @classmethod
    def _normalize_set_multiplicity(cls, v):
        """A multiplicity an edit sets is read like one of a new diagram; null leaves it as it is."""
        return None if v is None or not str(v).strip() else normalize_multiplicity(v)

    @field_validator('name', 'className', mode='before')
    @classmethod
    def _null_placeholder_names(cls, v):
        """Null a hallucinated placeholder name BEFORE length validation.

        These fields are length-capped (className at 30 chars); a long leak like
        "ChatbotHandlerClassNamePlaceholder" (34 chars) would otherwise raise a
        max_length ValidationError and fail the whole modification. Running in
        ``mode='before'`` nulls it first so the constraint never sees the junk.
        """
        if isinstance(v, str) and _is_placeholder(v):
            return None
        return v

    @model_validator(mode='after')
    def strip_json_artifacts(self) -> 'ClassModificationChanges':
        """Strip JSON artifacts and null any hallucinated placeholder name.

        Also drops placeholder-named attributes/methods (their ``name`` field
        has min_length=1 so it can't be nulled in place — the whole entry is
        removed instead) so a leak can't survive on a sub-element either.
        """
        self.name = _clean_name(self.name)
        self.className = _clean_name(self.className)
        removes_length = self.maxLength == 0
        self.type, length = split_length(self.type)
        self._read_digits()
        self.maxLength = length if self.maxLength is None else self.maxLength
        # A range is checked against a type only when the change names one; for
        # a change that keeps the attribute's type, the handler checks the
        # bounds against the attribute in the model.
        if self.type is not None and (self.minValue is not None or self.maxValue is not None):
            self.minValue, self.maxValue = clean_value_range(self.type, self.minValue, self.maxValue)
        else:
            self.minValue, self.maxValue = _as_number(self.minValue), _as_number(self.maxValue)
        # Same for a length: checked against the type only when the change names one; a number
        # that is not a whole number of at least 1 is never usable, except 0: it removes the length.
        if removes_length and (self.type is None or is_text_type(self.type)):
            self.maxLength = 0
        elif self.type is not None:
            self.maxLength = clean_max_length(self.type, self.maxLength)
        else:
            self.maxLength = _as_length(self.maxLength)
        if self.attributes:
            self.attributes = [a for a in self.attributes if not _is_placeholder(a.name)]
        if self.methods:
            self.methods = [m for m in self.methods if not _is_placeholder(m.name)]
        return self


class ClassModification(BaseModel):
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
        "Action to perform. Choose carefully:\n"
        "- add_relationship: CONNECT TWO EXISTING classes. Set target.sourceClass "
        "+ target.targetClass + changes.relationshipType. For a Composition or "
        "Aggregation the sourceClass is the PART and the targetClass the WHOLE "
        "('X contains many Y' => sourceClass=Y, targetClass=X). Use for 'add a "
        "composition/aggregation/association between X and Y', 'connect X and Y', "
        "'X has/owns/contains/references/knows a Y' when Y is a CLASS; and for "
        "INHERITANCE: 'X extends Y', 'X is a subclass of Y', 'make X inherit from "
        "Y', 'X and Y both extend Z' (emit ONE add_relationship per child with "
        "relationshipType='Inheritance'). NEVER create new classes for X or Y "
        "when they already exist in the model — link the existing ones.\n"
        "- add_class: ONLY to create a brand-new class that does not exist yet.\n"
        "- add_attribute: add a field to an existing class — use for 'X has a Y' "
        "ONLY when Y is a primitive type (string/int/date/bool), not a class.\n"
        "- add_ocl_constraint: add an OCL constraint to a class.\n"
        "- remove_element of an OCL constraint: set target.constraintName (one "
        "remove_element per constraint); never target.className alone, which "
        "deletes the whole class.\n"
        "- modify_relationship / remove_element / modify_*: change or delete an "
        "existing element."
    ))
    target: ClassModificationTarget
    changes: Optional[ClassModificationChanges] = Field(default=None, description="Changes to apply. Required for all actions except remove_element.")

    @model_validator(mode='after')
    def cap_class_renames(self) -> 'ClassModification':
        """changes.name allows a member's 50 characters; a name it gives a
        class keeps the class cap of 30 (ClassSpec.className)."""
        name = self.changes.name if self.changes else None
        if self.action in ("modify_class", "merge_classes") and name and len(name) > 30:
            raise ValueError(f"class name {name!r} is longer than 30 characters")
        return self

    @model_validator(mode='after')
    def resolve_add_class_name(self) -> 'ClassModification':
        """For add_class, source the real class name and clear junk target.

        The new class name belongs in ``changes.className``; ``target.className``
        is meaningless for add_class (the target is a brand-new class). The LLM
        frequently hallucinates a placeholder there. This validator:

        1. Resolves the real, non-placeholder name from whichever of
           ``changes.className`` / ``target.className`` actually holds it
           (self-consistency: if the name landed only in target, promote it).
        2. Always clears ``target.className`` so a placeholder can never leak
           into the applied model or the success message.

        Field-level cleaning has already nulled obvious placeholders by the time
        this runs, so anything surviving here is treated as a real name.
        """
        if self.action != "add_class":
            return self

        # changes is created lazily so add_class always has somewhere to write
        if self.changes is None:
            self.changes = ClassModificationChanges()

        # Both are already placeholder-cleaned (None if junk). Prefer the
        # canonical location (changes.className); fall back to target.className.
        resolved = self.changes.className or _clean_name(self.target.className)
        self.changes.className = resolved

        # target.className is meaningless for a NEW class — never let it through.
        self.target.className = None
        return self


class ClassModificationResponse(BaseModel):
    modifications: List[ClassModification] = Field(min_length=1, description="List of modifications to apply")


class RecoveredEnumerationSpec(BaseModel):
    """Literals for an enumeration an attribute references but nobody declared.

    ``_declare_referenced_enumerations`` finds the reference deterministically;
    only the NAMING of the literals needs language, because a specification
    writes a state as "the guests have not arrived yet" rather than
    NOT_ARRIVED.
    """
    typeName: str = Field(description="The referenced type name, echoed back exactly.")
    literals: List[str] = Field(
        description="The values this attribute is restricted to, in the order "
                    "the specification lists them, as UPPER_SNAKE_CASE "
                    "identifiers. EMPTY when the specification does not "
                    "restrict it to a fixed set — never invent values.",
    )


class RecoveredEnumerationsSpec(BaseModel):
    """One entry per referenced-but-undeclared type."""
    enumerations: List[RecoveredEnumerationSpec] = Field(default_factory=list)


class SeveralParentsSpec(BaseModel):
    """Which way round the inheritance of a class with several superclasses is."""
    specialKinds: List[str] = Field(
        default_factory=list,
        description="The asked-about names that are a special kind of EVERY class listed beside them, echoed "
                    "back exactly. A name whose listed classes are kinds of IT is left out.",
    )
