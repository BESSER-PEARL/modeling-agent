"""Pydantic schemas for Class Diagram structured outputs.

Field descriptions are used by OpenAI Structured Outputs to guide generation.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from schemas.requirements import RealizationSpec


class MethodParameterSpec(BaseModel):
    name: str = Field(min_length=1, max_length=50, description="Parameter name in camelCase")
    type: str = Field(
        default="String", description="Parameter type: String, int, boolean, float, Date, or a custom class name"
    )


class AttributeSpec(BaseModel):
    name: str = Field(min_length=1, max_length=50, description="Attribute name in camelCase")
    type: str | None = Field(
        default=None,
        description="Data type: a PRIMITIVE (String, int, bool, float, Date, datetime) or an ENUM name only. Do NOT use another class as an attribute type — model 'X has a Y' (Y is a class) as a relationship, not an attribute. Null for enum literals.",
    )
    visibility: Literal["public", "private", "protected", "package"] = Field(
        default="public", description="UML visibility"
    )
    isDerived: bool = Field(default=False, description="Whether this is a derived/computed attribute.")
    defaultValue: str | None = Field(default=None, description="Default value for the attribute.")
    isOptional: bool = Field(default=False, description="Whether this attribute is optional/nullable.")
    isExternalId: bool = Field(
        default=False,
        description="True only when the user states or clearly implies that this attribute identifies the object (says it identifies it, is unique or is used to look it up, or names it as the thing's own code, number or reference: room number, ISBN). False when the user said nothing of the kind. Usually ONE per class: the flagged attributes of a class together form its key, so two flags make the values unique only as a pair.",
    )
    isId: bool = Field(
        default=False,
        description="True only when the user explicitly asks for this attribute to be the primary key (the id). At most ONE per class. False otherwise; a natural identifier the user names (room number, ISBN) is isExternalId, not isId.",
    )


class MethodSpec(BaseModel):
    name: str = Field(
        min_length=1,
        max_length=50,
        description="Method name in camelCase only (e.g. getName, calculateTotal). No parameters or return type here.",
    )
    returnType: str = Field(default="void", description="Return type only (e.g. str, int, void). No colon prefix.")
    visibility: Literal["public", "private", "protected", "package"] = Field(
        default="public", description="UML visibility"
    )
    parameters: list[MethodParameterSpec] = Field(default_factory=list, description="Method parameters, empty if none")
    isAbstract: bool = Field(default=False, description="Whether this is an abstract method.")
    implementationType: Literal["none", "code", "bal", "state_machine", "quantum_circuit"] = Field(
        default="none", description="Implementation type (e.g. none, code, bal, state_machine, quantum_circuit)."
    )
    code: str | None = Field(
        default=None, description="Python implementation code for the method, including the full def statement."
    )


class SingleClassSpec(BaseModel):
    """A single UML class with attributes and optional methods."""

    className: str = Field(
        min_length=1, max_length=30, description="Class name in PascalCase, ONE word only (e.g. User, Order, Payment)"
    )
    attributes: list[AttributeSpec] = Field(default_factory=list, description="Class attributes.")
    methods: list[MethodSpec] = Field(default_factory=list, description="Class methods for core domain behavior.")
    isAbstract: bool = Field(default=False, description="Whether this is an abstract class.")
    isEnumeration: bool = Field(default=False, description="Whether this is an enumeration.")


_MULTIPLICITY_RE = re.compile(r"^(\d+|\*)(\.\.(\d+|\*))?$")


class RelationshipSpec(BaseModel):
    type: Literal[
        "Association",
        "Inheritance",
        "Composition",
        "Aggregation",
        "Realization",
        "Dependency",
    ] = Field(
        default="Association",
        description="Relationship type (e.g. Association, Inheritance, Composition, Aggregation).",
    )
    source: str = Field(description="Source class name (Inheritance: the SUBCLASS; Composition/Aggregation: the PART)")
    target: str = Field(
        description="Target class name (Inheritance: the SUPERCLASS; Composition/Aggregation: the WHOLE that owns the part, where the diamond is drawn)"
    )
    sourceMultiplicity: str = Field(default="1", description="Source multiplicity: 1, 0..1, 0..*, or 1..*")
    targetMultiplicity: str = Field(default="*", description="Target multiplicity: 1, 0..1, 0..*, or 1..*")
    name: str | None = Field(
        default=None,
        description="Name of the TARGET end (the role the source class navigates by), also used as the relationship name",
    )
    sourceRole: str | None = Field(
        default=None,
        description="Name of the SOURCE end (the role the target class navigates by). "
        "Name both ends: a blank end falls back to the lowercased class "
        "name, and those defaults collide across an inheritance hierarchy.",
    )
    associationClass: str | None = Field(
        default=None,
        description="For an Association with per-link attributes, the name of the "
        "class in classes that owns those attributes. Attach that class "
        "to this association ONLY, not through two extra associations. "
        "Null for an ordinary relationship.",
    )

    @field_validator("sourceMultiplicity", "targetMultiplicity", mode="before")
    @classmethod
    def _normalize_multiplicity(cls, v):
        # LLMs emit many/N/n/0..n/* etc. which the BUML multiplicity parser
        # rejects, breaking export. Map them to accepted forms (1, 0..1, 0..*,
        # 1..*) and pass valid values through.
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
        # Anything still outside the grammar ("several", "oneormore") aborts
        # the whole diagram->BUML conversion in BESSER's multiplicity parser,
        # surfacing to the user as an opaque INTERNAL error. 0..* is the safe
        # reading of an unknown word: it never invents a mandatory end.
        return s if _MULTIPLICITY_RE.match(s) else "0..*"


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
    name: str | None = Field(
        default=None,
        description="Optional short invariant name (e.g. 'oneSessionPerSlot').",
    )


class SystemClassSpec(BaseModel):
    """A complete class diagram with multiple classes and relationships."""

    systemName: str = Field(default="", description="Descriptive system name")
    classes: list[SingleClassSpec] = Field(min_length=1, description="All classes in the system.")
    relationships: list[RelationshipSpec] = Field(default_factory=list, description="Relationships between classes.")
    constraints: list[OCLConstraintSpec] = Field(
        default_factory=list,
        description="OCL invariants for business rules the user EXPLICITLY stated "
        "(uniqueness, multiplicity-beyond-cardinality, value ranges). "
        "Leave EMPTY when the user stated no such rule — never invent constraints.",
    )
    realizations: list[RealizationSpec] = Field(
        default_factory=list,
        description="For each listed requirement the diagram realizes, the elements that realize it. "
        "EMPTY when no requirements are listed.",
    )

    @model_validator(mode="after")
    def validate_association_classes(self) -> SystemClassSpec:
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
    cleaned = re.sub(r"[{}\[\],]+$", "", value).strip() or None
    if _is_placeholder(cleaned):
        return None
    return cleaned


class ClassModificationTarget(BaseModel):
    className: str | None = Field(default=None, description="Target class name")
    attributeName: str | None = Field(
        default=None,
        description=(
            "Name of an EXISTING attribute of the class, copied exactly from the current model "
            "(the name only, without its type). Set for modify_attribute, remove_element of an "
            "attribute and promote_attribute; null for add_attribute, whose new name goes in changes.name."
        ),
    )
    methodName: str | None = Field(
        default=None,
        description=(
            "Name of an EXISTING method of the class, copied exactly from the current model "
            "(the name only, without parameters or return type). Set for modify_method and "
            "remove_element of a method; null for add_method, whose new name goes in changes.name."
        ),
    )
    constraintName: str | None = Field(
        default=None,
        description=(
            "Name of an EXISTING OCL constraint, copied exactly from the 'OCL constraints' list of "
            "the current model (the text before the colon). Set for remove_element of a constraint, "
            "with className = the constraint's context class; null otherwise. Removing a constraint "
            "never removes its class."
        ),
    )
    sourceClass: str | None = Field(default=None, description="Source class for relationship modifications")
    targetClass: str | None = Field(default=None, description="Target class for relationship modifications")

    @model_validator(mode="after")
    def strip_json_artifacts(self) -> ClassModificationTarget:
        """Remove trailing JSON syntax artifacts from name fields."""
        self.className = _clean_name(self.className)
        self.attributeName = _clean_name(self.attributeName)
        self.methodName = _clean_name(self.methodName)
        self.constraintName = _clean_name(self.constraintName)
        self.sourceClass = _clean_name(self.sourceClass)
        self.targetClass = _clean_name(self.targetClass)
        return self


class ClassModificationChanges(BaseModel):
    name: str | None = Field(
        default=None,
        max_length=50,
        description=(
            "The name being set: for add_attribute / add_method the new member's name, for "
            "modify_attribute / modify_method / modify_class the new name when renaming (null "
            "otherwise), for modify_relationship the new relationship label, for merge_classes the "
            "class that remains. A bare identifier: camelCase for attributes and methods, PascalCase "
            "for classes."
        ),
    )
    type: str | None = Field(default=None, description="New type for attribute/parameter changes")
    visibility: Literal["public", "private", "protected", "package"] | None = None
    returnType: str | None = None
    parameters: list[MethodParameterSpec] | None = None
    relationshipType: (
        Literal["Association", "Inheritance", "Composition", "Aggregation", "Realization", "Dependency"] | None
    ) = None
    sourceMultiplicity: str | None = None
    targetMultiplicity: str | None = None
    roleName: str | None = Field(
        default=None,
        max_length=50,
        description=(
            "New name for the association END at the TARGET class side (the "
            "role/end name, e.g. 'headedDepartment') for modify_relationship. "
            "Use this — NOT 'name' — when renaming an association end or role; "
            "'name' renames the relationship label itself."
        ),
    )
    className: str | None = Field(
        default=None,
        max_length=30,
        description="Class name in PascalCase for add_class action (ONE word only, e.g. User, Order)",
    )
    attributes: list[AttributeSpec] | None = Field(default=None, description="Attributes for add_class action")
    methods: list[MethodSpec] | None = Field(default=None, description="Methods for add_class action")
    isDerived: bool | None = Field(default=None, description="Set derived status for attribute")
    defaultValue: str | None = Field(default=None, description="Set default value for attribute")
    isOptional: bool | None = Field(default=None, description="Set optional status for attribute")
    isId: bool | None = Field(
        default=None,
        description="modify_attribute / add_attribute: true makes the attribute the primary key of its class (at most one per class), false removes that mark. Null leaves it as it is.",
    )
    isExternalId: bool | None = Field(
        default=None,
        description="modify_attribute / add_attribute: true marks the attribute as an identifier the user names (natural key: room number, ISBN), false removes that mark. Null leaves it as it is.",
    )
    isAbstract: bool | None = Field(default=None, description="Set abstract status for class")
    implementationType: Literal["none", "code", "bal", "state_machine", "quantum_circuit"] | None = Field(
        default=None, description="Implementation type for method."
    )
    code: str | None = Field(default=None, description="Python code for method implementation")
    isEnumeration: bool | None = Field(default=None, description="Set enumeration status for class")
    constraint: str | None = Field(
        default=None, description="Full BOCL block ('context Class (inv|pre|post) [name]: body') for add_ocl_constraint"
    )
    text: str | None = Field(
        default=None,
        description="Plain-language description surfaced when an OCL constraint fails (used by add_ocl_constraint)",
    )

    @field_validator("name", "className", mode="before")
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

    @model_validator(mode="after")
    def strip_json_artifacts(self) -> ClassModificationChanges:
        """Strip JSON artifacts and null any hallucinated placeholder name.

        Also drops placeholder-named attributes/methods (their ``name`` field
        has min_length=1 so it can't be nulled in place — the whole entry is
        removed instead) so a leak can't survive on a sub-element either.
        """
        self.name = _clean_name(self.name)
        self.className = _clean_name(self.className)
        if self.attributes:
            self.attributes = [a for a in self.attributes if not _is_placeholder(a.name)]
        if self.methods:
            self.methods = [m for m in self.methods if not _is_placeholder(m.name)]
        return self


class ClassModification(BaseModel):
    action: Literal[
        "add_class",
        "modify_class",
        "add_attribute",
        "modify_attribute",
        "add_method",
        "modify_method",
        "add_relationship",
        "modify_relationship",
        "remove_element",
        "extract_class",
        "split_class",
        "merge_classes",
        "promote_attribute",
        "add_enum",
        "add_ocl_constraint",
    ] = Field(
        description=(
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
        )
    )
    target: ClassModificationTarget
    changes: ClassModificationChanges | None = Field(
        default=None, description="Changes to apply. Required for all actions except remove_element."
    )

    @model_validator(mode="after")
    def cap_class_renames(self) -> ClassModification:
        """changes.name allows a member's 50 characters; a name it gives a
        class keeps the class cap of 30 (ClassSpec.className)."""
        name = self.changes.name if self.changes else None
        if self.action in ("modify_class", "merge_classes") and name and len(name) > 30:
            raise ValueError(f"class name {name!r} is longer than 30 characters")
        return self

    @model_validator(mode="after")
    def resolve_add_class_name(self) -> ClassModification:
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
    modifications: list[ClassModification] = Field(min_length=1, description="List of modifications to apply")


class RecoveredEnumerationSpec(BaseModel):
    """Literals for an enumeration an attribute references but nobody declared.

    ``_declare_referenced_enumerations`` finds the reference deterministically;
    only the NAMING of the literals needs language, because a specification
    writes a state as "the guests have not arrived yet" rather than
    NOT_ARRIVED.
    """

    typeName: str = Field(description="The referenced type name, echoed back exactly.")
    literals: list[str] = Field(
        description="The values this attribute is restricted to, in the order "
        "the specification lists them, as UPPER_SNAKE_CASE "
        "identifiers. EMPTY when the specification does not "
        "restrict it to a fixed set — never invent values.",
    )


class RecoveredEnumerationsSpec(BaseModel):
    """One entry per referenced-but-undeclared type."""

    enumerations: list[RecoveredEnumerationSpec] = Field(default_factory=list)
