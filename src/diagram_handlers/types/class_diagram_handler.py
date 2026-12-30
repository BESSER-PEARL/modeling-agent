"""
Class Diagram Handler
Handles generation of UML Class Diagrams
"""

import copy
import json
import logging
import re
import unicodedata
from difflib import SequenceMatcher, get_close_matches
from typing import Dict, Any, FrozenSet, List, Optional, Sequence, Tuple

from ..core.base_handler import (
    BaseDiagramHandler,
    LLMPredictionError,
    ModelRefusal,
    NOTHING_TO_DO,
    ReplyNow,
    _after_transport_retries,
    record_rename,
    SINGLE_CLASS_REQUIRED,
    SINGLE_CLASS_OPTIONAL,
)
from ..core.existing_links import ExistingLinks, element_ids, link_end, link_key, links_between
from .class_edit_checks import ClassEditChecks, WrongEdit, rename_in_rule
from .class_diagram_requirements import (
    REALIZATION_TOKENS_PER_REQUIREMENT,
    class_realizable,
    extract_requirements,
    extraction_model,
    resolve_realizations,
)
from common.errors import ErrorCode, OutputTruncated, classify_error, non_recoverable_cause, partial_result_reason
from common.settings import AgentSettings
from llm.model_config import MODEL_GENERATION_LARGE, MODEL_GENERATION_SMALL, MODEL_REASONING
from prompts import class_diagram as class_prompts
from schemas import SystemClassSpec, ClassModificationResponse
from schemas.class_diagram import (
    MAX_PRECISION, MAX_SCALE, RecoveredEnumerationsSpec, SeveralParentsSpec, clean_max_length, clean_value_range,
    digits_problem, is_decimal_type, is_text_type, stated_digits_problem,
)
from schemas.compact_class_modification import CompactClassModificationResponse, expand_compact_modifications
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactSystemClassSpec,
    expand_compact_spec,
)
from utilities.model_context import (
    OCL_HEADER_RE, detailed_model_summary, enum_value_name, ocl_constraint_blocks, relationship_kind,
)
from utilities.model_utils import model_has_elements
from utilities.whole_part import is_reversed_composition, orient_composition_spec, whole_part_kind
from protocol.actions import Action, assistant_message, inject_complete_system

logger = logging.getLogger(__name__)

# What else a relationship of a kind is called.
_KIND_ALIASES = {
    "inheritance": ("generalization", "extends", "realization"),
    "directed association": ("association",),
    "composition": ("association",),
    "aggregation": ("association",),
}

# Compact structured output for complete-system generation: same model, same
# modeling rules, ~2.4x faster (see schemas/compact_class_diagram.py). Kill switch for rollback without a code
# change: BESSER_AGENT_COMPACT_SPEC=0.
COMPACT_SPEC_ENABLED = AgentSettings().compact_spec


# ---------------------------------------------------------------------------
# Duplicate association-end repair (deterministic — no LLM)
# ---------------------------------------------------------------------------
# The BESSER metamodel rejects a class with two association ends of the same
# name; the editor's validate-and-repair loop forwards that error verbatim in
# an "[auto-fix]" repair request. The LLM modification schema historically had
# no field for END/role names, so the model "fixed" it by renaming the
# relationship LABEL — a no-op for validation — and then claimed success.
# These constants + the ClassDiagramHandler._*duplicate_end* helpers repair the
# duplicate deterministically in the diagram-JSON shape the frontend applies
# (modify_relationship + changes.roleName → rel.target.role).

# Matches the metamodel's exact error copy (structural.py raises it; the
# validation endpoint and the editor forward it unchanged).
_DUP_END_ERROR_RE = re.compile(
    r"[Tt]he class '(?P<cls>[^']+)' cannot have two association ends "
    r"with the same name: '(?P<end>[^']+)'"
)

# Editor relationship types that create association ends (mirror of the
# backend converter's handling in class_diagram_processor.py).
_ASSOCIATION_END_REL_TYPES = frozenset({
    "ClassBidirectional", "ClassUnidirectional",
    "ClassComposition", "ClassAggregation",
})
_INHERITANCE_REL_TYPES = frozenset({"ClassInheritance"})

# Editor element types that can own association ends.
_CLASS_ELEMENT_TYPES = frozenset({"Class", "AbstractClass", "Interface"})

# A name that is safe as a BUML / generated-code identifier: it starts with a
# letter or underscore and contains only letters, digits, and underscores.
# Anything else — hyphens, spaces, dots, slashes — makes the metamodel reject
# the element during validation. For a CLASS name that rejection is
# unrecoverable for the editor's auto-fix loop: it emits a "rename X" repair,
# but X was never accepted as a class, so the modify handler can't find it and
# the loop spins. Sanitizing the name before it reaches the canvas prevents the
# loop.
_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _provider_rejected(error: Optional[BaseException]) -> bool:
    """Whether *error*'s cause chain holds a 4xx provider response (an unknown model id, an unprocessable request)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        status = getattr(error, "status_code", None)
        if isinstance(status, int) and 400 <= status < 500:
            return True
        error = error.__cause__ or error.__context__
    return False


def _was_unreadable(error: LLMPredictionError) -> bool:
    """Whether the call failed because its answer could not be read (or was cut off), not a refusal or a provider error."""
    # Bad JSON and an answer outside the schema (json, pydantic) are ValueErrors, no provider error is one;
    # an empty answer comes without a cause.
    return not isinstance(error, ModelRefusal) and isinstance(error.__cause__, (ValueError, OutputTruncated, type(None)))


class _EditForm:
    """The form edits are asked for in, for one request: ``compact`` turns false for good after an unreadable answer."""

    def __init__(self, compact: bool) -> None:
        self.compact = compact


class ClassDiagramHandler(ClassEditChecks, BaseDiagramHandler):
    """Handler for Class Diagram generation"""

    _LLM_FAILURE_CODE = "llm_failure"
    _MODIFY_FAILURE_CODE = "llm_failure"

    def get_diagram_type(self) -> str:
        return "ClassDiagram"

    def get_system_prompt(self) -> str:
        return class_prompts.SYSTEM_PROMPT

    def _get_system_generation_prompt(self) -> str:
        """Return the system prompt for complete class diagram generation."""
        return class_prompts.SYSTEM_GENERATION_PROMPT

    def _prepare_system(self, user_request: str, existing_model: Dict[str, Any] = None, **kwargs) -> str:
        return self._get_system_generation_prompt()

    def _build_system(
        self,
        user_request: str,
        existing_model: Dict[str, Any] = None,
        raw_request: Optional[str] = None,
        *,
        prepared=None,
        record_requirements: bool = False,
        new_project: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a complete class diagram with two-pass structured outputs, domain patterns
        and a validation-feedback loop.

        ``raw_request`` is the original user message before context enrichment
        (conversation history / workspace block); it drives the fast-path
        length check and keeps the reasoning prompt lean. Falls back to the
        full ``user_request`` when not provided. ``record_requirements`` is True
        when the project records traces, the only place the requirements go.
        ``new_project`` is True when every diagram of the project is empty:
        only then are enumeration literals respelled.
        """

        system_prompt = prepared

        # The requirements the user's own words state, listed in the structured
        # pass only so it can report what realizes each one. None when the project
        # records no traces and none without those words (an enriched or synthesized
        # request has nothing to quote). A short request is extracted too: one of
        # 70 characters can state four requirements.
        requirements = (
            extract_requirements(self, raw_request)
            if record_requirements and raw_request and raw_request.strip()
            else []
        )
        # Only the kinds a class diagram realizes are listed; each listed one
        # adds a realizations entry to the reply, so it adds to its budget.
        listed = class_realizable(requirements)
        if listed:
            user_request += class_prompts.requirements_block(listed)
        schema = CompactSystemClassSpec if COMPACT_SPEC_ENABLED else SystemClassSpec
        max_tokens = self._structured_max_tokens(schema) + REALIZATION_TOKENS_PER_REQUIREMENT * len(listed)

        # --- Two-pass structured: reason first, then produce validated Pydantic model ---
        # The reasoning prompt uses the raw request only; the enriched
        # context (history + workspace block) reaches the structured pass
        # via ``user_request`` exactly once.
        reasoning_prompt = class_prompts.reasoning_prompt(raw_request or user_request)

        # Complete-system generation is where diagram quality is the
        # product → LARGE tier; reasoning pass on the REASONING tier.
        if COMPACT_SPEC_ENABLED:
            parsed = self.predict_two_pass_structured(
                user_request=user_request,
                system_prompt=system_prompt + COMPACT_ENCODING_RULES,
                reasoning_prompt=reasoning_prompt,
                response_schema=CompactSystemClassSpec,
                raw_request=raw_request,
                model=MODEL_GENERATION_LARGE,
                reasoning_model=MODEL_REASONING,
                max_tokens=max_tokens,
            )
            # Deterministic expansion back to the canonical spec — guards,
            # layout, and the frontend payload below are untouched.
            parsed = expand_compact_spec(parsed)
        else:
            parsed = self.predict_two_pass_structured(
                user_request=user_request,
                system_prompt=system_prompt,
                reasoning_prompt=reasoning_prompt,
                response_schema=SystemClassSpec,
                raw_request=raw_request,
                model=MODEL_GENERATION_LARGE,
                reasoning_model=MODEL_REASONING,
                max_tokens=max_tokens,
            )
        system_spec = parsed.model_dump()
        # Resolved against the final spec below, after every guard; never part
        # of the systemSpec the editor converts.
        claimed_realizations = system_spec.pop("realizations", [])

        # Guard (runs first): rewrite any class/enum/member name that isn't a
        # valid identifier (hyphens, spaces, …). An invalid CLASS name fails
        # metamodel validation and sends the editor's auto-fix loop into an
        # unrecoverable spin (it can't rename a class that was never accepted).
        # Fixing names here — and every reference to them — keeps the rest of
        # the pipeline and the injected model clean.
        self._sanitize_identifier_names(system_spec)

        # Guard: never ship a relationship whose endpoint is an enumeration.
        # Rewrite any such relationship into an enum-typed attribute on the
        # non-enum side (or drop it). Enums are attribute types, not related.
        self._rewrite_enum_relationships(system_spec)

        # Guard: an attribute may reference an enumeration the model
        # forgot to declare. Declare it from the user's own words, BEFORE
        # the guard below, which would otherwise read the reference as a
        # hallucinated type and coerce it to String — losing the closed
        # value set.
        self._declare_referenced_enumerations(
            system_spec, raw_request or user_request)

        # Guard: never ship an attribute whose TYPE names another class.
        # The deterministic code generators only handle primitive + enum
        # attribute types; a class-typed attribute crashes them and forces
        # the expensive LLM-from-scratch fallback. Rewrite it into an
        # association (or coerce an unknown type to String).
        self._rewrite_class_typed_attributes(system_spec)

        # Guard: an abstract base declared as the CHILD of its own
        # subclasses. Runs before every guard that reads the direction of
        # the hierarchy: the foreign-key guard next and the shadow-strip.
        self._fix_inverted_inheritance(system_spec, raw_request or user_request)

        # Guard: an id attribute beside the association that stores the same
        # reference (Order.customerId). The generated backend would define
        # the foreign key twice.
        self._rewrite_foreign_key_attributes(system_spec, raw_request or user_request)

        # Guard: a label naming BOTH ends ("contact / bookingsAsContact")
        # becomes a name plus a sourceRole. A name with a space fails the
        # editor's class-diagram quality check and blocks GUI generation.
        # Must run before the merge, which uses the recovered source role
        # to spot one fact stated from both sides.
        self._split_dual_role_names(system_spec)

        # Guard: the whole of a composition is its TARGET end (the editor's
        # diamond end, BUML's composite end). A composition stated whole ->
        # part ("Brand -> BrandURL", BrandURL 0..*) drew the diamond on the
        # part and generated the ownership backwards (BESSER-PEARL/BESSER#746).
        # Runs before the naming guards, which read the final orientation.
        self._fix_reversed_compositions(system_spec)

        # Guard: an association class is attached to ONE association; it
        # must not ALSO be joined to that association's endpoints by
        # ordinary associations. SQLAlchemyGenerator derives the link
        # table's FK columns from the ATTACHED association's end names
        # ("bookings" -> bookings_id) and the ordinary association's
        # relationship() from its OWN end name ("booking" -> booking_id),
        # so the two disagree and the generated sql_alchemy.py raises
        # AttributeError on import - the app is dead before the agent
        # writes a line. The system prompt already forbids these extra
        # links; this makes it deterministic.
        self._drop_redundant_association_class_links(system_spec)

        # Guard: one fact stated twice becomes one relationship. A request
        # phrased from both sides ("a booking produces a bill" / "a bill is
        # raised against a booking") makes the LLM emit two links for the
        # same association, which lands as two foreign keys to the same
        # partner and a create schema demanding two ids for one link.
        # Must run before the naming/orientation guards below, which would
        # otherwise paper over the duplicate with a "_1" suffix.
        self._merge_redundant_parallel_associations(system_spec)

        # Two relationships may carry the same name: it is the role of the
        # target end, and "customer" reached from Order and from Review is two
        # ends of two classes. BESSER numbers the association names itself;
        # renaming one here ("reviewCustomer") broke every rule that reads it.

        # Guard: no class may end up with two association ends of the same
        # name once this spec is injected (the recurring "cannot have two
        # association ends with the same name" validation error on rich
        # models). Reorients/renames colliding relationships using the
        # exact end-name derivation the validator applies.
        renamed_ends = self._ensure_unique_association_ends(system_spec)

        # Guard: isAbstract on a LEAF rather than the base. An abstract leaf
        # cannot be instantiated, so the app cannot create that entity at all.
        self._fix_misplaced_abstract(system_spec)

        # Guard: a subclass must not redefine an attribute an ancestor
        # already declares (BUML validates attribute shadowing; the LLM
        # loves stamping id/createdAt/updatedAt on EVERY class, including
        # subclasses of a base that already has them). Strip the shadowed
        # copies deterministically. Method OVERRIDES are left alone —
        # overriding is legitimate OO.
        self._strip_shadowed_attributes(system_spec)

        # Guard: no surrogate id attribute. The generators give every class
        # its own primary key, and the spec cannot mark an identifier.
        self._strip_surrogate_ids(
            system_spec.get("classes"), raw_request or user_request,
            self._member_references(system_spec))

        # Guard: BUML rejects decorated type tokens the LLM sometimes
        # emits ('str?', 'int?'). Normalize them: on an attribute the '?'
        # means optional (strip it, set isOptional); on a parameter or
        # return type it is stripped outright — the metamodel has no
        # optional parameters.
        self._sanitize_member_types(system_spec)

        # Guard: one naming style per enumeration ('reviewer', 'PCMember'
        # side by side reads as two vocabularies in every dropdown). Only in
        # an empty project: elsewhere a screen, object, state machine or the
        # stored data may name a literal, and none of them would follow.
        renamed_literals = {
            f"{enum}.{old}": f"{enum}.{new}"
            for enum, changed in self._unify_enum_literal_style(
                system_spec, self._member_references(system_spec)).items()
            for old, new in changed.items()
        } if new_project and not model_has_elements(existing_model) else {}
        for realization in claimed_realizations:
            if renamed_literals and isinstance(realization, dict) and isinstance(realization.get("elements"), list):
                realization["elements"] = [renamed_literals.get(e, e) for e in realization["elements"]]

        # Guard: no set of classes may each need the other to exist first.
        # An "at least one" bound facing a link's mandatory back-reference
        # (Booking 1..* BookedRoom, BookedRoom 1 Booking) makes both create
        # schemas demand the other's id, so the generated API can construct
        # neither. Relax one end per cycle and keep the rule as an OCL
        # invariant. Runs after the orientation/naming guards so the
        # invariant navigates the end by its final name.
        relaxations = self._break_mandatory_cycles(system_spec)

        # Drop any OCL constraint whose context isn't a real class in the
        # spec (the LLM occasionally references a class it didn't create).
        self._validate_constraints(system_spec)
        mismatched = self._mismatched_constraints(system_spec)
        if mismatched:
            logger.info(
                "[ClassDiagram] %d OCL constraint(s) do not fit the diagram: %s",
                len(mismatched), ", ".join(str(c.get("name")) for c in mismatched)[:200],
            )

        logger.info(
            f"[ClassDiagram] Structured system spec: "
            f"{len(system_spec.get('classes', []))} classes, "
            f"{len(system_spec.get('relationships', []))} relationships"
        )

        # The editor arranges the diagram: drop positions the LLM made up.
        for cls in system_spec.get("classes", []):
            cls.pop("position", None)

        digit_notes = self._keep_new_digits_valid(system_spec.get("classes", []))
        message = " ".join([self._build_system_message(
            system_spec, relaxations, renamed=renamed_ends, mismatched=mismatched), *digit_notes])

        # The editor records the extraction in the project trace (a call to
        # requirementsModel) and links each requirement to the elements that
        # realize it.
        requirement_fields = {}
        if requirements:
            requirement_fields = {
                "requirements": requirements,
                "realizations": resolve_realizations(
                    claimed_realizations, system_spec, {r["id"] for r in listed}),
                "requirementsModel": extraction_model(self),
            }

        # The matching frontend converter persists constraints as OCL
        # boxes/links and associationClass attachments as ClassLinkRel.
        # Keep this wire contract aligned with websocket_protocol.rst.
        return inject_complete_system(system_spec, self.get_diagram_type(), message, **requirement_fields)

    def _system_failure_reply(self, exc, user_request, existing_model, **kwargs) -> Dict[str, Any]:
        if isinstance(exc, ModelRefusal):
            # The incremental fallback would re-send the same request.
            return self._error_response(exc.user_message(), code="model_refusal", retryable=False)
        # Cut off after the concise retry, on any provider: per-class calls would build it unconnected.
        if classify_error(exc) == ErrorCode.OUTPUT_TRUNCATED:
            return self._error_response(
                "That diagram is too large to build in one go, so your current diagram is unchanged. "
                "Ask for part of it first, then add the rest.",
                code=ErrorCode.OUTPUT_TRUNCATED.value,
            )
        # Rate-limit / auth / bad-request: the per-class
        # fallback would repeat the failing call up to 11 times and hide
        # the error the caller turns into the "add your API key" prompt.
        provider_error = non_recoverable_cause(exc)
        if provider_error is not None:
            raise provider_error from None
        # An outage the client already retried, or a request the provider
        # rejected (4xx): per-class calls fail the same way.
        if _after_transport_retries(exc) or _provider_rejected(exc):
            return super()._system_failure_reply(exc, user_request, existing_model, **kwargs)
        return self._incremental_system_fallback(
            user_request, existing_model, raw_request=kwargs.get("raw_request"), failure=exc,
        )

    def _system_crash_reply(self, exc, user_request, existing_model, **kwargs) -> Dict[str, Any]:
        provider_error = non_recoverable_cause(exc)
        if provider_error is not None:
            raise provider_error from None
        return super()._system_crash_reply(exc, user_request, existing_model, **kwargs)

    # ------------------------------------------------------------------
    # Enum-relationship guard
    # ------------------------------------------------------------------

    @staticmethod
    def _to_camel_case(name: str) -> str:
        """Lowercase the first character so an enum's PascalCase name becomes a
        sensible camelCase attribute name (TaskStatus -> taskStatus)."""
        if not name:
            return name
        return name[0].lower() + name[1:]

    def _rewrite_enum_relationships(self, system_spec: Dict[str, Any]) -> None:
        """Remove relationships whose endpoint is an enumeration, converting each
        into an enum-typed attribute on the non-enum class.

        A class must never have a relationship (Association, Composition, etc.)
        to an Enumeration — the enum belongs as an attribute *type*. The LLM
        occasionally emits such a relationship anyway (e.g. Task --> TaskStatus
        instead of Task.status : TaskStatus). This guard rewrites those into an
        attribute on the non-enum side typed as the enum's name. When neither
        side is a real (non-enum) class, the relationship is dropped.

        Mutates *system_spec* in place. No-op when there are no enum endpoints.
        """
        classes = system_spec.get("classes")
        relationships = system_spec.get("relationships")
        if not isinstance(classes, list) or not isinstance(relationships, list):
            return

        # Map class name -> spec, and the set of enum class names.
        class_by_name: Dict[str, Dict[str, Any]] = {}
        enum_names: set[str] = set()
        for cls in classes:
            if not isinstance(cls, dict):
                continue
            name = cls.get("className")
            if not isinstance(name, str) or not name:
                continue
            class_by_name[name] = cls
            if cls.get("isEnumeration"):
                enum_names.add(name)

        if not enum_names:
            return

        kept: List[Dict[str, Any]] = []
        rewritten = 0
        dropped = 0
        for rel in relationships:
            if not isinstance(rel, dict):
                kept.append(rel)
                continue
            source = rel.get("source")
            target = rel.get("target")
            src_is_enum = source in enum_names
            tgt_is_enum = target in enum_names

            if not src_is_enum and not tgt_is_enum:
                kept.append(rel)
                continue

            # The enum endpoint and the (hopefully non-enum) other endpoint.
            enum_name = source if src_is_enum else target
            other_name = target if src_is_enum else source

            owner = class_by_name.get(other_name)
            # Only attach an attribute when the other side is a real, non-enum
            # class. enum<->enum (or unknown) relationships are simply dropped.
            if owner is not None and other_name not in enum_names:
                attrs = owner.setdefault("attributes", [])
                if not isinstance(attrs, list):
                    attrs = []
                    owner["attributes"] = attrs
                attr_name = self._to_camel_case(enum_name)
                already = any(
                    isinstance(a, dict) and a.get("type") == enum_name
                    for a in attrs
                )
                if not already:
                    attrs.append({
                        "name": attr_name,
                        "type": enum_name,
                        "visibility": "public",
                        "isDerived": False,
                        "defaultValue": None,
                        "isOptional": False,
                        "isExternalId": False,
                        "isId": False,
                        "minValue": None,
                        "maxValue": None,
                        "maxLength": None,
                    })
                rewritten += 1
                logger.info(
                    "[ClassDiagram] Rewrote relationship-to-enum %s<->%s into "
                    "attribute %s.%s : %s",
                    source, target, other_name, attr_name, enum_name,
                )
            else:
                dropped += 1
                logger.info(
                    "[ClassDiagram] Dropped relationship-to-enum %s<->%s "
                    "(no non-enum class to attach an attribute to)",
                    source, target,
                )

        if rewritten or dropped:
            system_spec["relationships"] = kept
            logger.info(
                "[ClassDiagram] Enum-relationship guard: rewrote %d, dropped %d",
                rewritten, dropped,
            )

    def _fix_inverted_inheritance(self, system_spec: Dict[str, Any], request_text: Optional[str] = None) -> None:
        """Flip an Inheritance whose ends are the wrong way round.

        E.g. ``Person -> Guest`` plus ``Person -> Employee``: the converter reads
        source as the SUBCLASS, so this means "Person extends Guest" AND "Person
        extends Employee". DomainModel.validate() only checks that both ends
        exist, so the inverted hierarchy would reach code generation.

        The signal is the SHARED SOURCE, not the abstract flag. A base extended
        by two kinds appears as two links sharing a TARGET; the inverted form
        shares a SOURCE. ``isAbstract`` travels independently of the direction (a
        correct ``Employee -> Person`` may still mark Employee abstract), so it
        cannot arbitrate.

        A single inverted link with no shared end is left alone -- there is no
        evidence to act on. So is a class whose several parents have an
        ancestor in common: that is multiple inheritance as written.

        A shared source without such an ancestor is either the inverted form or
        a class asked to be two things ("an AmphibiousCar is a Car and a Boat"):
        the links look the same, so the request decides (:meth:`_special_kinds`).
        """
        rels = [r for r in system_spec.get("relationships", [])
                if isinstance(r, dict) and r.get("type") == "Inheritance"]
        if len(rels) < 2:
            return
        names = {c.get("className") for c in system_spec.get("classes", [])
                 if isinstance(c, dict)}

        by_source: Dict[str, list] = {}
        for rel in rels:
            child, parent = rel.get("source"), rel.get("target")
            if child in names and parent in names and child != parent:
                by_source.setdefault(child, []).append(rel)

        # Two parents with an ancestor in common are a real diamond (a
        # TeachingAssistant is a Student and an Employee, both a Person): an
        # inverted hierarchy has no class above the supposed parents that both reach.
        edges = [(rel.get("source"), rel.get("target")) for rel in rels]

        def _is_diamond(group: list) -> bool:
            lines = [self._ancestors(edges, rel["target"]) - {rel["target"]} for rel in group]
            return any(a & b for i, a in enumerate(lines) for b in lines[i + 1:])

        suspects = {
            child: group for child, group in by_source.items() if len(group) > 1 and not _is_diamond(group)
        }
        asked_for = self._special_kinds(
            {child: [rel["target"] for rel in group] for child, group in suspects.items()}, request_text)

        flipped = []
        for child, group in suspects.items():
            if child in asked_for:
                continue
            for rel in group:
                rel["source"], rel["target"] = rel["target"], rel["source"]
                flipped.append(f"{child}->{rel['source']}")

        if flipped:
            logger.info(
                "[ClassDiagram] Flipped %d inverted inheritance link(s) "
                "(one class declared as the subclass of several): %s",
                len(flipped), ", ".join(flipped)[:200],
            )

    def _special_kinds(self, parents_of: Dict[str, List[str]], request_text: Optional[str]) -> FrozenSet[str]:
        """The classes of *parents_of* that the request makes a special kind of
        all their parents. One narrow call, made only for this rare shape; none
        when it fails, which leaves the links to be read as inverted."""
        if not parents_of or not request_text:
            return frozenset()
        pairs = "\n".join(f"- {child}: {', '.join(parents)}" for child, parents in parents_of.items())
        try:
            answer = self.predict_structured(
                class_prompts.several_parents_prompt(pairs, request_text),
                SeveralParentsSpec,
                system_prompt=class_prompts.SEVERAL_PARENTS_SYSTEM_PROMPT,
                model=MODEL_GENERATION_SMALL,
            )
        except Exception as exc:  # noqa: BLE001 - the links are then read as before
            logger.warning("[ClassDiagram] Could not ask which way %s inherit: %s", ", ".join(parents_of), exc)
            return frozenset()
        return frozenset(name.strip() for name in answer.specialKinds) & frozenset(parents_of)

    def _fix_reversed_compositions(self, system_spec: Dict[str, Any]) -> None:
        """Swap the ends of a Composition stated with its whole as the SOURCE.

        The target is the whole (see ``utilities.whole_part``). A whole end is
        single-valued, so a target end allowing several instances opposite a
        single-valued source end means the ends were written the wrong way
        round: ``Brand -> BrandURL`` with ``Brand 1`` and ``BrandURL 0..*``.
        Every per-end field moves with its end, so the roles and
        multiplicities keep their meaning; the relationship name follows the
        target end's role, as everywhere in this spec.

        A composition whose ends are both single-valued gives no evidence and
        is left alone, as is an Aggregation (a shared whole may be many).
        """
        swapped = [
            f"{rel.get('source')}->{rel.get('target')}"
            for rel in system_spec.get("relationships", []) or []
            if orient_composition_spec(rel)
        ]

        if swapped:
            logger.info(
                "[ClassDiagram] Swapped %d composition(s) stated whole -> part "
                "(the whole is the target end): now %s",
                len(swapped), ", ".join(swapped)[:200],
            )

    def _fix_reversed_composition_mods(self, spec: Dict[str, Any]) -> None:
        """``_fix_reversed_compositions`` for ``add_relationship`` modifications.

        The modification carries no source-end role: the editor names the
        source end after its class. The label the LLM gave belongs to the
        part end, which becomes the source, so it is dropped rather than
        moved onto the whole.

        A missing target (whole) multiplicity is no evidence of the direction:
        the ends are kept and it is set to ``1``, since the editor would
        otherwise default the whole end to ``*``. A missing source multiplicity
        is the editor's default ``1``, so a many-valued whole is still evidence.
        """
        mods = spec.get("modifications")
        if not isinstance(mods, list):
            mods = [spec.get("modification")]
        for mod in mods:
            if not isinstance(mod, dict) or mod.get("action") != "add_relationship":
                continue
            target = mod.get("target")
            changes = mod.get("changes")
            if not isinstance(target, dict) or not isinstance(changes, dict):
                continue
            if whole_part_kind(changes.get("relationshipType")) != "composition":
                continue
            src_mult = changes.get("sourceMultiplicity")
            tgt_mult = changes.get("targetMultiplicity")
            if not tgt_mult:
                changes["targetMultiplicity"] = "1"
                continue
            src_mult = src_mult or "1"  # the editor's default for the source end
            if not is_reversed_composition(src_mult, tgt_mult):
                continue
            target["sourceClass"], target["targetClass"] = (
                target.get("targetClass"), target.get("sourceClass"))
            changes["sourceMultiplicity"], changes["targetMultiplicity"] = tgt_mult, src_mult
            for key in ("name", "roleName"):
                changes.pop(key, None)
            target.pop("relationshipName", None)
            logger.info(
                "[ClassDiagram] Swapped a new composition stated whole -> part: "
                "now %s -> %s", target["sourceClass"], target["targetClass"],
            )

    def _fix_misplaced_abstract(self, system_spec: Dict[str, Any]) -> None:
        """Clear ``isAbstract`` from a class that is only ever a SUBCLASS.

        The LLM sometimes marks a leaf (e.g. ``Guest``) abstract instead of the
        base. An abstract leaf cannot be instantiated, so the delivered app
        could not create that entity, and BUML does not object: it happily
        holds an abstract class with no subclasses.

        One-directional on purpose. A class that is the SOURCE of an inheritance
        and never the TARGET has nothing beneath it, so abstract is meaningless
        there and clearing it is safe. Promoting the base instead would be a
        guess: an abstract base is not required by these specs.

        Runs after the direction guard, which must settle who is the subclass.
        """
        classes = {
            c.get("className"): c
            for c in system_spec.get("classes", [])
            if isinstance(c, dict) and c.get("className")
        }
        inh = [r for r in system_spec.get("relationships", [])
               if isinstance(r, dict) and r.get("type") == "Inheritance"]
        if not inh or not classes:
            return

        bases = {r.get("target") for r in inh}
        cleared = []
        for rel in inh:
            child = classes.get(rel.get("source"))
            name = rel.get("source")
            if child and name not in bases and child.get("isAbstract"):
                child["isAbstract"] = False
                cleared.append(name)

        if cleared:
            logger.info(
                "[ClassDiagram] Cleared isAbstract from %d leaf class(es) "
                "(a subclass with nothing beneath it cannot be abstract): %s",
                len(cleared), ", ".join(sorted(set(cleared)))[:200],
            )

    def _strip_shadowed_attributes(self, system_spec: Dict[str, Any]) -> None:
        """Remove subclass attributes whose name an ancestor already defines.

        Walks Inheritance relationships (source = subclass, target =
        superclass) transitively, so multi-level chains are covered and a
        cycle cannot loop. Purely deterministic — no LLM round-trip.
        """
        classes = {
            c.get("className"): c
            for c in system_spec.get("classes", [])
            if isinstance(c, dict) and c.get("className")
        }
        links: List[Tuple[str, str]] = []
        for rel in system_spec.get("relationships", []):
            if not isinstance(rel, dict) or rel.get("type") != "Inheritance":
                continue
            child, parent = rel.get("source"), rel.get("target")
            if child in classes and parent in classes and child != parent:
                links.append((child, parent))

        if not links:
            return

        # Snapshot BEFORE any stripping: inherited sets must come from the
        # original declarations, not from classes already mutated this pass
        # (matters for chains where an ancestor is itself stripped, and for
        # degenerate LLM-emitted inheritance cycles).
        original_attrs = {
            name: {
                a.get("name")
                for a in cls.get("attributes", [])
                if isinstance(a, dict) and a.get("name")
            }
            for name, cls in classes.items()
        }

        def _ancestor_attribute_names(name: str) -> set:
            above = self._ancestors(links, name) - {name}
            return set().union(*(original_attrs.get(parent, set()) for parent in above))

        for name, cls in classes.items():
            inherited = _ancestor_attribute_names(name)
            if not inherited:
                continue
            attributes = cls.get("attributes", [])
            kept = [
                a for a in attributes
                if not (isinstance(a, dict) and a.get("name") in inherited)
            ]
            if len(kept) != len(attributes):
                logger.info(
                    "[ClassDiagram] Stripped %d shadowed attribute(s) from "
                    "'%s' — already defined in an ancestor",
                    len(attributes) - len(kept), name,
                )
                cls["attributes"] = kept

    # The request itself asks for an id ("each product has an id and a name",
    # "an id_number"); an underscore may follow the word but not precede it.
    _ID_REQUEST_RE = re.compile(r"\b(?:ids?|identifiers?)(?![A-Za-z0-9])", re.IGNORECASE)

    def _strip_surrogate_ids(
        self, classes: Any, request_text: Optional[str], references: str = "",
    ) -> None:
        """Remove the attribute named ``id`` from every class in *classes*.

        The generators create a primary key for a class that declares no
        identifier, and an ``id`` attribute that is not the identifier is
        rejected by Django and reported by the validator on every class. Kept
        when *request_text* asks for an id, and when a constraint or a method
        body reads it (*references* plus the code of *classes*); identifiers
        the user names (``isbn``, ``sku``) are other attributes and are never
        touched. *classes* may also be the ``changes`` of ``add_class``
        modifications, which carry the same keys.
        """
        if not isinstance(classes, list) or self._ID_REQUEST_RE.search(request_text or ""):
            return
        references = references + " " + self._member_references({"classes": classes})
        stripped = []
        for cls in classes:
            if not isinstance(cls, dict) or cls.get("isEnumeration"):
                continue
            attributes = cls.get("attributes")
            if not isinstance(attributes, list):
                continue
            kept = [
                a for a in attributes
                if not (isinstance(a, dict) and str(a.get("name") or "").lower() == "id"
                        and not self._is_referenced(a.get("name"), references))
            ]
            if len(kept) != len(attributes):
                cls["attributes"] = kept
                stripped.append(str(cls.get("className")))
        if stripped:
            logger.info(
                "[ClassDiagram] Stripped the surrogate id attribute from %d "
                "class(es): %s", len(stripped), ", ".join(stripped)[:200],
            )

    # Letters that no decomposition turns into a plain one.
    _PLAIN_LETTERS = {"ß": "ss", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
                      "ł": "l", "Ł": "L", "đ": "d", "Đ": "D"}

    @classmethod
    def _plain_letters(cls, text: str) -> str:
        """*text* with each accented Latin letter as its base letter (Élève ->
        Eleve, Straße -> Strasse). BESSER takes accents in a name but its OCL
        reader does not, and cutting them out gave ``LVe``. A letter of
        another script has no plain form and stays."""
        out = []
        for char in text:
            base = unicodedata.normalize("NFKD", char)[:1]
            out.append(cls._PLAIN_LETTERS.get(char) or (base if base.isascii() and base.isalpha() else char))
        return "".join(out)

    @classmethod
    def _to_identifier(cls, raw: str, *, pascal: bool) -> str:
        """Coerce an arbitrary string into a safe identifier.

        Splits on any run of non-alphanumeric characters and rejoins the parts.
        ``pascal=True`` PascalCases every part (for class/enum names);
        ``pascal=False`` keeps the first part's case and camelCases the rest
        (for attribute/method/parameter names). A leading digit is prefixed with
        an underscore. Returns ``""`` when *raw* has no usable characters, so
        the caller can decide to leave the original alone.

        A letter without a plain form (Заказ VIP) is part of the name: only the
        ASCII signs and blanks between its words go, and one word stays as it is.
        """
        plain = cls._plain_letters(raw or "")
        own_script = any(c.isalpha() and not c.isascii() for c in plain)
        parts = [p for p in re.split(r"[\s!-/:-@\[-^`{-~]+" if own_script else r"[^A-Za-z0-9]+", plain) if p]
        if own_script and len(parts) < 2:
            return ""
        if not parts:
            return ""
        if pascal:
            ident = "".join(p[:1].upper() + p[1:] for p in parts)
        else:
            ident = parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])
        if ident and ident[0].isdigit():
            ident = "_" + ident
        return ident

    def _sanitize_identifier_names(self, system_spec: Dict[str, Any]) -> None:
        """Rewrite class/enum/member names that aren't valid identifiers.

        A class named with hyphens or spaces (e.g. ``risk-awareness-recommendation``)
        is rejected by BUML validation, and the editor's auto-fix loop can never
        repair it — it tries to *rename* a class that was never accepted, spins,
        and burns turns. Fixing the name here, before the
        spec is injected, removes the failure at its source.

        Class/enum names are PascalCased and every reference to them — relationship
        ``source``/``target``, class-typed attribute ``type``, and OCL constraint
        ``context`` — is rewritten with the same mapping so the spec stays
        internally consistent. Attribute/method/parameter names are fixed in place
        (nothing references them by name). Mutates *system_spec* in place.
        """
        classes = system_spec.get("classes")
        rename_map: Dict[str, str] = {}
        # Members and ends that get a new name: a rule reads them as ``self.<name>``.
        member_map: Dict[str, str] = {}

        def _needs_fix(value: Any) -> bool:
            return (
                isinstance(value, str)
                and value.strip() != ""
                and _VALID_IDENTIFIER_RE.match(value.strip()) is None
            )

        if isinstance(classes, list):
            for cls in classes:
                if not isinstance(cls, dict):
                    continue
                old = cls.get("className")
                if _needs_fix(old):
                    new = self._to_identifier(old, pascal=True)
                    if new and new != old:
                        cls["className"] = new
                        rename_map[old] = new
                for attr in cls.get("attributes", []) or []:
                    if isinstance(attr, dict) and _needs_fix(attr.get("name")):
                        fixed = self._to_identifier(attr["name"], pascal=False)
                        if fixed:
                            member_map[attr["name"]] = attr["name"] = fixed
                for method in cls.get("methods", []) or []:
                    if not isinstance(method, dict):
                        continue
                    if _needs_fix(method.get("name")):
                        fixed = self._to_identifier(method["name"], pascal=False)
                        if fixed:
                            member_map[method["name"]] = method["name"] = fixed
                    for param in method.get("parameters", []) or []:
                        if isinstance(param, dict) and _needs_fix(param.get("name")):
                            fixed = self._to_identifier(param["name"], pascal=False)
                            if fixed:
                                param["name"] = fixed

        relationships = system_spec.get("relationships")
        if isinstance(relationships, list):
            for rel in relationships:
                if not isinstance(rel, dict):
                    continue
                for key in ("source", "target", "associationClass"):
                    if rel.get(key) in rename_map:
                        rel[key] = rename_map[rel[key]]
                # Both ends, so that the two names of one link stay of a kind.
                for key in ("name", "sourceRole"):
                    if _needs_fix(rel.get(key)):
                        fixed = self._to_identifier(rel[key], pascal=False)
                        if fixed:
                            member_map[rel[key]] = rel[key] = fixed

        # A rule names classes and members too; its quoted texts are values and stay.
        renamed = {**member_map, **rename_map}
        constraints = system_spec.get("constraints")
        if isinstance(constraints, list):
            for con in constraints:
                if isinstance(con, dict) and isinstance(con.get("expression"), str):
                    con["expression"] = rename_in_rule(con["expression"], renamed, self._plain_letters)

        if not rename_map:
            return

        if isinstance(classes, list):
            for cls in classes:
                if not isinstance(cls, dict):
                    continue
                for attr in cls.get("attributes", []) or []:
                    if isinstance(attr, dict) and attr.get("type") in rename_map:
                        attr["type"] = rename_map[attr["type"]]

        constraints = system_spec.get("constraints")
        if isinstance(constraints, list):
            for con in constraints:
                if isinstance(con, dict) and con.get("context") in rename_map:
                    con["context"] = rename_map[con["context"]]

        logger.info(
            "[ClassDiagram] Sanitized %d invalid identifier name(s): %s",
            len(rename_map),
            ", ".join(f"{k!r}->{v!r}" for k, v in rename_map.items())[:200],
        )

    def _sanitize_member_types(self, system_spec: Dict[str, Any]) -> None:
        """Normalize decorated type tokens BUML would reject (e.g. 'str?').

        The LLM sometimes carries the optional marker into the type itself
        ('description: str?'). On attributes '?' has a real meaning — strip it
        and set isOptional. On method parameters and return types the
        metamodel has no optionality, so the marker is just stripped.
        Purely deterministic — no LLM round-trip.

        Also coerces a method parameter or return type that names nothing in
        the spec ('List[Bill]', 'dict', 'Money'). Attributes already get that
        treatment in :meth:`_rewrite_class_typed_attributes`; methods did not,
        and the omission is not local: ``parse_method`` raises ValueError and
        ``_resolve_type`` raises ConversionError, so ONE bad token aborts the
        conversion of the WHOLE diagram rather than just that method.
        """
        fixed = 0
        coerced = 0

        known: set = set()
        for cls in system_spec.get("classes", []):
            if isinstance(cls, dict) and isinstance(cls.get("className"), str):
                known.add(cls["className"])

        def _clean(token: Any) -> Any:
            nonlocal fixed
            if isinstance(token, str) and token.rstrip().endswith("?"):
                fixed += 1
                return token.rstrip().rstrip("?").strip()
            return token

        def _resolvable(token: Any, fallback: str) -> Any:
            """Keep a primitive/class/enum name; replace anything else."""
            nonlocal coerced
            if not isinstance(token, str) or not token.strip():
                return token
            name = token.strip()
            alias = self._TYPE_ALIAS_NORMALISATION.get(name.lower())
            if alias is not None:
                return alias
            if name.lower() in self._PRIMITIVE_ATTR_TYPES or name in known:
                return name
            coerced += 1
            logger.info("[ClassDiagram] Unresolvable member type %r -> %r",
                        name, fallback)
            return fallback

        for cls in system_spec.get("classes", []):
            if not isinstance(cls, dict):
                continue
            for attr in cls.get("attributes", []):
                if not isinstance(attr, dict):
                    continue
                cleaned = _clean(attr.get("type"))
                if cleaned != attr.get("type"):
                    attr["type"] = cleaned or None
                    attr["isOptional"] = True
            for method in cls.get("methods", []):
                if not isinstance(method, dict):
                    continue
                # 'any' for a return: non-committal and a valid primitive, the
                # same landing spot 'void' already gets downstream.
                method["returnType"] = _resolvable(
                    _clean(method.get("returnType")), "any")
                for param in method.get("parameters", []):
                    if isinstance(param, dict):
                        param["type"] = _resolvable(_clean(param.get("type")), "str")
        if fixed:
            logger.info(
                "[ClassDiagram] Sanitized %d decorated type token(s) "
                "('type?' → 'type')", fixed,
            )
        if coerced:
            logger.info(
                "[ClassDiagram] Coerced %d unresolvable method member type(s); "
                "an unknown token would have failed the whole conversion", coerced,
            )

    @staticmethod
    def _literal_style(name: str) -> str:
        if re.fullmatch(r"[A-Z0-9_]+", name):
            return "upper"
        return "lower" if name[:1].islower() else "pascal"

    @staticmethod
    def _upper_snake(name: str) -> str:
        """``metaReviewer`` / ``PCMember`` -> ``META_REVIEWER`` / ``PC_MEMBER``."""
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
        text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
        return re.sub(r"_+", "_", text).upper()

    def _unify_enum_literal_style(
        self, system_spec: Dict[str, Any], references: str,
    ) -> Dict[str, Dict[str, str]]:
        """Write the literals of an enumeration that mixes naming styles
        (``low``, ``Medium``, ``VERY_HIGH``) in UPPER_SNAKE_CASE, the style the
        generation prompt asks for. An enumeration in one style is left alone,
        and so is one whose renamed literals would collide or that a rule or
        method body names (*references*). Defaults of attributes typed with it
        are renamed too. Returns ``{enum: {old: new}}`` for the renamed ones.
        Called only for a model built in an empty project (``_build_system``)."""
        renamed: Dict[str, Dict[str, str]] = {}
        classes = [c for c in system_spec.get("classes") or [] if isinstance(c, dict)]
        for enum in classes:
            if not enum.get("isEnumeration") or not isinstance(enum.get("className"), str):
                continue
            literals = [a for a in enum.get("attributes") or []
                        if isinstance(a, dict) and isinstance(a.get("name"), str) and a["name"]]
            names = [a["name"] for a in literals]
            if len({self._literal_style(n) for n in names}) < 2:
                continue
            mapping = {n: self._upper_snake(n) for n in names}
            if len(set(mapping.values())) < len(names) or any(
                    self._is_referenced(old, references) for old, new in mapping.items() if old != new):
                continue
            for literal in literals:
                literal["name"] = mapping[literal["name"]]
            changed = {old: new for old, new in mapping.items() if old != new}
            renamed[enum["className"]] = changed
            for cls in classes:
                for attr in cls.get("attributes") or []:
                    if (isinstance(attr, dict) and attr.get("type") == enum["className"]
                            and isinstance(attr.get("defaultValue"), str)):
                        attr["defaultValue"] = re.sub(
                            r"\w+", lambda m: changed.get(m.group(), m.group()), attr["defaultValue"])
            logger.info("[ClassDiagram] Enumeration %s mixed literal styles; now UPPER_SNAKE_CASE",
                        enum["className"])
        return renamed

    # ------------------------------------------------------------------
    # Association-end uniqueness at CREATION time (spec-level guard)
    # ------------------------------------------------------------------
    # The frontend converter (ClassDiagramConverter.convertCompleteSystem)
    # injects every spec relationship with ``source.role = rel.sourceRole ||
    # ''`` and ``target.role = rel.name || ''``, and the validator derives
    # each end's name as "explicit role, else lowercased endpoint-class
    # name". So for a spec relationship S→T:
    #   * S's navigable end (the target endpoint) is named rel.name or
    #     lower(T);
    #   * T's navigable end (the source endpoint) is named rel.sourceRole or
    #     lower(S).
    # BOTH ends are nameable, so a collision is always fixable in place —
    # never by swapping the endpoints, which would move each name to the
    # opposite end.

    # Spec relationship types that create NO association ends once injected
    # (the converter maps them to ClassInheritance). Everything else —
    # including Realization/Dependency, which fall through to
    # ClassBidirectional — produces two role-bearing endpoints.
    _SPEC_NON_END_REL_TYPES = frozenset({"inheritance", "generalization"})

    @staticmethod
    def _spec_role(rel: Dict[str, Any], side: str) -> str:
        """The explicit role a spec relationship gives its *side* end.

        ``name`` carries the TARGET end's role (the converter writes it to
        ``target.role``), ``sourceRole`` the SOURCE end's. Empty when the end
        is unnamed, in which case the converter falls back to the lowercased
        endpoint-class name.
        """
        raw = rel.get("name") if side == "target" else rel.get("sourceRole")
        return raw.strip() if isinstance(raw, str) and raw.strip() else ""

    @staticmethod
    def _spec_rel_type(rel: Dict[str, Any]) -> str:
        value = rel.get("type")
        return value.strip().lower() if isinstance(value, str) else "association"

    _SPEC_UNBOUNDED = 9999

    @classmethod
    def _parse_multiplicity(cls, value: Any) -> tuple:
        """``'1'`` -> (1, 1); ``'0..1'`` -> (0, 1); ``'0..*'`` -> (0, UNBOUNDED).

        Unparseable input falls back to (1, 1) — the schema default.
        """
        text = str(value).strip().replace(" ", "") if value is not None else ""
        if not text:
            return (1, 1)
        star = cls._SPEC_UNBOUNDED

        def _bound(token: str, default: int) -> int:
            if token in ("*", "n", "many"):
                return star
            try:
                return int(token)
            except ValueError:
                return default

        if ".." in text:
            low, _, high = text.partition("..")
            return (_bound(low, 0), _bound(high, star))
        single = _bound(text, 1)
        return (single, single)

    @classmethod
    def _format_multiplicity(cls, lower: int, upper: int) -> str:
        if lower == upper:
            return "*" if upper >= cls._SPEC_UNBOUNDED else str(lower)
        high = "*" if upper >= cls._SPEC_UNBOUNDED else str(upper)
        return f"{lower}..{high}"

    def _split_dual_role_names(self, system_spec: Dict[str, Any]) -> None:
        """Split a ``"targetRole / sourceRole"`` label into its two roles.

        Asked to state both directions of a relationship, the model volunteers
        both role names in the single label field — ``"contact /
        bookingsAsContact"``. That reaches the editor as an association-end
        name, and a name containing a space fails the class-diagram quality
        check outright ("Name cannot contain spaces"), blocking GUI
        generation.

        The second name is real information the schema never asked for, so it
        is kept as ``sourceRole`` (which the orientation guard already swaps
        alongside multiplicities) rather than thrown away — the duplicate
        detector uses it to recognise one fact stated from both sides. Any
        label that is not a valid identifier is coerced into one.

        Mutates *system_spec* in place.
        """
        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list):
            return
        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            label = rel.get("name")
            if not isinstance(label, str) or not label.strip():
                continue
            if _VALID_IDENTIFIER_RE.match(label.strip()):
                continue  # one valid name already ('rooms', 'room_1'): nothing to split
            target_role, _, source_role = label.partition("/")
            target_ident = self._to_identifier(target_role, pascal=False)
            if target_ident:
                rel["name"] = target_ident
            elif _VALID_IDENTIFIER_RE.match(label.strip()) is None:
                rel.pop("name", None)
            if source_role.strip() and not rel.get("sourceRole"):
                source_ident = self._to_identifier(source_role, pascal=False)
                if source_ident:
                    rel["sourceRole"] = source_ident
            if label != rel.get("name"):
                logger.info(
                    "[ClassDiagram] Split relationship label %r into name=%r "
                    "sourceRole=%r", label, rel.get("name"), rel.get("sourceRole"),
                )

    @classmethod
    def _is_crosswise_reciprocal(cls, group: List[Dict[str, Any]]) -> bool:
        """True when two opposite-facing links carry each other's role names.

        ``Room--reservations/room-->ReservedRoom`` beside
        ``ReservedRoom--room/reservations-->Room`` is one fact written from
        each side: each link's target role is the other's source role. That
        holds even when the two statements disagree on a bound (``1`` vs
        ``1..*``), which is exactly when the mirror test fails and the
        duplicate would otherwise survive.
        """
        if len(group) != 2:
            return False
        first, second = group
        if first["source"] != second["target"] or first["target"] != second["source"]:
            return False

        def roles(rel):
            name = rel.get("name")
            source = rel.get("sourceRole")
            if not isinstance(name, str) or not isinstance(source, str):
                return None
            return (name.strip().lower(), source.strip().lower())

        a, b = roles(first), roles(second)
        return bool(a and b and a == (b[1], b[0]))

    @staticmethod
    def _is_default_end_name(name: Any, target: Any) -> bool:
        """True when a label says nothing a missing label would not.

        The converter names an unlabelled end after its class (``booking`` on
        a link to ``Booking``), so a label that merely repeats the target
        class — singular or plural, with or without the ``_N`` collision
        suffix — carries no role information and cannot claim a distinct role.
        """
        if not isinstance(name, str) or not isinstance(target, str):
            return False
        base = re.sub(r"_\d+$", "", name.strip().lower())
        cls = target.strip().lower()
        return bool(cls) and base in (cls, cls + "s", cls + "es")

    def _drop_redundant_association_class_links(self, system_spec: Dict[str, Any]) -> None:
        """Remove ordinary links between an association class and its endpoints.

        An association class is ALREADY connected to both endpoints through
        the association it is attached to. The LLM frequently adds the two
        ordinary associations as well, and the result does not merely
        duplicate a link: the generated ``sql_alchemy.py`` names the same
        foreign key two different ways and fails to import. With these two
        links removed it imports.

        Mutates *system_spec* in place.
        """
        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list):
            return

        # {association class name: {the two endpoint class names}}
        attached: Dict[str, set] = {}
        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            name = rel.get("associationClass")
            if isinstance(name, str) and name.strip():
                attached[name.strip()] = {rel.get("source"), rel.get("target")}
        if not attached:
            return

        kept, dropped = [], []
        for rel in relationships:
            if not isinstance(rel, dict):
                kept.append(rel)
                continue
            source, target = rel.get("source"), rel.get("target")
            # Association, Composition and Aggregation alike: the LLM picks
            # any of the three for these duplicates, and all three produce
            # the same unimportable sql_alchemy.py. Inheritance is excluded -
            # "the link class IS a Booking" is a different claim, wrong in
            # other ways, and not this guard's business.
            redundant = (
                str(rel.get("type") or "Association")
                in ("Association", "Composition", "Aggregation")
                and not rel.get("associationClass")
                and ((source in attached and target in attached[source])
                     or (target in attached and source in attached[target]))
            )
            (dropped if redundant else kept).append(rel)

        if dropped:
            system_spec["relationships"] = kept
            logger.info(
                "[ClassDiagram] Dropped %d redundant association-class link(s): %s",
                len(dropped),
                ", ".join(f"{r.get('source')}->{r.get('target')}" for r in dropped)[:200],
            )

    def _merge_redundant_parallel_associations(self, system_spec: Dict[str, Any]) -> None:
        """Collapse an association the LLM emitted more than once.

        The generator restates one fact as two links whenever the request
        phrases it from both sides ("a booking produces a bill" / "a bill is
        raised against a booking"). Both survive into the model, so the class
        gets two foreign keys to the same partner and the create schema demands
        two ids for one relationship (e.g. ``Bill`` carrying both ``booking_id``
        and ``forBooking_id``, each NOT NULL and UNIQUE).

        Genuinely distinct parallel links (``homeAddress``/``workAddress``) are
        told apart by their names: a group whose relationships all carry
        DISTINCT non-empty names is left alone. Any other group — one named and
        one unnamed, all unnamed, or repeated names — is one fact stated twice
        and is merged into a single relationship. A label that merely repeats
        its target class (``booking`` on a link to ``Booking``) is what the
        converter derives for a missing label, so it counts as unnamed here;
        otherwise one fact named after its own target from both sides slips
        past this test and surfaces downstream as a ``_1``-suffixed duplicate
        end and a second foreign key.

        The survivor keeps the first occurrence's orientation and the first
        non-empty name; each end's multiplicity becomes the union of the
        group's (min lower bound, max upper bound), so the merged link admits
        every instance either original admitted. Only plain Associations are
        grouped: Composition/Aggregation carry existential semantics that must
        not be dissolved, and Inheritance creates no ends.

        Mutates *system_spec* in place; no-op for already-clean specs.
        """
        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list) or len(relationships) < 2:
            return

        groups: Dict[frozenset, List[Dict[str, Any]]] = {}
        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            if self._spec_rel_type(rel) != "association":
                continue
            # An explicit attachment is semantic identity, not a duplicate
            # inferred from endpoints/names. Never merge it into a plain link
            # (or another attributed link) and silently lose its attributes.
            if rel.get("associationClass"):
                continue
            src, tgt = rel.get("source"), rel.get("target")
            if not isinstance(src, str) or not isinstance(tgt, str):
                continue
            if not src or not tgt or src == tgt:
                continue
            groups.setdefault(frozenset((src, tgt)), []).append(rel)

        doomed: List[int] = []
        for pair, group in groups.items():
            if len(group) < 2:
                continue
            names = [
                rel["name"].strip()
                for rel in group
                if isinstance(rel.get("name"), str) and rel["name"].strip()
                and not self._is_default_end_name(rel["name"], rel["target"])
            ]
            all_distinctly_named = (
                len(names) == len(group) and len(set(names)) == len(group)
            )
            # All distinctly named => genuinely different roles, keep them —
            # unless the group is a RECIPROCAL pair whose ends mirror each
            # other. A plain Association is already navigable both ways, so
            # A->B plus B->A with mirrored multiplicities is one fact the
            # request stated from each side, each side named after its own
            # target (e.g. Booking--bookingRooms-->BookingRoom alongside
            # BookingRoom--booking-->Booking).
            if all_distinctly_named and not self._is_crosswise_reciprocal(group):
                # Kept on purpose, but say so: EF Core and SQLAlchemy both
                # surface this ambiguity rather than resolving it silently, and
                # downstream the extra link shows up only as a "_1" suffix that
                # reads like a bug.
                logger.info(
                    "[ClassDiagram] Kept %d parallel %s-%s associations (%s) — "
                    "distinct role names, so they are treated as different "
                    "relationships, not one stated twice",
                    len(group), *sorted(pair), ", ".join(names),
                )
                continue

            # A group with an unnamed or repeated name is not one fact for that
            # alone: the links that state different facts stay apart
            # (:meth:`_are_different_facts`), and each of the others joins the
            # first link it restates.
            facts: List[List[Dict[str, Any]]] = []
            for rel in group:
                same = None if all_distinctly_named else next(
                    (fact for fact in facts if not any(self._are_different_facts(kept, rel) for kept in fact)), None)
                if all_distinctly_named and facts:
                    same = facts[0]  # a reciprocal pair, merged as before
                if same is None:
                    facts.append([rel])
                else:
                    same.append(rel)
            for fact in facts:
                self._merge_one_fact(fact, names, doomed)

        if doomed:
            dead = set(doomed)
            system_spec["relationships"] = [
                rel for rel in relationships
                if not (isinstance(rel, dict) and id(rel) in dead)
            ]

    def _are_different_facts(self, a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        """Whether two associations between the same two classes say two things.

        Read with *b* lined up to the direction of *a*. They do when an end
        carries two different names of its own (``homeTeam`` / ``awayTeam``;
        a name that only repeats the class is none), or when all four ends are
        named, the names differ at both ends and an end is "many" in one link
        and "one" in the other: an Employee works in one Department (many
        employees), and a Department has one manager. Two statements of one
        fact agree on how many (a Bill for a Booking, said from each side).
        """
        def text(value: Any) -> str:
            return value.strip() if isinstance(value, str) else ""

        turned = b["source"] != a["source"]
        b_names = (b.get("name"), b.get("sourceRole")) if turned else (b.get("sourceRole"), b.get("name"))
        b_counts = [b.get("targetMultiplicity"), b.get("sourceMultiplicity")] if turned else [
            b.get("sourceMultiplicity"), b.get("targetMultiplicity")]
        a_names = (a.get("sourceRole"), a.get("name"))
        for mine, other, cls in zip(a_names, b_names, (a["source"], a["target"])):
            own = [text(n) for n in (mine, other) if text(n) and not self._is_default_end_name(n, cls)]
            if len(own) == 2 and own[0].lower() != own[1].lower():
                return True
        # Written in the same direction, one end with a name of its own beside the plain
        # one, and another count at that end: a room (exactly one) and a backupRoom (none or
        # one). One fact said twice is said from each side, or with the same count.
        if not turned:
            for mine, other, cls, counts in zip(a_names, b_names, (a["source"], a["target"]), (
                    (a.get("sourceMultiplicity"), b_counts[0]), (a.get("targetMultiplicity"), b_counts[1]))):
                own = [bool(text(n)) and not self._is_default_end_name(n, cls) for n in (mine, other)]
                if own[0] != own[1] and self._parse_multiplicity(counts[0]) != self._parse_multiplicity(counts[1]):
                    return True
        names = [text(n).lower() for n in (*a_names, *b_names)]
        if not all(names) or names[0] == names[2] or names[1] == names[3]:
            return False
        a_counts = [a.get("sourceMultiplicity"), a.get("targetMultiplicity")]
        return any(
            (self._parse_multiplicity(mine)[1] > 1) != (self._parse_multiplicity(other)[1] > 1)
            for mine, other in zip(a_counts, b_counts)
        )

    def _merge_one_fact(self, group: List[Dict[str, Any]], names: List[str], doomed: List[int]) -> None:
        """Fold the links of *group* (one fact stated several times) into its first one."""
        if len(group) < 2:
            return
        survivor = group[0]
        keep_src, keep_tgt = survivor["source"], survivor["target"]
        src_low, src_up = self._parse_multiplicity(survivor.get("sourceMultiplicity"))
        tgt_low, tgt_up = self._parse_multiplicity(survivor.get("targetMultiplicity"))

        for rel in group[1:]:
            a_low, a_up = self._parse_multiplicity(rel.get("sourceMultiplicity"))
            b_low, b_up = self._parse_multiplicity(rel.get("targetMultiplicity"))
            if rel["source"] != keep_src:
                # Stated in the opposite direction — line the ends up.
                a_low, a_up, b_low, b_up = b_low, b_up, a_low, a_up
            src_low, src_up = min(src_low, a_low), max(src_up, a_up)
            tgt_low, tgt_up = min(tgt_low, b_low), max(tgt_up, b_up)
            doomed.append(id(rel))

        survivor["sourceMultiplicity"] = self._format_multiplicity(src_low, src_up)
        survivor["targetMultiplicity"] = self._format_multiplicity(tgt_low, tgt_up)
        if not (isinstance(survivor.get("name"), str) and survivor["name"].strip()):
            own = [n for n in names if any(n == str(rel.get("name") or "").strip() for rel in group)]
            if own:
                survivor["name"] = own[0]
        logger.info(
            "[ClassDiagram] Merged %d duplicate %s-%s associations into one "
            "(%s %s -- %s %s)",
            len(group), keep_src, keep_tgt,
            keep_src, survivor["sourceMultiplicity"],
            survivor["targetMultiplicity"], keep_tgt,
        )

    @staticmethod
    def _ancestors(edges: List[tuple], name: str) -> set:
        """*name* and its ancestors over ``(child, parent)`` *edges*."""
        line = {name}
        frontier = {name}
        while frontier:
            frontier = {parent for child, parent in edges
                        if child in frontier and parent not in line}
            line |= frontier
        return line

    @staticmethod
    def _reach_over_edges(edges: List[tuple], seeds: set) -> set:
        """Seeds plus everything reachable following the directed edges BOTH
        ways (ancestors ∪ descendants — never siblings), matching the
        duplicate-end repair's inheritance-closure semantics."""
        def _reach(forward: bool) -> set:
            reached = set(seeds)
            frontier = set(seeds)
            while frontier:
                nxt = set()
                for a, b in edges:
                    if forward and a in frontier and b not in reached:
                        nxt.add(b)
                    elif not forward and b in frontier and a not in reached:
                        nxt.add(a)
                reached |= nxt
                frontier = nxt
            return reached

        return _reach(True) | _reach(False)

    def _ensure_unique_association_ends(self, system_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Make every class's association-end names unique in the spec.

        Computes each class's navigable end names with the same derivation
        the validator uses on the injected model (explicit role — ``name`` on
        the target endpoint, ``sourceRole`` on the source endpoint — else the
        lowercased endpoint-class name), counting ends inherited across the
        class's generalization chain. A duplicate group keeps its first
        entry, preferring an LLM-given name over a class-derived one so an
        OCL-navigable role is never the one renamed; every other end is
        suffixed ``_1``/``_2`` — the convention the backend converter and the
        repair flow use — writing ``name`` for a target end and
        ``sourceRole`` for a source end. New target names also stay unique
        among relationship labels.

        An attribute of the class holds its name against every end: generated
        code gives a class one member per name, so the end is the one renamed.
        Dropped instead: an integer attribute named like a to-one end (that
        end's reference kept by hand), and a text attribute named like a
        to-many end of the class or an ancestor whose class keeps text (the
        linked values written out, ``tags: str`` beside ``tags`` to ``Tag``).
        A name a constraint or a method body reads is left on both, so the
        rule keeps reading what it read.

        Endpoints are NEVER swapped: the wire format carries the target role
        in ``name`` and the source role in ``sourceRole``, so a swap moves
        each name to the opposite end. Both ends being nameable, naming is
        always enough.

        Mutates *system_spec* in place; no-op for already-clean specs.
        Returns one record per renamed end, for the reply: the class that owns
        the end (``owner``), the class it links to (``other``), the ``old``
        and ``new`` name, and the class whose member it met (``holder``) with
        whether that member is an ``attribute`` or another end.
        """
        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list) or not relationships:
            return []
        classes = system_spec.get("classes")

        def _is_end_creating(rel: Any) -> bool:
            return (
                isinstance(rel, dict)
                and self._spec_rel_type(rel) not in self._SPEC_NON_END_REL_TYPES
                and isinstance(rel.get("source"), str) and rel.get("source")
                and isinstance(rel.get("target"), str) and rel.get("target")
            )

        # Inheritance closure: an end counts against every class in the chain.
        inheritance_edges = [
            (rel["source"], rel["target"])
            for rel in relationships
            if isinstance(rel, dict)
            and self._spec_rel_type(rel) in self._SPEC_NON_END_REL_TYPES
            and isinstance(rel.get("source"), str)
            and isinstance(rel.get("target"), str)
        ]

        def _collect_entries() -> List[Dict[str, Any]]:
            """One entry per (relationship, owning class) in document order."""
            entries: List[Dict[str, Any]] = []
            for rel in relationships:
                if not _is_end_creating(rel):
                    continue
                for side, owner in (("target", rel["source"]),
                                    ("source", rel["target"])):
                    explicit = self._spec_role(rel, side)
                    entries.append({
                        "rel": rel, "owner": owner, "side": side,
                        "explicit": bool(explicit),
                        "name": explicit or rel[side].lower(),
                    })
            return entries

        taken_labels = {
            rel["name"].strip().lower()
            for rel in relationships
            if isinstance(rel, dict) and isinstance(rel.get("name"), str)
            and rel["name"].strip()
        }

        references = self._member_references(system_spec)
        class_order: List[str] = []
        class_by_name: Dict[str, Dict[str, Any]] = {}
        if isinstance(classes, list):
            for cls in classes:
                if isinstance(cls, dict) and isinstance(cls.get("className"), str):
                    class_order.append(cls["className"])
                    class_by_name[cls["className"]] = cls
        for entry in _collect_entries():
            if entry["owner"] not in class_order:
                class_order.append(entry["owner"])

        renamed: List[Dict[str, Any]] = []
        for cls_name in class_order:
            entries = _collect_entries()  # recompute after prior mutations
            chain = self._reach_over_edges(inheritance_edges, {cls_name})
            owned = [e for e in entries if e["owner"] in chain]
            own_attrs = {
                a["name"]: a
                for a in class_by_name.get(cls_name, {}).get("attributes") or []
                if isinstance(a, dict) and isinstance(a.get("name"), str)
            }
            taken_ends = {e["name"] for e in owned} | set(own_attrs)
            by_name: Dict[str, List[Dict[str, Any]]] = {}
            for e in owned:
                by_name.setdefault(e["name"], []).append(e)
            for end_name, group in by_name.items():
                # A name a rule or a method body reads keeps meaning what it
                # meant: neither the attribute nor the end is touched.
                attr = None if self._is_referenced(end_name, references) else own_attrs.get(end_name)
                if attr is not None and (
                        self._is_reference_to_end(attr, group)
                        or self._is_text_copy_of_ends(
                            attr, group, self._ancestors(inheritance_edges, cls_name),
                            class_by_name)):
                    class_by_name[cls_name]["attributes"].remove(attr)
                    attr = None
                    logger.info(
                        "[ClassDiagram] Dropped attribute %s.%s: the association "
                        "end of that name already holds it",
                        cls_name, end_name,
                    )
                if len(group) < 2 and attr is None:
                    continue
                explicit = [e for e in group if e["explicit"]]
                kept = None if attr is not None else (explicit or group)[0]
                for e in group:
                    if e is kept:
                        continue
                    # Both ends are nameable: a target end through ``name``, a
                    # source end through ``sourceRole`` (the converter writes
                    # both). The collision once treated as unfixable comes from
                    # DIFFERENT pairs meeting through inheritance —
                    # Booking->Person[contact] and Booking->Employee[handledBy]
                    # each give their target an end called "booking", and
                    # Employee inherits Person's.
                    rel, side = e["rel"], e["side"]
                    field = "name" if side == "target" else "sourceRole"
                    base = self._spec_role(rel, side) or rel[side].lower()
                    counter = 1
                    while (
                        f"{base}_{counter}" in taken_ends
                        or (side == "target"
                            and f"{base}_{counter}".lower() in taken_labels)
                    ):
                        counter += 1
                    unique = f"{base}_{counter}"
                    rel[field] = unique
                    taken_ends.add(unique)
                    if side == "target":
                        taken_labels.add(unique.lower())
                    renamed.append({
                        "owner": e["owner"], "other": rel[side], "new": unique,
                        "old": end_name, "holder": cls_name, "attribute": attr is not None,
                    })
                    logger.info(
                        "[ClassDiagram] Named the %s end of the %s-%s "
                        "association '%s' so '%s' has a single '%s' member",
                        side, rel["source"], rel["target"], unique, cls_name,
                        end_name,
                    )

        if renamed:
            logger.info(
                "[ClassDiagram] Assigned %d unique association-end name(s)",
                len(renamed),
            )
        return renamed

    _INTEGER_ATTR_TYPES = frozenset({"int", "integer", "long", "short"})

    @classmethod
    def _is_reference_to_end(cls, attr: Dict[str, Any], ends: List[Dict[str, Any]]) -> bool:
        """True when *attr* is an integer and every end of its name is to-one:
        the attribute then stores the id of the object the end points to. Beside
        a to-many end an integer of that name is a count and is kept."""
        return (
            str(attr.get("type") or "").strip().lower() in cls._INTEGER_ATTR_TYPES
            and all(
                cls._parse_multiplicity(e["rel"].get(f"{e['side']}Multiplicity"))[1] <= 1
                for e in ends
            )
        )

    _TEXT_ATTR_TYPES = frozenset({"str", "string"})

    @classmethod
    def _is_text_copy_of_ends(
        cls, attr: Dict[str, Any], ends: List[Dict[str, Any]], owners: set,
        class_by_name: Dict[str, Dict[str, Any]],
    ) -> bool:
        """True when *attr* is text and every end of its name is a to-many end
        of *owners* (the class and its ancestors) to a class with a text
        attribute: the attribute writes out the values the link holds."""
        def _is_text(a: Any) -> bool:
            return isinstance(a, dict) and str(a.get("type") or "").strip().lower() in cls._TEXT_ATTR_TYPES

        return _is_text(attr) and all(
            e["owner"] in owners
            and cls._parse_multiplicity(e["rel"].get(f"{e['side']}Multiplicity"))[1] > 1
            and any(map(_is_text, class_by_name.get(e["rel"][e["side"]], {}).get("attributes") or []))
            for e in ends
        )

    # Attribute types the deterministic generators accept without an association.
    _PRIMITIVE_ATTR_TYPES = frozenset({
        "string", "str", "int", "integer", "long", "short", "bool", "boolean",
        "float", "double", "decimal", "number", "char", "byte",
        "date", "datetime", "time", "timedelta", "any",
    })

    # Types the frontend already canonicalises before anything reaches BUML
    # (``typeNormalization.ts`` TYPE_ALIASES). The agent did not, so a
    # ``LocalDate`` matched no primitive, was not a declared class, and fell
    # to the coercion below as an unresolvable type - **a date silently
    # became a string**. Same for ``BigDecimal``, 3 occurrences each across
    # 19 runs. Mapping rather than merely admitting them matters: the
    # membership test returns the name unchanged, which would hand BUML a
    # ``LocalDate`` it does not know.
    _TYPE_ALIAS_NORMALISATION = {
        "localdate": "date",
        "localdatetime": "datetime",
        "localtime": "time",
        "timestamp": "datetime",
        "instant": "datetime",
        "bigdecimal": "float",
        "biginteger": "int",
        "uuid": "str",
        "guid": "str",
        "character": "str",
        "object": "any",
        "void": "any",
    }

    def _declare_referenced_enumerations(
        self, system_spec: Dict[str, Any], request_text: str,
    ) -> None:
        """Declare an enumeration an attribute references but nobody created.

        :meth:`_rewrite_class_typed_attributes` coerces an attribute whose
        type names nothing in the spec to ``String``. For a genuinely
        hallucinated type that is right. For ``Ticket.status : StatusEnum``
        it throws away the one thing the model got right.

        With Qwen3-30B-A3B, ``String``-typed attributes are in practice exactly
        these closed states: ordinary attributes are lowercase
        ``str``/``int``/``date``, because ``String`` is not a token the model
        writes here, it is what the coercion below assigns. The log shows it::

            Coerced unknown attribute type Ticket.status : StatusEnum -> String
            Coerced unknown attribute type Ticket.urgency : UrgencyEnum -> String

        The enumerations were missing from the model's ``classes`` list, not
        from its intent. Recover them instead of erasing them.

        Detection is deterministic. Only the literal NAMES need language - a
        specification says "the guests have not arrived yet", not
        NOT_ARRIVED - so they come from one narrow structured call, made only
        when there is something to recover (no candidates, no call, so a
        model that declares its enumerations pays nothing). The repair fails
        closed: whatever is not recovered is left untouched for the existing
        guard to coerce exactly as before.
        """
        classes = system_spec.get("classes")
        if not isinstance(classes, list) or not request_text:
            return

        declared = {
            cls["className"] for cls in classes
            if isinstance(cls, dict) and isinstance(cls.get("className"), str)
        }
        candidates: Dict[str, List[str]] = {}
        for cls in classes:
            if not isinstance(cls, dict) or cls.get("isEnumeration"):
                continue
            for attr in cls.get("attributes") or []:
                if not isinstance(attr, dict):
                    continue
                type_name = attr.get("type")
                if not isinstance(type_name, str) or not type_name.strip():
                    continue
                type_name = type_name.strip()
                if (type_name.lower() in self._PRIMITIVE_ATTR_TYPES
                        or type_name in declared
                        # A type that is not already a valid identifier would
                        # become an invalid CLASS name here, and
                        # _sanitize_identifier_names has already run. Leave it
                        # to the coercion below, as today.
                        or _VALID_IDENTIFIER_RE.match(type_name) is None
                        # Same population the coercion below calls hallucinated:
                        # a PascalCase type naming nothing in the spec. No name
                        # pattern beyond that — "DayOfWeek" is as much an
                        # enumeration as "OrderStatus", and the recovery call is
                        # what decides, answering "no fixed set" for a genuine
                        # hallucination.
                        or not type_name[:1].isupper()):
                    continue
                candidates.setdefault(type_name, []).append(
                    f"{cls.get('className')}.{attr.get('name')}")
        if not candidates:
            return

        wanted = "\n".join(
            f"- {type_name} (referenced by {', '.join(sorted(owners))})"
            for type_name, owners in sorted(candidates.items())
        )
        prompt = class_prompts.enumeration_recovery_prompt(wanted, request_text)
        try:
            recovered = self.predict_structured(
                prompt,
                RecoveredEnumerationsSpec,
                system_prompt=class_prompts.ENUMERATION_RECOVERY_SYSTEM_PROMPT,
                model=MODEL_GENERATION_SMALL,
            )
        except Exception as exc:  # noqa: BLE001 - recovery is best-effort
            logger.warning(
                "[ClassDiagram] Enumeration recovery failed (%s); leaving %d "
                "undeclared type(s) to the class-typed-attribute guard",
                exc, len(candidates),
            )
            return

        added = 0
        for entry in recovered.enumerations:
            type_name = (entry.typeName or "").strip()
            if type_name not in candidates or type_name in declared:
                continue
            literals: List[str] = []
            seen: set = set()
            for literal in entry.literals:
                # UPPER_SNAKE, keeping the underscores: _to_identifier() would
                # camelCase "NOT_ARRIVED" into "notArrived" and lose them.
                name = re.sub(r"[^A-Za-z0-9]+", "_", str(literal or "")).strip("_").upper()
                if name[:1].isdigit():
                    name = "_" + name
                if not name or name in seen:
                    continue
                seen.add(name)
                literals.append(name)
            if len(literals) < 2:
                # One value is not a choice, and none means the specification
                # closed nothing. Either way leave it to the existing guard.
                continue
            classes.append({
                "className": type_name,
                "attributes": [
                    {"name": literal, "type": None, "visibility": "public",
                     "isDerived": False, "defaultValue": None,
                     "isOptional": False, "isExternalId": False, "isId": False,
                     "minValue": None, "maxValue": None, "maxLength": None}
                    for literal in literals
                ],
                "methods": [],
                "isAbstract": False,
                "isEnumeration": True,
            })
            declared.add(type_name)
            added += 1
            logger.info(
                "[ClassDiagram] Declared enumeration %s(%s) referenced by %s",
                type_name, ", ".join(literals), ", ".join(candidates[type_name]),
            )
        if added:
            logger.info(
                "[ClassDiagram] Undeclared-enumeration guard: %d of %d recovered",
                added, len(candidates),
            )

    def _reaches_through_role(
        self, relationships: List[Any], owner: str, target: str, role: str,
        *, exact: bool = False,
    ) -> bool:
        """True when *owner* already has an association end to *target* that
        states the link *role* names.

        That is an end of that name (an unnamed end is named after its class),
        or, unless *exact*, an end named after the target class when *role*
        is too (``book`` beside ``books``). An end with a role of its own is a
        different link: ``referredBy`` beside ``customer``, ``billingAddress``
        beside ``shippingAddress``.
        """
        wanted = (role or "").strip().lower()
        plain = not exact and (not wanted or self._is_default_end_name(wanted, target))
        for rel in relationships:
            if (not isinstance(rel, dict)
                    or self._spec_rel_type(rel) in self._SPEC_NON_END_REL_TYPES):
                continue
            for near, far in (("source", "target"), ("target", "source")):
                if rel.get(near) != owner or rel.get(far) != target:
                    continue
                end = self._spec_role(rel, far) or target.lower()
                if end.lower() == wanted or (plain and self._is_default_end_name(end, target)):
                    return True
        return False

    def _link_attribute_to_class(
        self, relationships: List[Any], owner: str, attr: Dict[str, Any], target: str,
        *, many: bool = False, in_use: bool = False,
    ) -> bool:
        """Add the Association ``owner -> target`` that *attr* stands for,
        unless the two classes are already linked for that role.

        *many*: the attribute holds a collection of the target. *in_use*: a
        rule or a method body reads the attribute, so an end of exactly its
        name must exist afterwards. Returns whether an association was added.
        """
        role = attr.get("name") or self._to_camel_case(target)
        if self._reaches_through_role(relationships, owner, target, role, exact=in_use):
            logger.info(
                "[ClassDiagram] Dropped attribute %s.%s: %s is already linked "
                "to %s for that role", owner, attr.get("name"), owner, target,
            )
            return False
        relationships.append({
            "type": "Association",
            "source": owner,
            "target": target,
            "sourceMultiplicity": "0..*",
            "targetMultiplicity": (
                "0..*" if many else "0..1" if attr.get("isOptional") else "1"),
            "name": role,
            "sourceRole": None,
            "associationClass": None,
        })
        logger.info(
            "[ClassDiagram] Rewrote attribute %s.%s into an Association to %s",
            owner, attr.get("name"), target,
        )
        return True

    # 'List[Item]', 'Set<Item>', 'Item[]': a collection of one named type.
    _COLLECTION_TYPE_RE = re.compile(
        r"^(?:(?:list|set|sequence|collection|array|iterable)\s*[\[<]\s*(\w+)\s*[\]>]"
        r"|(\w+)\s*\[\s*\])$",
        re.IGNORECASE,
    )

    def _rewrite_class_typed_attributes(self, system_spec: Dict[str, Any]) -> None:
        """Convert an attribute TYPED as another class into an Association.

        The deterministic FastAPI/SQLAlchemy/Pydantic generators accept only
        primitive + enum attribute types. A class-typed attribute (e.g.
        ``PointOfInterest.location : Location``) raises "unsupported attribute
        type" and forces the expensive LLM-from-scratch rebuild. This guard
        rewrites such an attribute into an ``Association`` owner->target (role
        = the attribute name, so ``startLocation``/``endLocation`` stay
        distinct); a collection of a class (``items : List[Item]``) becomes a
        to-many one. No association is added when the owner already reaches the
        target through that role (:meth:`_reaches_through_role`); the attribute
        is dropped either way. A PascalCase type naming no class/enum in the
        spec is a hallucinated reference and is coerced to ``String``.

        The INVERSE guard (relationship-to-enum -> attribute) is
        :meth:`_rewrite_enum_relationships`. Mutates *system_spec* in place;
        no-op when every attribute is already a primitive/enum.
        """
        classes = system_spec.get("classes")
        if not isinstance(classes, list):
            return

        class_names: set[str] = set()
        enum_names: set[str] = set()
        for cls in classes:
            if not isinstance(cls, dict):
                continue
            name = cls.get("className")
            if isinstance(name, str) and name:
                class_names.add(name)
                if cls.get("isEnumeration"):
                    enum_names.add(name)
        non_enum_classes = class_names - enum_names

        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list):
            relationships = []
            system_spec["relationships"] = relationships
        references = self._member_references(system_spec)

        converted = 0
        coerced = 0
        for cls in classes:
            if not isinstance(cls, dict) or cls.get("isEnumeration"):
                continue
            owner = cls.get("className")
            attrs = cls.get("attributes")
            if not owner or not isinstance(attrs, list):
                continue
            kept: List[Dict[str, Any]] = []
            for a in attrs:
                if not isinstance(a, dict):
                    kept.append(a)
                    continue
                t = a.get("type")
                if not isinstance(t, str) or not t.strip():
                    kept.append(a)
                    continue
                tt = t.strip()
                alias = self._TYPE_ALIAS_NORMALISATION.get(tt.lower())
                if alias is not None:
                    # A Java-flavoured spelling the frontend already
                    # canonicalises. Without this it matches no primitive,
                    # is not a declared class, and falls to the coercion
                    # below - so a LocalDate silently became a String.
                    a["type"] = alias
                    kept.append(a)
                    continue
                if tt.lower() in self._PRIMITIVE_ATTR_TYPES or tt in enum_names:
                    kept.append(a)  # primitive or valid enum-typed attribute
                    continue
                collection = self._COLLECTION_TYPE_RE.match(tt)
                element = collection.group(1) or collection.group(2) if collection else tt
                if element in non_enum_classes:
                    # class-typed attribute -> association owner -> target;
                    # the attribute is dropped either way
                    if self._link_attribute_to_class(
                            relationships, owner, a, element, many=bool(collection),
                            in_use=self._is_referenced(a.get("name"), references)):
                        converted += 1
                else:
                    # PascalCase but not a known class/enum/primitive -> a
                    # hallucinated type reference; keep the field, make it a String.
                    a["type"] = "String"
                    coerced += 1
                    logger.info(
                        "[ClassDiagram] Coerced unknown attribute type %s.%s : %s "
                        "-> String", owner, a.get("name"), tt,
                    )
                    kept.append(a)
            cls["attributes"] = kept

        if converted or coerced:
            logger.info(
                "[ClassDiagram] Class-typed-attribute guard: %d -> association, "
                "%d -> String", converted, coerced,
            )

    # 'customerId', 'customer_id', 'customerID': a name ending in an id marker.
    _FK_ATTR_NAME_RE = re.compile(r"^(\w+?)(?:_[iI][dD]|(?<=[a-z0-9])I[dD])$")
    _FK_ATTR_TYPES = frozenset({"str", "string"}) | _INTEGER_ATTR_TYPES

    @classmethod
    def _member_references(cls, system_spec: Dict[str, Any]) -> str:
        """The text of the model's own rules and method bodies. A member named
        there is in use: no guard removes or renames it. A rule that does not
        fit the spec (:meth:`_mismatched_constraints`) counts for nothing."""
        mismatched = cls._mismatched_constraints(system_spec)
        parts: List[Any] = [
            c.get("expression") for c in system_spec.get("constraints") or []
            if isinstance(c, dict) and not any(c is m for m in mismatched)
        ]
        for cls in system_spec.get("classes") or []:
            if isinstance(cls, dict):
                parts += [m.get("code") for m in cls.get("methods") or [] if isinstance(m, dict)]
        return "\n".join(p for p in parts if isinstance(p, str))

    @classmethod
    def _mismatched_constraints(cls, system_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The constraints that certainly do not fit *system_spec*: one reads
        ``self.<name>`` where the context's generalization line has no member,
        end or class of that name, or applies a collection operation to a
        class (``Book->select`` without ``allInstances()``)."""
        constraints = [c for c in system_spec.get("constraints") or [] if isinstance(c, dict)]
        if not constraints:
            return []

        def _key(name: str) -> str:
            return name.replace("_", "").lower()

        known: Dict[str, set] = {}
        for c in system_spec.get("classes") or []:
            if isinstance(c, dict) and isinstance(c.get("className"), str):
                known.setdefault(c["className"], set()).update(
                    _key(m["name"]) for m in (c.get("attributes") or []) + (c.get("methods") or [])
                    if isinstance(m, dict) and isinstance(m.get("name"), str))
        class_names = list(known)
        edges: List[tuple] = []
        for rel in system_spec.get("relationships") or []:
            source = rel.get("source") if isinstance(rel, dict) else None
            target = rel.get("target") if isinstance(rel, dict) else None
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            if cls._spec_rel_type(rel) in cls._SPEC_NON_END_REL_TYPES:
                edges.append((source, target))
                continue
            link = rel.get("associationClass")
            link = [link] if isinstance(link, str) and link else []
            for near, far, side in ((source, target, "target"), (target, source, "source")):
                tokens = re.findall(r"\w+", cls._spec_role(rel, side)) + [far] + link
                known.setdefault(near, set()).update(_key(t) for t in tokens)
            # the link class reaches each participant by its class or role name
            roles = re.findall(r"\w+", cls._spec_role(rel, "source") + " " + cls._spec_role(rel, "target"))
            for owner in link:
                known.setdefault(owner, set()).update(_key(t) for t in [source, target] + roles)

        on_class = re.compile(
            r"(?<![\w.])(?:" + "|".join(map(re.escape, class_names)) + r")\s*->"
        ) if class_names else None
        mismatched = []
        for con in constraints:
            expr, context = con.get("expression"), con.get("context")
            if not isinstance(expr, str) or context not in known:
                continue
            expr = re.sub(r"--[^\n]*", "", re.sub(r"'[^']*'", "''", expr))
            names = set().union(*(known.get(n, set()) for n in cls._reach_over_edges(edges, {context})))
            read = re.findall(r"\bself\s*\.\s*([A-Za-z_]\w*)", expr)
            if (any(not n.startswith("ocl") and _key(n) not in names for n in read)
                    or (on_class is not None and on_class.search(expr))):
                mismatched.append(con)
        return mismatched

    @staticmethod
    def _is_referenced(name: Any, references: str) -> bool:
        return isinstance(name, str) and bool(name) and re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", references) is not None

    @staticmethod
    def _request_member_names(request_text: Any) -> FrozenSet[str]:
        """The identifiers written in the request, case and underscores ignored
        (``customerId`` and ``customer_id`` both give ``customerid``)."""
        return frozenset(
            token.replace("_", "").lower()
            for token in re.findall(r"\w+", str(request_text or ""))
        )

    def _rewrite_foreign_key_attributes(
        self, system_spec: Dict[str, Any], request_text: Optional[str] = None,
    ) -> None:
        """Remove an id attribute that restates a link the model already has.

        A string or integer attribute named ``<x>Id`` / ``<x>_id`` is removed
        only when one link certainly stores the same reference. Among the
        association ends of the owner and of its ancestors (an association
        class reaches both classes of its association), exactly one is named
        ``<x>`` or, when none is, exactly one reaches class ``<x>``; that end
        is to-one from the owner's side and required exactly when the
        attribute is; and ``<x>`` is not the owner or a class of its
        generalization chain. An end with a role of its own that disagrees
        with the attribute (an optional ``referredBy`` beside a required
        ``customerId``) is another link to the same class.

        Every other attribute stays, also an id naming a class the owner is not
        linked to: the guard never adds a link. Also kept: an attribute flagged
        ``isExternalId``, one the request names as written, and one a
        constraint or a method body reads.

        Reads the inheritance direction, so it runs after
        :meth:`_fix_inverted_inheritance`. Mutates *system_spec* in place.
        """
        classes = system_spec.get("classes")
        relationships = system_spec.get("relationships")
        if not isinstance(classes, list) or not isinstance(relationships, list):
            return

        def _key(name: str) -> str:
            return name.replace("_", "").lower()

        class_by_key = {
            _key(cls["className"]): cls["className"]
            for cls in classes
            if isinstance(cls, dict) and isinstance(cls.get("className"), str)
            and cls["className"] and not cls.get("isEnumeration")
        }
        inheritance_edges = [
            (rel.get("source"), rel.get("target"))
            for rel in relationships
            if isinstance(rel, dict)
            and self._spec_rel_type(rel) in self._SPEC_NON_END_REL_TYPES
        ]
        references = self._member_references(system_spec)
        named = self._request_member_names(request_text)

        def _ends(owner: str) -> List[Tuple[str, str, tuple]]:
            """(far class, end name as a key, multiplicity) of every end of
            *owner* and its ancestors."""
            line = self._ancestors(inheritance_edges, owner)
            ends = []
            for rel in relationships:
                if (not isinstance(rel, dict)
                        or self._spec_rel_type(rel) in self._SPEC_NON_END_REL_TYPES):
                    continue
                source, target = rel.get("source"), rel.get("target")
                if not isinstance(source, str) or not isinstance(target, str):
                    continue
                if rel.get("associationClass") in line:
                    ends += [(far, _key(far), (1, 1)) for far in (source, target)]
                for near, far, side in ((source, target, "target"),
                                        (target, source, "source")):
                    if near in line:
                        ends.append((far, _key(self._spec_role(rel, side) or far),
                                     self._parse_multiplicity(rel.get(f"{side}Multiplicity"))))
            return ends

        removed = 0
        for cls in classes:
            if not isinstance(cls, dict) or cls.get("isEnumeration"):
                continue
            owner = cls.get("className")
            attrs = cls.get("attributes")
            if not isinstance(owner, str) or not owner or not isinstance(attrs, list):
                continue
            hierarchy = self._reach_over_edges(inheritance_edges, {owner})
            ends = _ends(owner)
            kept: List[Any] = []
            for a in attrs:
                name = a.get("name") if isinstance(a, dict) else None
                match = self._FK_ATTR_NAME_RE.match(name) if isinstance(name, str) else None
                if (match is None or a.get("isExternalId")
                        or str(a.get("type") or "").strip().lower() not in self._FK_ATTR_TYPES
                        or _key(name) in named
                        or self._is_referenced(name, references)
                        or class_by_key.get(_key(match.group(1))) in hierarchy):
                    kept.append(a)
                    continue
                key = _key(match.group(1))
                same = ([e for e in ends if e[1] == key]
                        or [e for e in ends if _key(e[0]) == key])
                lower, upper = same[0][2] if len(same) == 1 else (0, 0)
                if len(same) != 1 or upper > 1 or (lower == 0) != bool(a.get("isOptional")):
                    kept.append(a)
                    continue
                removed += 1
                logger.info(
                    "[ClassDiagram] Dropped foreign-key attribute %s.%s: the "
                    "association to %s already holds that reference",
                    owner, name, same[0][0],
                )
            cls["attributes"] = kept

        if removed:
            logger.info("[ClassDiagram] Foreign-key-attribute guard: %d removed", removed)

    def _break_mandatory_cycles(self, system_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Relax one end of every mandatory creation cycle, keeping the rule as OCL.

        The LLM renders "a booking covers at least one room" as
        ``Booking --[1..*]--> BookedRoom`` while the link class keeps
        ``BookedRoom --[1]--> Booking``. Each class then needs an instance of
        the other to exist first, so the generated ``BookingCreate`` demands a
        ``BookedRoom`` id, ``BookedRoomCreate`` a ``Booking`` id, and the API
        can construct neither. BESSER's
        ``DomainModel._validate_mandatory_cycles`` reports the shape and the
        Spec-Driven Agent refuses to build on it.

        "At least one" is a business invariant, not a creation-time bound:
        ``0..*`` plus ``context Booking inv: self.bookedRooms->size() >= 1``
        states the same rule at the same strength, checked on a complete
        object instead of at insert time. Dependencies are derived as the
        validator derives them — an end with ``min >= 1`` means the class at
        the other end needs this end's type, and a mandatory self-association
        cycles on its own. Per cycle ONE end is relaxed, chosen by: a
        many-valued end (``1..*``) over a single-valued one (``1``), which
        keeps the child's mandatory parent reference — the NOT NULL foreign
        key — intact; then the target end over the source end (the spec's
        named, navigable end, so a composition keeps its whole); then document
        order. Repeats until nothing cycles. The invariant navigates the end
        by the name the converter will give it (``name`` on a target end,
        ``sourceRole`` on a source end, else the lowercased endpoint class)
        because B-OCL resolves it against the context class.

        Mutates *system_spec* in place and returns one ``{"constraint",
        "context", "end", "min"}`` record per relaxed end (empty when nothing
        cycles), so the reply can tell these invariants from the user's.
        """
        relationships = system_spec.get("relationships")
        if not isinstance(relationships, list) or not relationships:
            return []
        order = {id(rel): i for i, rel in enumerate(relationships)}

        def _mandatory_ends() -> List[Dict[str, Any]]:
            """One entry per end with min >= 1: the class at the OTHER end
            (``needer``) cannot be created without this end's type."""
            ends: List[Dict[str, Any]] = []
            for rel in relationships:
                if not isinstance(rel, dict):
                    continue
                if self._spec_rel_type(rel) in self._SPEC_NON_END_REL_TYPES:
                    continue
                src, tgt = rel.get("source"), rel.get("target")
                if not isinstance(src, str) or not isinstance(tgt, str):
                    continue
                if not src or not tgt:
                    continue
                for side, needer, needed in (("target", src, tgt), ("source", tgt, src)):
                    low, up = self._parse_multiplicity(rel.get(f"{side}Multiplicity"))
                    if low >= self._SPEC_UNBOUNDED:
                        low = 0  # a bare "*" parses as (star, star); it means 0..*
                    if low >= 1:
                        ends.append({
                            "rel": rel, "side": side, "needer": needer,
                            "needed": needed, "min": low, "max": up,
                        })
            return ends

        def _find_cycle(ends: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
            needs: Dict[str, List[Dict[str, Any]]] = {}
            for end in ends:
                needs.setdefault(end["needer"], []).append(end)
            for start in needs:
                stack: List[tuple] = [(start, [])]
                seen: set = set()
                while stack:
                    node, path = stack.pop()
                    on_path = [start] + [e["needed"] for e in path]
                    for end in needs.get(node, ()):
                        if end["needed"] in on_path:
                            return path[on_path.index(end["needed"]):] + [end]
                        if end["needed"] not in seen:
                            seen.add(end["needed"])
                            stack.append((end["needed"], path + [end]))
            return None

        constraints = system_spec.get("constraints")
        if not isinstance(constraints, list):
            constraints = []
        taken_names: set = set()
        for con in constraints:
            if not isinstance(con, dict):
                continue
            if isinstance(con.get("name"), str):
                taken_names.add(con["name"].strip())
            match = re.search(r"\binv\s+(\w+)\s*:", str(con.get("expression") or ""))
            if match:
                taken_names.add(match.group(1))

        relaxations: List[Dict[str, Any]] = []
        for _ in range(2 * len(relationships)):  # each pass drops one mandatory end
            cycle = _find_cycle(_mandatory_ends())
            if not cycle:
                break
            victim = min(cycle, key=lambda e: (
                e["max"] <= 1, e["side"] != "target", order[id(e["rel"])],
            ))
            rel, side = victim["rel"], victim["side"]
            before = rel.get(f"{side}Multiplicity")
            rel[f"{side}Multiplicity"] = self._format_multiplicity(0, victim["max"])
            end_name = self._spec_role(rel, side) or rel[side].lower()
            base = f"{end_name}_at_least_{victim['min']}"
            name, counter = base, 2
            while name in taken_names:
                name = f"{base}_{counter}"
                counter += 1
            taken_names.add(name)
            constraint = {
                "context": victim["needer"],
                "expression": (
                    f"context {victim['needer']} inv {name}: "
                    f"self.{end_name}->size() >= {victim['min']}"
                ),
                "name": name,
            }
            constraints.append(constraint)
            relaxations.append({
                "constraint": constraint, "context": victim["needer"],
                "end": end_name, "min": victim["min"],
            })
            logger.info(
                "[ClassDiagram] Relaxed the %s end of %s-%s from %s to %s to break "
                "the mandatory creation cycle %s; kept the rule as OCL invariant '%s'",
                side, rel["source"], rel["target"], before,
                rel[f"{side}Multiplicity"],
                " -> ".join([cycle[0]["needer"]] + [e["needed"] for e in cycle]),
                name,
            )

        if relaxations:
            system_spec["constraints"] = constraints
            logger.info("[ClassDiagram] Broke %d mandatory creation cycle(s)", len(relaxations))
        return relaxations

    def _validate_constraints(self, system_spec: Dict[str, Any]) -> None:
        """Drop OCL constraints whose context isn't a real class in the spec.

        Keeps only constraints with a non-empty ``expression`` whose ``context``
        names a class that actually exists, so a hallucinated context can't reach
        the editor. Mutates *system_spec* in place. No-op when there are none.
        """
        constraints = system_spec.get("constraints")
        if not isinstance(constraints, list) or not constraints:
            return
        class_names = {
            c.get("className")
            for c in system_spec.get("classes", [])
            if isinstance(c, dict) and c.get("className")
        }
        kept: List[Dict[str, Any]] = []
        for con in constraints:
            if not isinstance(con, dict):
                continue
            expr = con.get("expression")
            context = con.get("context")
            if not isinstance(expr, str) or not expr.strip():
                continue
            if context not in class_names:
                logger.info(
                    "[ClassDiagram] Dropped OCL constraint with unknown context %r",
                    context,
                )
                continue
            kept.append(con)
        system_spec["constraints"] = kept
        if kept:
            logger.info("[ClassDiagram] Captured %d OCL constraint(s)", len(kept))

    @staticmethod
    def _enum_names_in_model(current_model: Optional[Dict[str, Any]]) -> set[str]:
        """Return the set of enumeration class names present in *current_model*.

        Enumerations are stored in the editor model as elements with
        ``type == "Enumeration"``.
        """
        names: set[str] = set()
        if not isinstance(current_model, dict):
            return names
        elements = current_model.get("elements")
        if not isinstance(elements, dict):
            return names
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") == "Enumeration":
                name = el.get("name")
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
        return names

    def _rewrite_enum_relationship_mods(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Rewrite add_relationship mods that point at an enumeration.

        A relationship endpoint that is an enumeration — whether the enum
        already exists in *current_model* or is created by an add_class with
        ``isEnumeration=true`` earlier in the same batch — is converted into an
        ``add_attribute`` on the non-enum class, typed as the enum's name. If
        neither endpoint is a real class, the relationship mod is dropped.

        Mutates *spec* in place. No-op when no relationship touches an enum.
        """
        # Normalize to the flat inner-mod list.
        if isinstance(spec.get("modifications"), list):
            mods = spec["modifications"]
            is_batch = True
        elif isinstance(spec.get("modification"), dict):
            mods = [spec["modification"]]
            is_batch = False
        else:
            return

        # Enum names from the existing model plus any enum being added now.
        enum_names = self._enum_names_in_model(current_model)
        for m in mods:
            if not isinstance(m, dict) or m.get("action") != "add_class":
                continue
            changes = m.get("changes") or {}
            if isinstance(changes, dict) and changes.get("isEnumeration"):
                cn = changes.get("className")
                if isinstance(cn, str) and cn.strip():
                    enum_names.add(cn.strip())

        if not enum_names:
            return

        new_mods: List[Dict[str, Any]] = []
        changed = False
        for m in mods:
            if not isinstance(m, dict) or m.get("action") != "add_relationship":
                new_mods.append(m)
                continue
            target = m.get("target") or {}
            src = target.get("sourceClass") if isinstance(target, dict) else None
            tgt = target.get("targetClass") if isinstance(target, dict) else None
            src_is_enum = src in enum_names
            tgt_is_enum = tgt in enum_names
            if not src_is_enum and not tgt_is_enum:
                new_mods.append(m)
                continue

            enum_name = src if src_is_enum else tgt
            other_name = tgt if src_is_enum else src
            changed = True
            if other_name and other_name not in enum_names:
                new_mods.append({
                    "action": "add_attribute",
                    "target": {
                        "className": other_name,
                        "attributeName": self._to_camel_case(enum_name),
                    },
                    "changes": {
                        "name": self._to_camel_case(enum_name),
                        "type": enum_name,
                    },
                })
                logger.info(
                    "[ClassDiagram] Rewrote add_relationship %s<->%s into "
                    "add_attribute %s.%s : %s",
                    src, tgt, other_name, self._to_camel_case(enum_name), enum_name,
                )
            else:
                logger.info(
                    "[ClassDiagram] Dropped add_relationship %s<->%s "
                    "(enum endpoint with no non-enum class)",
                    src, tgt,
                )

        if not changed:
            return

        if is_batch:
            spec["modifications"] = new_mods
        else:
            # Was a single modification; promote to batch only if needed.
            spec.pop("modification", None)
            if len(new_mods) == 1:
                spec["modification"] = new_mods[0]
            else:
                spec["modifications"] = new_mods

    # Matches an explicit trailing list of named entities, e.g. "... with
    # members, tiers, transactions, and rewards" or "... including patients,
    # doctors, appointments, prescriptions". Used only as a deterministic,
    # LLM-free last resort — see ``_extract_named_entities_heuristic`` below.
    _ENTITY_LIST_TRIGGER_RE = re.compile(
        r"\b(?:with|including|involving|having|containing)\s+(.+)$",
        re.IGNORECASE,
    )

    # The per-class fallback's budget: one attempt per call, at most this many
    # classes (1 + 6 calls, against up to 22 before), and a stop after two
    # failed classes in a row (the model cannot answer this shape either). The
    # user has already waited for the failed full call; this keeps the extra
    # wait to about the same again.
    _FALLBACK_MAX_CLASSES = 6
    _FALLBACK_MAX_FAILURES_IN_A_ROW = 2

    @staticmethod
    def _singularize(word: str) -> str:
        """Naive plural -> singular normalization for class naming (Books -> Book)."""
        lower = word.lower()
        if lower.endswith("ies") and len(word) > 3:
            return word[:-3] + "y"
        if lower.endswith(("ses", "xes", "zes", "ches", "shes")):
            return word[:-2]
        if lower.endswith("s") and not lower.endswith("ss"):
            return word[:-1]
        return word

    @classmethod
    def _extract_named_entities_heuristic(cls, text: Optional[str]) -> List[str]:
        """Deterministically pull candidate class names out of an explicit
        entity list in the user's request (e.g. "...with members, tiers,
        transactions, and rewards"). No LLM call involved.

        Used as a last-resort, non-lossy safety net inside
        ``_incremental_system_fallback``: when the LLM-based class-name
        extraction (below) fails or comes back empty, a request that clearly
        names its entities should still yield those classes instead of a
        single generic "Entity" stub. Returns an empty list when no such
        list is found (plain requests like "create a library management
        system" are left untouched).
        """
        if not isinstance(text, str) or not text.strip():
            return []

        match = None
        for m in cls._ENTITY_LIST_TRIGGER_RE.finditer(text):
            match = m  # keep the match closest to the end of the request
        if not match:
            return []

        # Stop at sentence-ending punctuation so trailing clauses (e.g. "...
        # and then generate Django code") don't leak into the entity list.
        fragment = re.split(r"[.!?;]", match.group(1))[0]
        fragment = re.sub(r"\band\b", ",", fragment, flags=re.IGNORECASE).replace("&", ",")

        names: List[str] = []
        seen: set = set()
        for part in fragment.split(","):
            words = re.findall(r"[A-Za-z][A-Za-z0-9]*", part)
            if not words:
                continue
            candidate = cls._singularize(words[-1])
            pascal = candidate[:1].upper() + candidate[1:]
            key = pascal.lower()
            if len(pascal) < 2 or key in seen:
                continue
            seen.add(key)
            names.append(pascal)
        return names[:10]

    def _incremental_system_fallback(
        self,
        user_request: str,
        existing_model: Optional[Dict[str, Any]] = None,
        raw_request: Optional[str] = None,
        failure: Optional[BaseException] = None,
    ) -> Dict[str, Any]:
        """Fallback: try to generate the system by creating classes individually.

        When the full system generation fails, this extracts class names from
        the user's request and generates each one separately, then combines
        them into a system spec. The reply says why the result is partial
        (*failure*, the error of the full generation, in user-facing words).
        """
        logger.info("[ClassDiagram] Attempting incremental fallback generation")

        # Try to extract class names from the request via the LLM first.
        extraction_prompt = (
            "From this request, extract ONLY the class/entity names the user wants. "
            "Return a JSON array of strings. Example: [\"User\", \"Product\", \"Order\"]\n\n"
            f"Request: {user_request}\n\n"
            "Return ONLY the JSON array, no explanations."
        )

        class_names: List[Any] = []
        try:
            response = self.predict_with_retry(extraction_prompt, max_retries=0)
            cleaned = self.clean_json_response(response)
            import json as _json
            parsed_names = _json.loads(cleaned)
            if isinstance(parsed_names, list) and parsed_names:
                class_names = parsed_names
        except Exception as exc:
            logger.warning(f"[ClassDiagram] LLM class-name extraction failed: {exc}")

        if not class_names:
            # Deterministic, LLM-free last resort: pull entity names
            # directly out of an explicit list in the request itself, so a
            # request that clearly names its entities (e.g. "...with members,
            # tiers, transactions, and rewards") never degrades to a single
            # generic "Entity" stub just because the extraction call above
            # also failed/returned malformed JSON.
            class_names = self._extract_named_entities_heuristic(raw_request or user_request)
            if class_names:
                logger.info(
                    f"[ClassDiagram] LLM extraction empty — recovered "
                    f"{len(class_names)} entity name(s) heuristically: {class_names}"
                )

        if not class_names:
            logger.warning("[ClassDiagram] Could not extract any class names")
            return self._error_response(self._SYSTEM_CRASH_MESSAGE, code=ErrorCode.GENERATION_ERROR.value)

        # Generate each class individually, within the budget above.
        names = [name.strip() for name in class_names if isinstance(name, str) and name.strip()]
        classes: List[Dict[str, Any]] = []
        built = failures_in_a_row = 0
        for name in names[:self._FALLBACK_MAX_CLASSES]:
            if failures_in_a_row >= self._FALLBACK_MAX_FAILURES_IN_A_ROW:
                break
            try:
                single_prompt = (
                    f"{self.get_system_prompt()}\n\n"
                    f"User Request: Create a {name} class with appropriate attributes "
                    f"for a system about: {user_request}"
                )
                resp = self.predict_with_retry(single_prompt, max_retries=0)
                spec = self.parse_and_validate(
                    resp,
                    required_keys=SINGLE_CLASS_REQUIRED,
                    optional_keys=SINGLE_CLASS_OPTIONAL,
                    label=f"ClassDiagram.incremental.{name}",
                )
                spec.pop("position", None)
                classes.append(spec)
                built += 1
                failures_in_a_row = 0
                logger.info(f"[ClassDiagram] Incremental: generated class {name}")
            except Exception as exc:
                logger.warning(f"[ClassDiagram] Incremental: failed to generate {name}: {exc}")
                failures_in_a_row += 1
                classes.append({
                    "className": name,
                    "attributes": [
                        {"name": "name", "type": "String", "visibility": "public"},
                    ],
                    "methods": [],
                })

        if not built:
            return self._error_response(
                f"I couldn't build that diagram because {partial_result_reason(failure)}, and building it "
                "one class at a time didn't work either, so your current diagram is unchanged. "
                "Try asking for a smaller part of it first.",
                code=ErrorCode.GENERATION_ERROR.value,
            )
        left_out = names[len(classes):]
        self._strip_surrogate_ids(classes, raw_request or user_request)

        system_spec = {
            "systemName": "System",
            "classes": classes,
            "relationships": [],
        }

        return inject_complete_system(
            system_spec, self.get_diagram_type(), self._partial_system_message(classes, failure, left_out),
        )

    @staticmethod
    def _partial_system_message(
        classes: List[Dict[str, Any]], failure: Optional[BaseException], left_out: Sequence[str] = (),
    ) -> str:
        """The reply of the per-class fallback: why it is partial, what it
        built, what it left out, and the offer to connect the classes."""
        names = ", ".join(f"**{c.get('className', '?')}**" for c in classes)
        if len(classes) == 1:
            built, offer = f"the class I could identify: {names}", "Want me to try the rest again?"
        else:
            built = f"the {len(classes)} classes I could identify, one by one: {names}"
            offer = "They aren't connected yet. Want me to connect them together?"
        missing = ""
        if left_out:
            missing = f" I didn't get to {', '.join(f'**{name}**' for name in left_out)}: ask for them next."
        return (
            f"I couldn't build the whole diagram in one go because "
            f"{partial_result_reason(failure)}, so I created {built}.{missing} {offer}"
        )

    # ------------------------------------------------------------------
    # Message Builders
    # ------------------------------------------------------------------

    def _build_system_message(
        self, spec: Dict[str, Any], relaxations: Sequence[Dict[str, Any]] = (),
        renamed: Sequence[Dict[str, Any]] = (),
        mismatched: Sequence[Dict[str, Any]] = (),
    ) -> str:
        """Build a descriptive message for a complete class diagram spec.

        *relaxations* are the ends ``_break_mandatory_cycles`` made optional;
        their invariants are the agent's, not rules the user stated.
        *renamed* are the association ends ``_ensure_unique_association_ends``
        renamed: the first three are explained, the rest counted.
        *mismatched* are the constraints that do not fit the diagram."""
        system_name = spec.get("systemName", "System")
        classes = spec.get("classes", [])
        rels = spec.get("relationships", [])
        class_names = [c.get("className", "?") for c in classes[:5]]
        msg = f"Your **{system_name}** spec is ready"
        if class_names:
            msg += f" — it captures {', '.join(f'**{n}**' for n in class_names)}"
            if len(classes) > 5:
                msg += f" and {len(classes) - 5} more"
            if rels:
                msg += f", with {len(rels)} relationship(s) linking them"
        elif rels:
            msg += f", with {len(rels)} relationship(s) between them"
        msg += "."
        for r in renamed[:3]:
            member = "an attribute" if r["attribute"] else "another link"
            msg += (f" {r['owner']}'s link to {r['other']} is now called **{r['new']}**, "
                    f"because {r['holder']} already has {member} named **{r['old']}**.")
        if len(renamed) > 3:
            msg += f" {len(renamed) - 3} more association end(s) were renamed the same way."
        # The editor draws every constraint as an OCL box on its class.
        constraints = [c for c in spec.get("constraints") or [] if isinstance(c, dict)]
        agent_made = [r for r in relaxations if any(r["constraint"] is c for c in constraints)]
        user_rules = len(constraints) - len(agent_made)
        if user_rules == 1:
            msg += " I also added the rule you stated as an OCL constraint."
        elif user_rules > 1:
            msg += f" I also added the {user_rules} rules you stated as OCL constraints."
        if agent_made:
            ends = " and ".join(f"**{r['context']}.{r['end']}**" for r in agent_made)
            if len(agent_made) == 1:
                kept = f"is optional in the diagram and its minimum of {agent_made[0]['min']} is kept as an OCL rule"
            else:
                kept = "are optional in the diagram and their minimums are kept as OCL rules"
            msg += f" {ends} {kept}, so no class needs another to exist before it can be created."
        if mismatched:
            names = ", ".join(f"**{c.get('name') or c.get('context')}**" for c in mismatched)
            if len(mismatched) == 1:
                msg += f" The rule {names} refers to something the diagram does not have, so it needs correcting."
            else:
                msg += f" The rules {names} refer to something the diagram does not have, so they need correcting."
        return msg

    # ------------------------------------------------------------------
    # Missing-target validation (drop phantom removals/edits)
    # ------------------------------------------------------------------

    # Actions that reference something that must ALREADY exist (removals /
    # in-place edits). Additions are never validated here.
    _MUST_EXIST_ACTIONS = frozenset({
        "remove_element", "modify_class",
        "modify_attribute", "modify_method", "modify_relationship",
    })

    @staticmethod
    def _clean_member_name(raw: Optional[str]) -> str:
        """Reduce a displayed member to its bare name.

        Handles both shapes the editor stores:

            "email: str"                -> "email"      (attribute)
            "+follow(user: User): bool" -> "follow"     (method)

        The parameter list MUST be cut before the ``:`` split: in a method the
        first ``:`` belongs to a PARAMETER, not a return type, so
        ``follow(user: User)`` would become ``"follow(user"`` and never match a
        bare "follow" (every method lookup and method-related auto-fix would
        fail).
        """
        name = (raw or "").strip()
        if name and name[0] in "+-#~":
            name = name[1:].strip()
        if "(" in name:                       # method: everything before the params
            name = name.split("(", 1)[0].strip()
        elif ":" in name:                     # attribute: drop the type suffix
            name = name.split(":", 1)[0].strip()
        return name

    # Every element type the editor finds a class by name among.
    _CLASS_LIKE_TYPES = _CLASS_ELEMENT_TYPES | {"Enumeration"}

    def _build_model_index(
        self, current_model: Optional[Dict[str, Any]],
    ) -> tuple[set, set, set]:
        """Return ``(class_names, attr_names, method_names)`` (all lowercased)
        present in *current_model*, for validating modification targets.

        Handles the Apollon editor format (attributes/methods stored as separate
        ``ClassAttribute``/``ClassMethod`` elements linked to their class by
        ``owner``) AND an inline format (a class element carrying an
        ``attributes``/``methods`` list or dict).
        """
        class_names: set = set()
        attr_names: set = set()
        method_names: set = set()
        if not isinstance(current_model, dict):
            return class_names, attr_names, method_names
        elements = current_model.get("elements")
        if not isinstance(elements, dict):
            return class_names, attr_names, method_names

        def _add_inline_members(container: Dict[str, Any]) -> None:
            for key, bucket in (("attributes", attr_names), ("methods", method_names)):
                members = container.get(key)
                if isinstance(members, dict):
                    members = list(members.values())
                if not isinstance(members, list):
                    continue
                for mem in members:
                    nm = mem.get("name") if isinstance(mem, dict) else (mem if isinstance(mem, str) else None)
                    if isinstance(nm, str) and nm.strip():
                        bucket.add(self._clean_member_name(nm).lower())

        for el in elements.values():
            if not isinstance(el, dict):
                continue
            el_type = el.get("type")
            name = el.get("name")
            if el_type in self._CLASS_LIKE_TYPES or (
                el_type is None and isinstance(el.get("attributes"), (list, dict))
            ):
                if isinstance(name, str) and name.strip():
                    class_names.add(name.strip().lower())
                _add_inline_members(el)
            elif el_type == "ClassAttribute":
                if isinstance(name, str) and name.strip():
                    attr_names.add(self._clean_member_name(name).lower())
            elif el_type == "ClassMethod":
                if isinstance(name, str) and name.strip():
                    method_names.add(self._clean_member_name(name).lower())

        return class_names, attr_names, method_names

    @staticmethod
    def _class_links(
        current_model: Optional[Dict[str, Any]], mods: Optional[list] = None,
    ) -> Optional[FrozenSet[FrozenSet[str]]]:
        """Lowercased name pairs of the elements each relationship connects, in
        either order as the editor matches them, or ``None`` when the model has
        no relationship map. A class renamed by a ``modify_class`` in *mods* is
        also found by its new name, and a link an ``add_relationship`` in *mods*
        creates is included."""
        if not isinstance(current_model, dict):
            return None
        elements, relationships = current_model.get("elements"), current_model.get("relationships")
        if not isinstance(elements, dict) or not isinstance(relationships, dict):
            return None

        def _name(end: Any) -> Optional[str]:
            el = elements.get(end.get("element")) if isinstance(end, dict) else None
            name = el.get("name") if isinstance(el, dict) else None
            return name.strip().lower() if isinstance(name, str) else None

        renames: Dict[str, str] = {}
        for m in mods or []:
            target, changes = (m.get("target"), m.get("changes")) if isinstance(m, dict) else (None, None)
            if (m.get("action") == "modify_class" and isinstance(target, dict) and isinstance(changes, dict)
                    and isinstance(target.get("className"), str) and isinstance(changes.get("name"), str)):
                renames[target["className"].strip().lower()] = changes["name"].strip().lower()
        links = set()
        for rel in relationships.values():
            if not isinstance(rel, dict):
                continue
            src, tgt = _name(rel.get("source")), _name(rel.get("target"))
            if src is None or tgt is None:
                continue
            links.add(frozenset((src, tgt)))
            links.add(frozenset((renames.get(src, src), renames.get(tgt, tgt))))
        # The editor applies ops in order: a link an add_relationship in the batch creates is found too.
        for m in mods or []:
            target = m.get("target") if isinstance(m, dict) and m.get("action") == "add_relationship" else None
            src, tgt = (target.get("sourceClass"), target.get("targetClass")) if isinstance(target, dict) else (None, None)
            if isinstance(src, str) and isinstance(tgt, str):
                src, tgt = src.strip().lower(), tgt.strip().lower()
                links.add(frozenset((renames.get(src, src), renames.get(tgt, tgt))))
        return frozenset(links)

    @staticmethod
    def _number(value: Any) -> str:
        return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)

    @classmethod
    def _attribute_details(cls, changes: Dict[str, Any], *, new: bool) -> List[str]:
        """What an edit sets on an attribute, in words, in the order a reader expects.

        Read from the edit that is sent, never from the model's prose. For a new
        attribute (*new*) a flag that is off is not worth a word.
        """
        details: List[str] = []
        if isinstance(changes.get("type"), str) and changes["type"].strip():
            details.append(f"type {changes['type'].strip()}")
        for field, on, off in (
            ("isId", "the primary key", "no longer the primary key"),
            ("isExternalId", "an identifier", "no longer an identifier"),
            ("isOptional", "optional", "required"),
            ("isDerived", "derived", "no longer derived"),
        ):
            if changes.get(field) is True:
                details.append(on)
            elif changes.get(field) is False and not new:
                details.append(off)
        low, high = changes.get("minValue"), changes.get("maxValue")
        if low is not None and high is not None:
            details.append(f"from {cls._number(low)} to {cls._number(high)}")
        elif low is not None:
            details.append(f"at least {cls._number(low)}")
        elif high is not None:
            details.append(f"at most {cls._number(high)}")
        length = changes.get("maxLength")
        if length == 0 and not new:
            details.append("no maximum length")
        elif length:
            details.append(f"at most {length} characters")
        precision, scale = changes.get("precision"), changes.get("scale")
        if precision == 0:
            details.append("no limit on its digits")
        elif precision is not None:
            details.append(f"at most {precision} digits, {scale or 'none'} of them after the point")
        elif scale is not None:
            details.append(f"{scale or 'no'} digits after the point")
        default = changes.get("defaultValue")
        if isinstance(default, str) and default.strip():
            details.append(f"default {default.strip()}")
        elif default == "" and not new:
            details.append("no default")
        visibility = changes.get("visibility")
        if visibility and not (new and visibility == "public"):
            details.append(str(visibility))
        return details

    @classmethod
    def _refactoring_line(
        cls, mod: Dict[str, Any], lines: List[Tuple[Dict[str, Any], str]], sent: List[Dict[str, Any]],
    ) -> Optional[str]:
        """The one sentence for all edits a refactoring was expanded into, while they are all sent.
        Of a new enumeration it is written from the edits, whose values the checks may have changed."""
        text = next((line for sub, line in lines if sub is mod), None)
        # By identity: a second answer may write the same refactoring again.
        group = [sub for sub, line in lines if line is text]
        if text is None or not all(any(sub is m for m in sent) for sub in group):
            return None
        new = group[0].get("changes") or {}
        if group[0].get("action") == "add_class" and new.get("isEnumeration"):
            return cls._enumeration_sentence(new, group[1]["target"] if len(group) > 1 else {})
        return text

    @staticmethod
    def _enumeration_sentence(changes: Dict[str, Any], used_by: Dict[str, Any]) -> str:
        """What add_enum did: the new enumeration, its values and the attribute it types."""
        values = ", ".join(f"`{a['name']}`" for a in changes["attributes"])
        use = f" (used by **{used_by['className']}**.`{used_by['attributeName']}`)" if used_by else ""
        return f"Created enumeration **{changes['className']}** with values: {values}{use}."

    @staticmethod
    def _with_new_enumerations(elements: Optional[Dict[str, Any]], sent: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """*elements* with the enumerations that the edits *sent* add or make of a class:
        what is added to one is a value, not an attribute."""
        made = [(m.get("target") if m.get("action") == "modify_class" else m["changes"]).get("className") for m in sent
                if m.get("action") in ("modify_class", "add_class") and (m.get("changes") or {}).get("isEnumeration")]
        return {**(elements or {}), **{f"new {name}": {"name": name, "type": "Enumeration"} for name in made}}

    def _with_removed_links(self, sentence: str, mod: Dict[str, Any], model: Optional[Dict[str, Any]]) -> str:
        """*sentence* for the removal of a class, naming the relationships that go with it."""
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        name = str(target.get("className") or "").strip()
        if mod.get("action") != "remove_element" or not name or not sentence.endswith(".") or any(
                target.get(k) for k in ("attributeName", "methodName", "constraintName", "relationshipName",
                                        "relationshipId", "sourceClass", "targetClass", "removeAll")):
            return sentence
        others = self._links_of(name, model) if isinstance(model, dict) else []
        if not others:
            return sentence
        listed = ", ".join(f"**{self._sanitize_target_name(n)}**" for n in dict.fromkeys(others))
        noun = "relationship" if len(others) == 1 else "relationships"
        return f"{sentence[:-1]} and its {len(others)} {noun} (with {listed})."

    def _links_of(self, class_name: str, model: Dict[str, Any]) -> List[str]:
        """Names of the classes linked to *class_name*, one per relationship."""
        elements, relationships = model.get("elements"), model.get("relationships")
        if not isinstance(elements, dict) or not isinstance(relationships, dict):
            return []
        ids = {eid for eid, el in elements.items() if isinstance(el, dict)
               and el.get("type") in self._CLASS_LIKE_TYPES and str(el.get("name") or "").strip() == class_name}
        others: List[str] = []
        for rel in relationships.values():
            ends = [(rel.get(end) or {}).get("element") for end in ("source", "target")] if isinstance(rel, dict) else []
            if len(ends) == 2 and (ends[0] in ids or ends[1] in ids) and relationship_kind(rel):
                other = elements.get(ends[1] if ends[0] in ids else ends[0])
                others.append(str((other or {}).get("name") or "").strip() or "?")
        return others

    def _describe_modification(
        self, action: str, target: dict, mod: Optional[dict] = None, elements: Optional[Dict[str, Any]] = None,
    ) -> str:
        """One sentence that says what the edit does to the diagram, with the
        values it sets. Everything is read from the edit and the current model."""
        changes = (mod or {}).get("changes") if isinstance(mod, dict) else None
        changes = changes if isinstance(changes, dict) else {}
        clean = self._sanitize_target_name
        owner_name = str(target.get("className") or "").strip()
        owner_is_enum = any(
            isinstance(el, dict) and el.get("type") == "Enumeration" and str(el.get("name") or "").strip() == owner_name
            for el in (elements or {}).values()
        ) if owner_name else False

        new_class = changes.get("className") if action == "add_class" else None
        if new_class:
            is_enum = bool(changes.get("isEnumeration"))
            names = [a.get("name") for a in changes.get("attributes") or [] if isinstance(a, dict) and a.get("name")]
            kind = "enumeration" if is_enum else "abstract class" if changes.get("isAbstract") else "class"
            msg = f"Added the **{clean(new_class)}** {kind}"
            if names:
                msg += f" with {'the values' if is_enum else 'attributes'}: " + ", ".join(f"`{n}`" for n in names[:5])
                if len(names) > 5:
                    msg += f" (+{len(names) - 5} more)"
            methods = [m.get("name") for m in changes.get("methods") or [] if isinstance(m, dict) and m.get("name")]
            if methods:
                msg += (" and" if names else " with") + " methods: " + ", ".join(f"`{n}`" for n in methods[:5])
            return msg + "."

        constraint = (target.get("constraintName") or "").strip() if action == "remove_element" else ""
        if constraint:
            of_owner = f" from **{clean(owner_name)}**" if owner_name else ""
            return f"Removed OCL constraint **{clean(constraint)}**{of_owner}."

        if action == "add_relationship" and target.get("sourceClass") and target.get("targetClass"):
            source, dest = clean(target["sourceClass"]), clean(target["targetClass"])
            kind = str(changes.get("relationshipType") or "Association").lower()
            if kind == "inheritance":
                return f"**{source}** now inherits from **{dest}**."
            ends = [f"**{n}**" + (f" ({m})" if m else "") for n, m in (
                (source, changes.get("sourceMultiplicity")), (dest, changes.get("targetMultiplicity")))]
            name = changes.get("name") or changes.get("roleName")
            named = f", named **{clean(name)}**" if isinstance(name, str) and name.strip() else ""
            part = f"; **{dest}** is the whole" if whole_part_kind(kind) else ""
            return f"Added {'an' if kind[0] in 'ai' else 'a'} {kind} {ends[0]} → {ends[1]}{named}{part}."

        value = changes.get("name")
        if owner_is_enum and action == "add_attribute" and isinstance(value, str) and value.strip():
            return f"Added value **{clean(value)}** to **{clean(owner_name)}**."  # as it is stored, signs included: A+

        sentence = super()._describe_modification(action, target, mod, elements)
        if owner_is_enum and action in ("add_attribute", "modify_attribute", "remove_element"):
            sentence = sentence.replace(" an attribute ", " a value ").replace(" attribute ", " value ")
        details: List[str] = []
        if action in ("add_attribute", "modify_attribute") and not owner_is_enum:
            details = self._attribute_details(changes, new=action == "add_attribute")
        elif action == "modify_class":
            for field, on, off in (("isAbstract", "now abstract", "no longer abstract"),
                                   ("isEnumeration", "now an enumeration", "no longer an enumeration")):
                if changes.get(field) is not None:
                    details.append(on if changes[field] else off)
        elif action == "modify_relationship":
            ends = [(target.get("sourceClass"), changes.get("sourceMultiplicity")),
                    (target.get("targetClass"), changes.get("targetMultiplicity"))]
            details = [f"{clean(n) if n else 'one end'} {m}" for n, m in ends if m]
            if changes.get("relationshipType"):
                details.append(f"now {'an' if str(changes['relationshipType'])[:1].lower() in 'ai' else 'a'} "
                               f"{str(changes['relationshipType']).lower()}")
            if changes.get("name"):
                details.append(f"named {clean(changes['name'])}")
            if changes.get("roleName"):
                details.append(f"end named {clean(changes['roleName'])}")
        elif action in ("add_method", "modify_method"):
            if isinstance(changes.get("parameters"), list):
                params = ", ".join(": ".join(p[k] for k in ("name", "type") if p.get(k)) for p in changes["parameters"] if isinstance(p, dict))
                details.append(f"parameters ({params})" if params else "no parameters")
            if changes.get("returnType") and changes["returnType"] != "void":
                details.append(f"returns {changes['returnType']}")
            if changes.get("code"):
                details.append("with an implementation")
        elif action == "add_ocl_constraint":
            header = OCL_HEADER_RE.search(str(changes.get("constraint") or ""))
            if header and header.group("name"):
                details.append(header.group("name"))
        if not details or not sentence.endswith("."):
            return sentence
        return f"{sentence[:-1]}: {', '.join(details)}."

    def _known_member_names(self, elements: Optional[Dict[str, Any]]) -> FrozenSet[str]:
        if not isinstance(elements, dict):
            return frozenset()
        _, attr_names, method_names = self._build_model_index({"elements": elements})
        return frozenset(attr_names | method_names)

    def _phantom_note_for_mod(
        self, mod: Dict[str, Any], class_names: set, attr_names: set, method_names: set,
        constraint_labels: FrozenSet[str] = frozenset(),
        class_links: Optional[FrozenSet[FrozenSet[str]]] = None,
        members_of: Optional[Dict[str, Tuple[str, Dict[str, str]]]] = None,
    ) -> Optional[str]:
        """Return a plain-language "couldn't find" note when *mod* removes or
        edits a target that doesn't exist in the model, else ``None`` (keep it).

        An attribute or method is looked for on the class the edit names and on
        its generalization line (*members_of*, :meth:`_members_by_class`): the
        editor looks there only, and takes a member whose name merely contains
        the wanted one, so "remove name from Customer" deleted ``fullName``
        because Product has a ``name``. Without *members_of*, or for a class
        the model does not have, a member counts as missing when no class has
        it. Additions are never validated.
        *class_links*: the connected class-name pairs (:meth:`_class_links`);
        ``None`` skips the connection check.
        """
        action = mod.get("action")
        if action not in self._MUST_EXIST_ACTIONS:
            return None
        target = mod.get("target")
        if not isinstance(target, dict):
            return None

        verb = "remove" if action == "remove_element" else "update"
        cn = (target.get("className") or "").strip()
        attr = (target.get("attributeName") or "").strip()
        meth = (target.get("methodName") or "").strip()
        src = (target.get("sourceClass") or "").strip()
        tgt = (target.get("targetClass") or "").strip()
        constraint = (target.get("constraintName") or "").strip()

        # 0) OCL constraint target — checked first: its className is the
        #    constraint's context, not a class to remove.
        if constraint:
            if constraint.lower() not in constraint_labels:
                return f"I couldn't find an OCL constraint named **{constraint}** to {verb}."
            return None

        def _member_note(kind: str, noun: str, named: str, known: set) -> Optional[str]:
            # The editor finds the member by target.<kind>Name, then changes.name
            # (ClassDiagramModifier modifyAttribute / modifyMethod); a removal
            # only by its target.
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
            candidates = [named] if action == "remove_element" else [named, changes.get("name")]
            candidates = [c.strip() for c in candidates if isinstance(c, str) and c.strip()]
            # A real member is kept whatever it is called: "first-name" is
            # exactly what a hyphen-error repair renames.
            owner_name, own = (members_of or {}).get(cn.lower(), (cn, None))
            if own is not None:
                wanted = [self._clean_member_name(c).lower() for c in candidates]
                if any(w in own for w in wanted):
                    return None
                if any(w in known for w in wanted):
                    # Another class has it; this one does not. Name what this one has that is close.
                    asked = self._clean_member_name(candidates[0])
                    close = [shown for key, shown in own.items() if asked.lower() in key or key in asked.lower()]
                    hint = (
                        f" It has **{close[0]}**: say so if you meant that one." if len(close) == 1
                        else f" It has {', '.join(f'**{c}**' for c in close[:4])}: which one did you mean?" if close
                        else ""
                    )
                    return f"**{owner_name}** has no **{asked}** {noun} to {verb}.{hint}"
            elif any(self._clean_member_name(c).lower() in known for c in candidates) and (
                    not members_of or not cn or cn.lower() in class_names):
                return None
            # Missing, or not a name (prose, garbled tokens): ask instead of quoting it.
            if own is None and members_of and cn and cn.lower() not in class_names and self._member_name(cn):
                return f"I couldn't find **{cn}** to {verb} its {noun} **{candidates[0] if candidates else ''}**."
            quoted = self._member_name(named, frozenset(known))
            if not quoted:
                owner = self._member_name(cn)
                of_owner = f" of **{owner}**" if owner else ""
                return f"I couldn't tell which {kind}{of_owner} to {verb}. Which one did you mean?"
            return f"I couldn't find a **{quoted}** {noun} to {verb}."

        # 1) Attribute target — missing only when absent everywhere.
        if attr or action == "modify_attribute":
            return _member_note("attribute", "field", attr, attr_names)
        # 2) Method target.
        if meth or action == "modify_method":
            return _member_note("method", "method", meth, method_names)
        # 3) Relationship target (by endpoints) — missing when a named endpoint
        #    class doesn't exist.
        if src or tgt:
            missing = [c for c in (src, tgt) if c and c.lower() not in class_names]
            if missing:
                if src and tgt:
                    return (
                        f"I couldn't find a connection between **{src}** and "
                        f"**{tgt}** to {verb}."
                    )
                return f"I couldn't find **{missing[0]}** to {verb} a connection for."
            # Both classes exist but nothing connects them: the editor changes nothing.
            if src and tgt and class_links is not None and frozenset((src.lower(), tgt.lower())) not in class_links:
                return (
                    f"I couldn't find a connection between **{src}** and "
                    f"**{tgt}** to {verb}."
                )
            return None
        # 4) Class target (remove a class, rename a class, …).
        if cn:
            if cn.lower() not in class_names:
                return f"I couldn't find **{cn}** to {verb}."
            return None
        return None

    def _find_plain_spellings(self, mods: List[Dict[str, Any]], current_model: Optional[Dict[str, Any]]) -> None:
        """Point a target written with accents at the element stored with plain letters.

        A new name gets plain letters (Élève -> Eleve, capacité -> capacite),
        so the user, and the model after them, go on saying Élève. A target
        that names nothing in the model as written, and something in its
        plain form, means that element. Mutates *mods* in place.
        """
        members = self._members_by_class(current_model)
        if not members:
            return
        every_member = {key: name for _, own in members.values() for key, name in own.items()}

        def plain(name: Any) -> str:
            return self._plain_letters(name).strip().lower() if isinstance(name, str) else ""

        for mod in mods:
            target = mod.get("target") if isinstance(mod.get("target"), dict) else None
            if target is None or mod.get("action") == "add_class":
                continue
            for key in ("className", "sourceClass", "targetClass"):
                name = target.get(key)
                if isinstance(name, str) and name.strip().lower() not in members and plain(name) in members:
                    target[key] = members[plain(name)][0]
            own = members.get(str(target.get("className") or "").strip().lower(), ("", every_member))[1]
            for key in ("attributeName", "methodName"):
                name = self._clean_member_name(target.get(key)) if isinstance(target.get(key), str) else ""
                if name and name.lower() not in own and plain(name) in own:
                    target[key] = own[plain(name)]

    def _members_by_class(
        self, current_model: Optional[Dict[str, Any]], mods: Optional[list] = None,
    ) -> Dict[str, Tuple[str, Dict[str, str]]]:
        """Lowercased class name -> ``(name, {lowercased member: member})`` with the
        attributes, values and methods of the class and of its generalization
        line, plus those the batch *mods* adds there. A class the batch renames
        is also found under its new name."""
        classes = self._existing_classes(current_model)
        elements = (current_model or {}).get("elements") or {}
        shown: Dict[str, Dict[str, str]] = {eid: {} for eid in classes}
        for el in elements.values():
            if isinstance(el, dict) and el.get("owner") in shown and el.get("type") in ("ClassAttribute", "ClassMethod"):
                name = self._clean_member_name(el.get("name"))
                if name:
                    shown[el["owner"]][name.lower()] = name
        members: Dict[str, Tuple[str, Dict[str, str]]] = {}
        for eid, cls in classes.items():
            own: Dict[str, str] = {}
            for line_id in self._inheritance_closure(current_model, {eid}):
                own.update(shown.get(line_id, {}))
            members[cls["name"].lower()] = (cls["name"], own)
        for mod in mods or []:
            target, changes = (mod.get("target"), mod.get("changes")) if isinstance(mod, dict) else (None, None)
            if not isinstance(target, dict) or not isinstance(changes, dict):
                continue
            owner = members.get(str(target.get("className") or "").strip().lower())
            new = changes.get("name")
            if mod.get("action") == "modify_class" and owner and isinstance(new, str) and new.strip():
                members[new.strip().lower()] = (new.strip(), owner[1])
            elif owner and isinstance(new, str) and new.strip() and mod.get("action") in ("add_attribute", "add_method"):
                owner[1][self._clean_member_name(new).lower()] = self._clean_member_name(new)
        return members

    @staticmethod
    def _rewrite_renamed_class_refs(mod_list: List[Dict[str, Any]]) -> None:
        """Point class references in steps after a rename at the new name.

        The browser applies steps in order, so a later step that still names
        the old class finds nothing.
        """
        renames: Dict[str, str] = {}
        for mod in mod_list:
            if not isinstance(mod, dict):
                continue
            target = mod.get("target")
            changes = mod.get("changes")
            if mod.get("action") == "add_class":
                # The new class has the name from here on.
                added = changes.get("className") if isinstance(changes, dict) else None
                renames.pop(str(added or "").strip().lower(), None)
                continue
            if isinstance(target, dict) and renames:
                for key in ("className", "sourceClass", "targetClass"):
                    value = target.get(key)
                    if isinstance(value, str) and value.strip().lower() in renames:
                        target[key] = renames[value.strip().lower()]
            if (mod.get("action") == "modify_class" and isinstance(target, dict)
                    and isinstance(changes, dict) and isinstance(changes.get("name"), str)
                    and changes["name"].strip() and isinstance(target.get("className"), str)):
                record_rename(renames, target["className"].strip(), changes["name"].strip())

    def _drop_phantom_target_ops(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Drop removal/modify ops whose named target is absent from the model.

        Returns a list of plain-language "couldn't find …" notes (one per dropped
        op) for the user. Additions are never touched. Mutates *spec* in place,
        rewriting its ``modification``/``modifications`` payload with the ops that
        survived. When every op is dropped the spec is left with no ops (the
        caller surfaces the notes as a plain message instead).
        """
        if not isinstance(spec, dict) or spec.get("action") != Action.MODIFY_MODEL:
            return []
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict) or not elements:
            # No model to validate against → don't drop anything.
            return []

        if isinstance(spec.get("modifications"), list):
            mods = spec["modifications"]
        elif isinstance(spec.get("modification"), dict):
            mods = [spec["modification"]]
        else:
            return []

        class_names, attr_names, method_names = self._build_model_index(current_model)
        # The editor applies ops in order: a class renamed in this batch is found by its new name.
        class_names |= {
            m["changes"]["name"].strip().lower() for m in mods
            if isinstance(m, dict) and m.get("action") == "modify_class"
            and isinstance(m.get("changes"), dict) and isinstance(m["changes"].get("name"), str)
        } | {
            name for m in mods if isinstance(m, dict) and m.get("action") == "add_class" for name in self._classes_of(m)
        }
        constraint_labels = frozenset(b["label"].lower() for b in ocl_constraint_blocks(current_model))
        class_links = self._class_links(current_model, mods)
        members_of = self._members_by_class(current_model, mods)

        kept: List[Any] = []
        notes: List[str] = []
        for mod in mods:
            note = (
                self._phantom_note_for_mod(
                    mod, class_names, attr_names, method_names, constraint_labels, class_links, members_of,
                )
                if isinstance(mod, dict) else None
            )
            if note is None:
                kept.append(mod)
            else:
                notes.append(note)
                logger.info(
                    f"[ClassDiagram] Dropped phantom-target op "
                    f"({mod.get('action')}): {note}"
                )

        if not notes:
            return []

        spec.pop("modification", None)
        spec.pop("modifications", None)
        if len(kept) == 1:
            spec["modification"] = kept[0]
        elif kept:
            spec["modifications"] = kept
        return notes

    # The editor's TYPE_ALIASES (typeNormalization.ts): the type it stores for a requested one.
    _EDITOR_TYPE_ALIASES = {
        "string": "str", "String": "str", "STRING": "str",
        "integer": "int", "Integer": "int", "INTEGER": "int", "long": "int", "Long": "int",
        "double": "float", "Double": "float", "DOUBLE": "float", "Float": "float", "FLOAT": "float",
        "number": "float", "Number": "float", "decimal": "float", "Decimal": "float",
        "BigDecimal": "float", "bigdecimal": "float",
        "boolean": "bool", "Boolean": "bool", "BOOLEAN": "bool",
        "Date": "date", "DATE": "date", "LocalDate": "date", "localDate": "date",
        "DateTime": "datetime", "DATETIME": "datetime", "Timestamp": "datetime", "timestamp": "datetime",
        "LocalDateTime": "datetime", "localDateTime": "datetime",
        "Time": "time", "TIME": "time", "LocalTime": "time",
        "object": "any", "Object": "any", "void": "any", "Void": "any",
        "UUID": "str", "Uuid": "str", "uuid": "str", "GUID": "str",
        "byte": "int", "Byte": "int", "short": "int", "Short": "int",
        "char": "str", "Char": "str", "Character": "str",
    }
    # changes field -> the attribute element's field and the value the editor assumes when it is absent.
    _ATTRIBUTE_CHANGE_FIELDS = {
        "visibility": ("visibility", "public"),
        "isDerived": ("isDerived", False),
        "isOptional": ("isOptional", False),
        "defaultValue": ("defaultValue", ""),
        "isId": ("isId", False),
        "isExternalId": ("isExternalId", False),
        # No stored bound is the absent value: a request is "the same" only when it sets what is there.
        "minValue": ("minValue", None),
        "maxValue": ("maxValue", None),
        # 0 removes the length, so it is what an attribute without one already has.
        "maxLength": ("maxLength", 0),
        "precision": ("precision", 0),
        "scale": ("scale", 0),
    }

    def _unchanged_attribute_note(self, mod: Dict[str, Any], elements: Dict[str, Any]) -> Optional[str]:
        """A note when *mod* is a ``modify_attribute`` that sets nothing, or only
        values the attribute already has, else ``None``. An attribute that is
        not found by class and name, or (for a change) stores no type, is not
        judged."""
        target, changes = mod.get("target"), mod.get("changes")
        if mod.get("action") != "modify_attribute" or not isinstance(target, dict) or not isinstance(changes, dict):
            return None
        requested = {k: v for k, v in changes.items() if v is not None}
        if set(requested) - {"name", "type", *self._ATTRIBUTE_CHANGE_FIELDS}:
            return None

        class_name = (target.get("className") or "").strip().lower()
        attr_name = self._clean_member_name(target.get("attributeName")).lower()
        owners = {
            eid for eid, el in elements.items()
            if isinstance(el, dict) and el.get("type") in self._CLASS_LIKE_TYPES
            and str(el.get("name") or "").strip().lower() == class_name
        }
        found = [
            el for el in elements.values()
            if isinstance(el, dict) and el.get("type") == "ClassAttribute" and el.get("owner") in owners
            and self._clean_member_name(el.get("name")).lower() == attr_name
        ]
        if not class_name or not attr_name or len(found) != 1:
            return None
        attribute = found[0]
        if not requested:
            # A flag the schema does not know is dropped on parsing (#121).
            name = self._clean_member_name(attribute.get("name"))
            owner = str(elements[attribute["owner"]].get("name") or "").strip()
            return (f"I couldn't tell what to change about **{name}** in **{owner}**, "
                    "so nothing changed.")
        stored_type = attribute.get("attributeType")
        if not isinstance(stored_type, str) or not stored_type:
            return None

        for field, value in requested.items():
            if field == "name":
                same = value.strip() == self._clean_member_name(attribute.get("name"))
            elif field == "type":
                same = self._EDITOR_TYPE_ALIASES.get(value.strip(), value.strip()) == stored_type
            else:
                key, absent = self._ATTRIBUTE_CHANGE_FIELDS[field]
                stored = (self._stored_value_range(attribute, stored_type).get(key)
                          if key in ("minValue", "maxValue") else attribute.get(key))
                same = value == (absent if stored is None else stored)
            if not same:
                return None

        name = self._clean_member_name(attribute.get("name"))
        owner = str(elements[attribute["owner"]].get("name") or "").strip()
        if set(requested) != {"type"}:
            return f"**{name}** in **{owner}** already has those values, so nothing changed."
        note = f"**{name}** in **{owner}** is already `{stored_type}`, so nothing changed."
        asked = requested["type"].strip()
        if asked != stored_type:
            note += f" `{asked}` is stored as `{stored_type}`."
            if stored_type == "float":
                note += " For whole numbers, ask for `int`."
        return note

    def _drop_unchanged_attribute_ops(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Drop the ``modify_attribute`` ops of *spec* that change nothing and
        return one note per dropped op. Mutates *spec* in place."""
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict) or spec.get("action") != Action.MODIFY_MODEL:
            return []
        mods = spec.get("modifications")
        if not isinstance(mods, list):
            mods = [spec["modification"]] if isinstance(spec.get("modification"), dict) else []
        kept: List[Any] = []
        notes: List[str] = []
        for mod in mods:
            note = self._unchanged_attribute_note(mod, elements) if isinstance(mod, dict) else None
            if note is None:
                kept.append(mod)
            else:
                notes.append(note)
        if not notes:
            return []
        logger.info(f"[ClassDiagram] Dropped {len(notes)} attribute edit(s) that change nothing")
        spec.pop("modification", None)
        spec.pop("modifications", None)
        if len(kept) == 1:
            spec["modification"] = kept[0]
        elif kept:
            spec["modifications"] = kept
        return notes

    # ------------------------------------------------------------------
    # Inherited attributes: a change for one class must not reach its siblings
    # ------------------------------------------------------------------

    @staticmethod
    def _names_class(text: str, name: str) -> bool:
        """Whether *text* names the class *name* (a plural is the same class)."""
        return bool(re.search(rf"\b{re.escape(name)}(?:e?s)?\b", text or "", re.IGNORECASE))

    def _guard_inherited_attribute_ops(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]], request_text: str,
    ) -> List[str]:
        """Keep a removal, rename or retype of an attribute that a class only
        inherits from reaching the parent's other subclasses.

        "Patients no longer have a phone" arrives as ``remove_element`` of
        ``Person.phone`` (or of ``Patient.phone``, which the class only
        inherits); applied as is, Doctor and Staff lose it too. When the
        attribute's owner is an abstract class and the named subclasses are
        among its direct children, the attribute moves down: it leaves the
        parent and is added to the children that keep it. A rename or retype,
        a concrete parent, a deeper chain or an identifier cannot be moved
        without changing something nobody named, so the op is dropped and the
        reply asks, naming the classes that share the attribute.

        An op on the parent when the request names no subclass, or names the
        parent, is the user's own and stays. Mutates *spec*, returns the notes.
        """
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        relationships = current_model.get("relationships") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict) or not isinstance(relationships, dict) \
                or spec.get("action") != Action.MODIFY_MODEL:
            return []
        mods = spec.get("modifications")
        if not isinstance(mods, list):
            mods = [spec["modification"]] if isinstance(spec.get("modification"), dict) else []
        if not mods:
            return []

        parents: Dict[str, List[str]] = {}
        children: Dict[str, List[str]] = {}
        for rel in relationships.values():
            if isinstance(rel, dict) and rel.get("type") in _INHERITANCE_REL_TYPES:
                child, parent = (rel.get("source") or {}).get("element"), (rel.get("target") or {}).get("element")
                if child in elements and parent in elements and child != parent:
                    parents.setdefault(child, []).append(parent)
                    children.setdefault(parent, []).append(child)

        def _reach(start: str, links: Dict[str, List[str]]) -> List[str]:
            seen: List[str] = []
            frontier = [start]
            while frontier:
                frontier = [n for f in frontier for n in links.get(f, []) if n not in seen and n != start]
                seen += [n for n in frontier if n not in seen]
            return seen

        def _class_id(name: Any) -> Optional[str]:
            ids = [eid for eid, el in elements.items()
                   if isinstance(el, dict) and el.get("type") in _CLASS_ELEMENT_TYPES
                   and str(el.get("name") or "").strip().lower() == str(name or "").strip().lower()]
            return ids[0] if len(ids) == 1 else None

        def _own_attribute(cid: str, attr: str) -> Optional[Dict[str, Any]]:
            return next((el for el in elements.values()
                         if isinstance(el, dict) and el.get("type") == "ClassAttribute" and el.get("owner") == cid
                         and self._clean_member_name(el.get("name")).lower() == attr), None)

        def _name(cid: str) -> str:
            return str(elements[cid].get("name") or "").strip()

        # (owner id, attribute) -> the subclasses the user means, the ops it came from.
        groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for mod in mods:
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            action = mod.get("action")
            if action == "remove_element":
                if not target.get("attributeName") or target.get("methodName") or target.get("constraintName"):
                    continue
            elif action != "modify_attribute":
                continue
            attr = self._clean_member_name(target.get("attributeName")).lower()
            cid = _class_id(target.get("className"))
            if not attr or cid is None:
                continue
            if _own_attribute(cid, attr) is not None:
                owner = cid
                below = _reach(owner, children)
                named = {d for d in below if self._names_class(request_text, _name(d))}
                if not named or self._names_class(request_text, _name(owner)):
                    continue
            else:
                owner = next((a for a in _reach(cid, parents) if _own_attribute(a, attr) is not None), None)
                if owner is None:
                    continue
                if self._names_class(request_text, _name(owner)):
                    continue
                named = {cid} | {d for d in _reach(owner, children) if self._names_class(request_text, _name(d))}
            group = groups.setdefault((owner, attr, action), {"named": set(), "ops": []})
            group["named"] |= named
            group["ops"].append(mod)
        if not groups:
            return []

        replacements: Dict[int, List[Dict[str, Any]]] = {}
        notes: List[str] = []
        for (owner, attr, action), group in groups.items():
            named: set = group["named"]
            attribute = _own_attribute(owner, attr)
            member = self._clean_member_name(attribute.get("name"))
            direct = children.get(owner, [])
            named_tree = set(named).union(*(_reach(n, children) for n in named))
            sharers = ([owner] if elements[owner].get("type") != "AbstractClass" else []) + [
                d for d in _reach(owner, children) if d not in named_tree]
            if not sharers:
                # Every class the attribute reaches was named: the parent is the one place to change.
                for op in group["ops"]:
                    op["target"]["className"] = _name(owner)
                continue
            for op in group["ops"]:
                replacements[id(op)] = []
            keep = [c for c in direct if c not in named]
            movable = (
                action == "remove_element" and elements[owner].get("type") == "AbstractClass"
                and named <= set(direct) and not attribute.get("isId") and not attribute.get("isExternalId")
                and all(len(parents.get(c, [])) == 1 for c in named | set(keep))
            )
            labels = lambda ids: ", ".join(f"**{_name(i)}**" for i in sorted(ids, key=_name))  # noqa: E731
            if movable:
                fields = {"type": attribute.get("attributeType"), "visibility": attribute.get("visibility"),
                          "isOptional": attribute.get("isOptional"), "isDerived": attribute.get("isDerived"),
                          "defaultValue": attribute.get("defaultValue")}
                kept = {k: v for k, v in fields.items() if v not in (None, "", False)}
                kept.update(self._stored_value_range(attribute, attribute.get("attributeType")))
                kept.update(self._stored_max_length(attribute, attribute.get("attributeType")))
                kept.update(self._stored_digits(attribute, attribute.get("attributeType")))
                ops = [{"action": "remove_element", "target": {"className": _name(owner), "attributeName": member}}]
                ops += [{"action": "add_attribute", "target": {"className": _name(c)},
                         "changes": {"name": member, **kept}}
                        for c in keep if _own_attribute(c, attr) is None]
                replacements[id(group["ops"][0])] = ops
                notes.append(
                    f"**{member}** was declared once, on **{_name(owner)}**, which {labels(keep)} also "
                    f"inherit from, so I moved it down to {labels(keep)} and removed it from "
                    f"**{_name(owner)}**. Only {labels(named)} lose{'s' if len(named) == 1 else ''} it."
                )
                logger.info("[ClassDiagram] Pushed attribute '%s' of '%s' down to %d sibling(s)",
                            member, _name(owner), len(keep))
            else:
                verb = "remove" if action == "remove_element" else "change"
                notes.append(
                    f"**{member}** is declared once, on **{_name(owner)}**, and {labels(sharers)} share it, so "
                    f"changing it for {labels(named)} alone would {verb} it for them too. I did not change it. "
                    f"Do you want to {verb} it on **{_name(owner)}** for all of them, or only for {labels(named)}?"
                )
                logger.info("[ClassDiagram] Asked before changing inherited attribute '%s' of '%s'",
                            member, _name(owner))
        if not replacements:
            return notes
        out: List[Dict[str, Any]] = []
        for mod in mods:
            out.extend(replacements.get(id(mod), [mod]))
        spec.pop("modification", None)
        spec.pop("modifications", None)
        if len(out) == 1:
            spec["modification"] = out[0]
        elif out:
            spec["modifications"] = out
        return notes

    # ------------------------------------------------------------------
    # Modification Support (Existing - Updated for new architecture)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Duplicate association-end repair (deterministic — no LLM round-trip)
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_duplicate_end_errors(user_request: str) -> tuple:
        """Parse duplicate-association-end validation errors out of a request.

        Returns ``(dup_errors, pure)`` where ``dup_errors`` is a list of
        ``(class_name, end_name)`` tuples and ``pure`` is True when the
        request contains no OTHER bulleted validation errors (i.e. the
        whole repair can be handled deterministically without an LLM call).
        """
        text = user_request or ""
        dup_errors = [
            (m.group("cls"), m.group("end"))
            for m in _DUP_END_ERROR_RE.finditer(text)
        ]
        if not dup_errors:
            return [], False
        bullet_lines = [
            line.strip() for line in text.splitlines()
            if line.strip().startswith("- ")
        ]
        other_bullets = [
            line for line in bullet_lines if not _DUP_END_ERROR_RE.search(line)
        ]
        return dup_errors, not other_bullets

    @staticmethod
    def _effective_end_name(endpoint: Dict[str, Any], name_by_id: Dict[str, str]) -> str:
        """The association-end name the validator sees for one JSON endpoint:
        the explicit role, else the endpoint class's lowercased name (the
        backend converter's fallback)."""
        role = endpoint.get("role") if isinstance(endpoint, dict) else None
        if isinstance(role, str) and role.strip():
            return role.strip()
        cls_name = name_by_id.get(endpoint.get("element")) if isinstance(endpoint, dict) else None
        return cls_name.lower() if isinstance(cls_name, str) else ""

    @classmethod
    def _class_ids_by_name(cls, model: Dict[str, Any]) -> Dict[str, set]:
        """Map class name → set of element ids (class-like elements only)."""
        ids: Dict[str, set] = {}
        elements = model.get("elements")
        if not isinstance(elements, dict):
            return ids
        for eid, el in elements.items():
            if not isinstance(el, dict):
                continue
            el_type = el.get("type")
            name = el.get("name")
            if isinstance(name, str) and name and el_type in _CLASS_ELEMENT_TYPES:
                ids.setdefault(name, set()).add(eid)
        return ids

    @classmethod
    def _inheritance_closure(cls, model: Dict[str, Any], seed_ids: set) -> set:
        """Seed ids plus every ancestor/descendant reachable over inheritance
        links (both directions — inherited ends collide across the chain).
        Siblings are excluded: chains are followed one direction at a time."""
        relationships = model.get("relationships")
        if not isinstance(relationships, dict):
            return set(seed_ids)
        edges = []
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") not in _INHERITANCE_REL_TYPES:
                continue
            src = (rel.get("source") or {}).get("element")
            tgt = (rel.get("target") or {}).get("element")
            if src and tgt:
                edges.append((src, tgt))
        return cls._reach_over_edges(edges, set(seed_ids))

    def _collect_owned_ends(
        self, model: Dict[str, Any], owner_ids: set, name_by_id: Dict[str, str],
    ) -> List[Dict[str, Any]]:
        """Association ends OWNED by the given class ids, in document order.

        A class navigates via the end on the OPPOSITE side of each
        association it participates in, so when the class is the JSON
        ``source`` its end is the ``target`` endpoint and vice versa
        (a self-association contributes both)."""
        ends: List[Dict[str, Any]] = []
        relationships = model.get("relationships")
        if not isinstance(relationships, dict):
            return ends
        for rel_id, rel in relationships.items():
            if not isinstance(rel, dict) or rel.get("type") not in _ASSOCIATION_END_REL_TYPES:
                continue
            source = rel.get("source") if isinstance(rel.get("source"), dict) else {}
            target = rel.get("target") if isinstance(rel.get("target"), dict) else {}
            src_el, tgt_el = source.get("element"), target.get("element")
            src_name = name_by_id.get(src_el, "")
            tgt_name = name_by_id.get(tgt_el, "")
            if src_el in owner_ids:
                ends.append({
                    "rel_id": rel_id, "side": "target",
                    "name": self._effective_end_name(target, name_by_id),
                    "source_class": src_name, "target_class": tgt_name,
                    "rel_name": rel.get("name") or "",
                })
            if tgt_el in owner_ids:
                ends.append({
                    "rel_id": rel_id, "side": "source",
                    "name": self._effective_end_name(source, name_by_id),
                    "source_class": src_name, "target_class": tgt_name,
                    "rel_name": rel.get("name") or "",
                })
        return ends

    def _build_duplicate_end_fixes(
        self,
        current_model: Optional[Dict[str, Any]],
        dup_errors: List[tuple],
    ) -> tuple:
        """Build deterministic role-rename modifications for duplicate ends.

        Returns ``(mods, rename_notes, unfixable_notes, dup_pairs)``:

        * ``mods`` — ``modify_relationship`` dicts (addressed by
          ``relationshipId``) whose ``changes.roleName`` gives the duplicate
          end a unique name, in the shape the frontend modifier applies.
        * ``rename_notes`` / ``unfixable_notes`` — user-facing sentences.
        * ``dup_pairs`` — ``frozenset({sourceClass, targetClass})`` keys of
          the duplicated relationships (lowercased), so callers can strip
          conflicting LLM-authored edits of the same relationships.

        Uniqueness is guaranteed by construction: new names are chosen
        against every end name the affected class (and its inheritance
        chain) already navigates, plus names assigned earlier in the batch —
        the same ``name_1`` / ``name_2`` convention the backend converter
        uses. The frontend's ``changes.roleName`` only reaches the TARGET
        endpoint of a relationship, so a duplicate that lives on a JSON
        ``source`` endpoint is reported as unfixable instead of being
        "fixed" with a no-op.
        """
        mods: List[Dict[str, Any]] = []
        rename_notes: List[str] = []
        unfixable_notes: List[str] = []
        dup_pairs: set = set()

        if not isinstance(current_model, dict):
            for cls_name, end_name in dup_errors:
                unfixable_notes.append(
                    f"I couldn't locate the associations of '{cls_name}' to rename "
                    f"the duplicate '{end_name}' end automatically — please rename "
                    f"one of the role names on its associations in the editor "
                    f"(for example to '{end_name}_1')."
                )
            return mods, rename_notes, unfixable_notes, dup_pairs

        ids_by_name = self._class_ids_by_name(current_model)
        name_by_id: Dict[str, str] = {
            eid: name for name, eids in ids_by_name.items() for eid in eids
        }

        for cls_name, end_name in dup_errors:
            seed_ids = ids_by_name.get(cls_name, set())
            if not seed_ids:
                unfixable_notes.append(
                    f"I couldn't find the class '{cls_name}' in the diagram to "
                    f"repair its duplicate '{end_name}' association end."
                )
                continue
            owner_ids = self._inheritance_closure(current_model, seed_ids)
            ends = self._collect_owned_ends(current_model, owner_ids, name_by_id)
            dupes = [e for e in ends if e["name"] == end_name]
            if len(dupes) < 2:
                unfixable_notes.append(
                    f"I couldn't locate two '{end_name}' association ends on "
                    f"'{cls_name}' to repair — please check the role names on its "
                    f"associations in the editor."
                )
                continue

            # Names already in use by this class's ends, plus names assigned
            # earlier in this batch (never introduce a fresh collision).
            taken = {e["name"] for e in ends}
            taken.update(
                m["changes"]["roleName"] for m in mods
                if isinstance(m.get("changes"), dict) and m["changes"].get("roleName")
            )

            # Keep one duplicate as-is; prefer keeping an end the frontend
            # cannot rename (a JSON source endpoint) so every renameable
            # duplicate gets a unique name.
            source_side = [e for e in dupes if e["side"] == "source"]
            kept = source_side[0] if source_side else dupes[0]
            to_rename = [e for e in dupes if e is not kept and e["side"] == "target"]
            leftover = [e for e in dupes if e is not kept and e["side"] == "source"]

            for entry in to_rename:
                counter = 1
                while f"{end_name}_{counter}" in taken:
                    counter += 1
                new_name = f"{end_name}_{counter}"
                taken.add(new_name)
                mods.append({
                    "action": "modify_relationship",
                    "target": {
                        "relationshipId": entry["rel_id"],
                        "sourceClass": entry["source_class"],
                        "targetClass": entry["target_class"],
                    },
                    "changes": {"roleName": new_name},
                })
                dup_pairs.add(frozenset({
                    (entry["source_class"] or "").lower(),
                    (entry["target_class"] or "").lower(),
                }))
                pair_label = (
                    f"{entry['source_class']}–{entry['target_class']}"
                    if entry["source_class"] and entry["target_class"]
                    else cls_name
                )
                rename_notes.append(
                    f"Renamed the duplicate association end '{end_name}' on "
                    f"'{cls_name}' to '{new_name}' (on the {pair_label} "
                    f"association) so each end name is unique."
                )

            if leftover:
                # Deterministic honesty check: the duplicate set could not be
                # fully resolved, so the validation error will persist for the
                # remaining ends — say so instead of claiming success.
                unfixable_notes.append(
                    f"'{cls_name}' still has more than one association end named "
                    f"'{end_name}' that I couldn't rename automatically — please "
                    f"rename one of the role names on its associations in the "
                    f"editor (for example to '{end_name}_{len(mods) + 1}')."
                )

        return mods, rename_notes, unfixable_notes, dup_pairs

    def _repair_duplicate_ends(
        self,
        current_model: Optional[Dict[str, Any]],
        dup_errors: List[tuple],
    ) -> Dict[str, Any]:
        """Fully deterministic repair path for duplicate-end-only requests."""
        mods, rename_notes, unfixable_notes, _pairs = self._build_duplicate_end_fixes(
            current_model, dup_errors,
        )
        if not mods:
            return assistant_message(
                " ".join(
                        ["I couldn't apply this fix automatically."] + unfixable_notes
                    ).strip(),
            )
        spec: Dict[str, Any] = {
            "action": Action.MODIFY_MODEL,
            "diagramType": self.get_diagram_type(),
            "message": " ".join(rename_notes + unfixable_notes),
        }
        if len(mods) == 1:
            spec["modification"] = mods[0]
        else:
            spec["modifications"] = mods
        logger.info(
            "[ClassDiagram] Deterministic duplicate-end repair: %d rename(s), "
            "%d unfixable", len(mods), len(unfixable_notes),
        )
        return spec

    def _apply_duplicate_end_post_guard(
        self,
        spec: Dict[str, Any],
        dup_errors: List[tuple],
        current_model: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Guarantee end-name uniqueness on a mixed (LLM-handled) repair.

        Strips LLM-authored ``modify_relationship`` edits of the duplicated
        relationships (a label rename does not fix an end-name collision and
        would fight the deterministic rename) and appends the deterministic
        role renames, updating the user-facing message honestly.
        """
        if not isinstance(spec, dict) or spec.get("action") != Action.MODIFY_MODEL:
            return spec
        mods, rename_notes, unfixable_notes, dup_pairs = self._build_duplicate_end_fixes(
            current_model, dup_errors,
        )
        if not mods and not unfixable_notes:
            return spec

        existing = spec.get("modifications")
        if not isinstance(existing, list):
            single = spec.get("modification")
            existing = [single] if isinstance(single, dict) else []
            spec.pop("modification", None)

        def _touches_dup_pair(mod: Dict[str, Any]) -> bool:
            # Any LLM-authored modify_relationship on a duplicated pair is
            # superseded by the deterministic renames below (label renames are
            # validation no-ops; a second roleName writer would conflict).
            if mod.get("action") != "modify_relationship":
                return False
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            pair = frozenset({
                (target.get("sourceClass") or "").lower(),
                (target.get("targetClass") or "").lower(),
            })
            return pair in dup_pairs

        kept_mods = [
            m for m in existing
            if isinstance(m, dict) and not _touches_dup_pair(m)
        ]
        spec["modifications"] = kept_mods + mods
        if len(spec["modifications"]) == 1:
            spec["modification"] = spec.pop("modifications")[0]

        notes = " ".join(rename_notes + unfixable_notes)
        if notes:
            existing_msg = spec.get("message") or ""
            spec["message"] = f"{existing_msg}\n\n{notes}".strip() if existing_msg else notes
        return spec

    def _ensure_unique_ends_for_added_relationships(
        self,
        spec: Dict[str, Any],
        current_model: Optional[Dict[str, Any]],
    ) -> None:
        """Prevent NEW duplicate association ends from ``add_relationship`` mods.

        The frontend's ``addRelationship`` builds the new relationship with
        ``target.role = changes.name || …`` and ``source.role = ''`` — the
        same shape as complete-system injection — so adding a second link
        between an already-connected pair reproduces the duplicate-end
        validation error. For each add (in batch order, against the current
        model's ends plus earlier adds in the batch):

        * a plain Association whose fixed (source-derived) end would collide
          is FLIPPED to the opposite orientation (endpoints + multiplicities
          swapped);
        * if the flipped source-derived end still collides with an existing
          end that sits on a renameable (target) endpoint, a companion
          ``modify_relationship`` + ``roleName`` mod renames the existing end
          (reusing the repair-flow mechanism);
        * the nameable side then gets a unique ``changes.name`` when needed
          (same ``_1``/``_2`` convention as everywhere else).

        Mutates *spec* in place and appends a note per renamed end to its
        message; no-op when nothing would collide.
        """
        if not isinstance(spec, dict) or spec.get("action") != Action.MODIFY_MODEL:
            return
        mods = spec.get("modifications")
        single = None
        if not isinstance(mods, list):
            single = spec.get("modification")
            mods = [single] if isinstance(single, dict) else []
        adds = [
            m for m in mods
            if isinstance(m, dict) and m.get("action") == "add_relationship"
        ]
        if not adds or not isinstance(current_model, dict):
            return

        # The ends of a relationship that this batch removes are free again.
        removed = {
            (m.get("target") or {}).get("relationshipId") for m in mods
            if isinstance(m, dict) and m.get("action") == "remove_element"
        }
        relationships = current_model.get("relationships")
        if isinstance(relationships, dict):
            current_model = {
                **current_model,
                "relationships": {rid: rel for rid, rel in relationships.items() if rid not in removed},
            }

        ids_by_name = self._class_ids_by_name(current_model)
        name_by_id = {
            eid: name for name, eids in ids_by_name.items() for eid in eids
        }

        def _model_ends(cls_name: str) -> List[Dict[str, Any]]:
            seeds = ids_by_name.get(cls_name, set())
            if not seeds:
                return []
            owners = self._inheritance_closure(current_model, seeds)
            return self._collect_owned_ends(current_model, owners, name_by_id)

        pending: Dict[str, set] = {}
        appended: List[Dict[str, Any]] = []
        notes: List[str] = []

        def _taken(cls_name: str) -> set:
            return (
                {e["name"] for e in _model_ends(cls_name)}
                | pending.get(cls_name, set())
            )

        for mod in adds:
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
            src = target.get("sourceClass")
            tgt = target.get("targetClass")
            if not (isinstance(src, str) and src and isinstance(tgt, str) and tgt):
                continue
            rel_type = str(changes.get("relationshipType") or "Association").strip().lower()
            if rel_type in ("inheritance", "generalization", "realization", "dependency"):
                continue

            label = ""
            for key_source, key in ((changes, "name"), (changes, "roleName"),
                                    (target, "relationshipName")):
                value = key_source.get(key)
                if isinstance(value, str) and value.strip():
                    label = value.strip()
                    break

            def _repairable(cls_name: str, end_name: str) -> bool:
                """True when every existing end of *cls_name* named *end_name*
                sits on a renameable (target) endpoint — i.e. a companion
                roleName mod can clear the collision."""
                if end_name in pending.get(cls_name, set()):
                    return False  # batch-added fixed ends have no rename lever
                colliding_ends = [
                    e for e in _model_ends(cls_name) if e["name"] == end_name
                ]
                return bool(colliding_ends) and all(
                    e["side"] == "target" for e in colliding_ends
                )

            # Fixed (source-derived) end placement: flip a plain Association
            # when the flipped orientation is clean — or when only the
            # flipped orientation's residual collision is repairable via a
            # companion roleName rename of the existing end.
            if src != tgt and rel_type == "association":
                orig_fixed_collides = src.lower() in _taken(tgt)
                flip_fixed_collides = tgt.lower() in _taken(src)
                should_flip = orig_fixed_collides and (
                    not flip_fixed_collides
                    or (
                        not _repairable(tgt, src.lower())
                        and _repairable(src, tgt.lower())
                    )
                )
                if should_flip:
                    target["sourceClass"], target["targetClass"] = tgt, src
                    # Materialize defaults before swapping so the rendered
                    # multiplicities keep their original meaning.
                    src_mult = changes.get("sourceMultiplicity") or "1"
                    tgt_mult = changes.get("targetMultiplicity") or "*"
                    if not isinstance(mod.get("changes"), dict):
                        mod["changes"] = changes
                    changes["sourceMultiplicity"], changes["targetMultiplicity"] = (
                        tgt_mult, src_mult,
                    )
                    src, tgt = tgt, src
                    if label:
                        # The editor writes the name to the target end, now the other class's.
                        changes["name"] = changes["roleName"] = None
                        target.pop("relationshipName", None)
                        notes.append(
                            f"Added the new {tgt}–{src} association from {src} to {tgt} "
                            f"so end names stay unique, which leaves {tgt}'s end toward "
                            f"{src} named '{src.lower()}' instead of '{label}'."
                        )
                        label = ""
                    logger.info(
                        "[ClassDiagram] Reoriented new %s–%s association to "
                        "avoid a duplicate association end", tgt, src,
                    )

            # Fixed end still colliding: rename the EXISTING colliding end
            # when it sits on a renameable (target) endpoint.
            fixed_end = src.lower()
            if src != tgt and fixed_end in _taken(tgt):
                colliding = [
                    e for e in _model_ends(tgt)
                    if e["name"] == fixed_end and e["side"] == "target"
                ]
                if colliding:
                    existing = colliding[0]
                    taken = _taken(tgt) | {fixed_end}
                    counter = 1
                    while f"{fixed_end}_{counter}" in taken:
                        counter += 1
                    new_role = f"{fixed_end}_{counter}"
                    appended.append({
                        "action": "modify_relationship",
                        "target": {
                            "relationshipId": existing["rel_id"],
                            "sourceClass": existing["source_class"],
                            "targetClass": existing["target_class"],
                        },
                        "changes": {"roleName": new_role},
                    })
                    pending.setdefault(tgt, set()).add(new_role)
                    notes.append(
                        f"Renamed the existing '{fixed_end}' end of "
                        f"{existing['source_class']}–{existing['target_class']} "
                        f"to '{new_role}' so end names stay unique."
                    )
                    logger.info(
                        "[ClassDiagram] Renamed existing '%s' end on '%s' to "
                        "'%s' to make room for the new association",
                        fixed_end, tgt, new_role,
                    )
                else:
                    logger.warning(
                        "[ClassDiagram] New %s–%s association leaves '%s' with "
                        "a duplicate '%s' end (not renameable) — left for "
                        "downstream repair", src, tgt, tgt, fixed_end,
                    )

            # Nameable side on the SOURCE class.
            nameable_end = label or tgt.lower()
            if nameable_end in _taken(src):
                base = label or tgt.lower()
                taken = _taken(src) | {nameable_end}
                counter = 1
                while f"{base}_{counter}" in taken:
                    counter += 1
                nameable_end = f"{base}_{counter}"
                if not isinstance(mod.get("changes"), dict):
                    mod["changes"] = changes
                changes["name"] = nameable_end
                notes.append(
                    f"Named the new {src}–{tgt} association '{nameable_end}' "
                    f"so end names stay unique."
                )
                logger.info(
                    "[ClassDiagram] Named the new %s–%s association '%s' to "
                    "keep '%s' end names unique", src, tgt, nameable_end, src,
                )
            pending.setdefault(src, set()).add(nameable_end)
            pending.setdefault(tgt, set()).add(fixed_end)

        if appended:
            all_mods = mods + appended
            spec.pop("modification", None)
            spec["modifications"] = all_mods
        if notes:
            existing_msg = spec.get("message") or ""
            joined = " ".join(notes)
            spec["message"] = f"{existing_msg}\n\n{joined}".strip() if existing_msg else joined

    def _prepare_modification(self, user_request: str, current_model: Dict[str, Any] = None, **kwargs) -> Any:
        """``(dup_errors, system_prompt, user_prompt)``, or the deterministic repair as ``ReplyNow``."""
        # Duplicate association-end repair: the metamodel's "two association
        # ends with the same name" error is repaired DETERMINISTICALLY — the
        # LLM historically renamed the relationship label (a validation no-op)
        # and claimed success. When the request carries only this error class,
        # skip the LLM entirely; when it is mixed with other errors, run the
        # normal path and enforce uniqueness in a post-guard below.
        # The user's own message: the enriched prompt adds history and '- ' workspace bullets.
        _dup_errors, _dup_pure = self._detect_duplicate_end_errors(kwargs.get("raw_request") or user_request)
        if _dup_errors and _dup_pure:
            return ReplyNow(self._repair_duplicate_ends(current_model, _dup_errors))

        system_prompt = (
            class_prompts.MODIFY_SYSTEM_PROMPT_CLASS_COMPACT if self._answers_compact()
            else class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
        )

        # The workspace block leaves out the diagram being edited, so this is
        # normally its only summary; it lists every class and member.
        # The model comes first: it is the long part and the same bytes from one
        # message to the next up to the class that was edited, so a provider's
        # prompt cache serves it; history and request change with every message.
        context_block = ''
        if current_model and isinstance(current_model, dict):
            summary = detailed_model_summary(current_model, 'ClassDiagram', every_class=True)
            if summary and summary not in user_request:
                context_block = f"{summary}\n\n"

        user_prompt = f"{context_block}Modify the class diagram: {user_request}"

        logger.debug(f"[ClassDiagram] Modification context block length: {len(context_block)} chars")
        return _dup_errors, system_prompt, user_prompt

    def _build_modification(
        self, user_request: str, current_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        """Generate modifications for existing class diagram elements."""
        _dup_errors, system_prompt, user_prompt = prepared
        form = _EditForm(self._answers_compact())
        # The edits of the first answer that are kept, while a second one is read, and the names that changed.
        kept_edits: List[Dict[str, Any]] = []
        respelled: Dict[str, Dict[str, str]] = {"classes": {}, "members": {}}

        def _normalize_class_mods(mod_list):
            # A second answer may say the name a class had before a kept edit changed it.
            self._rewrite_renamed_class_refs(copy.deepcopy(kept_edits) + mod_list)
            self._find_plain_spellings(mod_list, current_model)

            # Normalize remove_element targets — some LLMs misplace the class
            # name into other fields or leave className null. Promote any
            # non-null string in target/changes to className when we're
            # clearly removing a class (no relationship/attribute/method hint).
            for mod in mod_list:
                if mod.get("action") != "remove_element":
                    continue
                target = mod.get("target") or {}
                if not isinstance(target, dict):
                    continue
                # Skip if already has a specific identifier. sourceClass/
                # targetClass identify a relationship by its endpoints — WITHOUT
                # them here, "remove the relationship between Order and Customer"
                # fell through and promoted "Order" to className, deleting the
                # whole Order class.
                if any(target.get(k) for k in ("className", "classId",
                                                "relationshipId", "relationshipName",
                                                "sourceClass", "targetClass",
                                                "attributeId", "attributeName",
                                                "methodId", "methodName",
                                                "constraintName")):
                    continue
                # Try to find a class name in any target or changes string field
                changes = mod.get("changes") or {}
                for source in (target, changes if isinstance(changes, dict) else {}):
                    for value in source.values():
                        if isinstance(value, str) and value.strip():
                            target["className"] = value.strip()
                            logger.info(
                                f"[ClassDiagram] Normalized remove_element target: "
                                f"promoted '{value}' to className"
                            )
                            break
                    if target.get("className"):
                        break
                mod["target"] = target

            # Deduplicate remove_element entries that target the same class.
            # Some LLMs emit multiple removals for the same class name (once
            # for the class itself, once for each relationship it participates
            # in, all with className only). The frontend applies them in
            # sequence — the second one can't find the already-removed class
            # and used to throw. Keep only the first occurrence.
            seen_class_removes: set[str] = set()
            deduped: list = []
            for mod in mod_list:
                if mod.get("action") == "remove_element":
                    target = mod.get("target") or {}
                    cn = (target.get("className") or "").strip().lower()
                    # Only dedupe class-level removals (no attribute/method/relationship)
                    is_class_only = (
                        cn
                        and not target.get("attributeName") and not target.get("attributeId")
                        and not target.get("methodName") and not target.get("methodId")
                        and not target.get("relationshipName") and not target.get("relationshipId")
                        and not target.get("constraintName")
                    )
                    if is_class_only:
                        if cn in seen_class_removes:
                            logger.info(
                                f"[ClassDiagram] Dropped duplicate remove_element for class '{cn}'"
                            )
                            continue
                        seen_class_removes.add(cn)
                deduped.append(mod)
            return self._orient_relationship_edits(deduped, current_model, orientation_notes, not_sent)

        # Whether the refactoring expansion wrote the reply itself.
        refactor_reply = [False]
        # What turning an edit to the direction its link is stored in could not carry over,
        # and the edits of which nothing was left to send.
        orientation_notes: List[str] = []
        not_sent: List[Dict[str, Any]] = []
        # The sentence of each primitive a refactoring was expanded into.
        refactor_lines: List[Tuple[Dict[str, Any], str]] = []
        # What the deterministic guards below changed, for the reply.
        guard_notes: List[str] = []
        # The notes that say the diagram already has what an edit asks for.
        already: set = set()
        request_text = kwargs.get("raw_request") or user_request

        def _ops(spec):
            mods = spec.get("modifications")
            if not isinstance(mods, list):
                mods = [spec.get("modification")]
            return [m for m in mods if isinstance(m, dict)]

        def _references(spec):
            # an OCL rule added in the same request may read the id
            return " ".join(str((m.get("changes") or {}).get("constraint") or "") for m in _ops(spec))

        def _nothing_sent(notes):
            reply = assistant_message(" ".join(notes))
            if notes and already.issuperset(notes):
                reply[NOTHING_TO_DO] = True
            return reply

        def _expand_refactoring(handler, spec):
            handler._name_classes_given_by_id(spec, current_model)
            guard_notes[:] = handler._add_members_to_existing_classes(
                spec, current_model, request_text, _references(spec), already)
            if not _ops(spec):
                return _nothing_sent(guard_notes)
            spec = handler._prepare_modification_spec(spec, current_model, refactor_lines)
            refactor_reply[0] = "message" in spec
            guard_notes.extend(handler._keep_identifiers_required(spec, current_model))
            guard_notes.extend(handler._keep_value_ranges_valid(spec, current_model))
            guard_notes.extend(handler._keep_max_lengths_valid(spec, current_model))
            guard_notes.extend(handler._keep_digits_valid(spec, current_model))
            if guard_notes and not _ops(spec):
                return assistant_message(" ".join(guard_notes))
            # A new class gets no surrogate id, as in a generated diagram.
            handler._strip_surrogate_ids(
                [m.get("changes") for m in _ops(spec) if m.get("action") == "add_class"],
                request_text, _references(spec),
            )
            return spec

        # One answer. A second call is made only for the parts of it that cannot
        # be applied and that the model may know better; it gets the first
        # prompt plus those parts, so both calls share their beginning.
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        links = kwargs.get("links")

        def _attempt(prompt: str, refused: Optional[Sequence[Dict[str, Any]]] = None):
            """``(spec, notes, parts to ask again about, edits of the answer)`` for one answer.

            With *refused* it is the second answer: the editor applies *kept_edits* before the new
            ones, and the *refused* edits of the first answer that nothing replaces are tried
            again after them (a class one of them needs may be there now). A note is
            ``(reason, edit)``; the edit is None for a part that could not be read."""
            unread: List[str] = []
            del not_sent[:]
            spec = self._execute_modification(
                prompt, system_prompt, ClassModificationResponse,
                post_processor=_normalize_class_mods,
                spec_processor=_expand_refactoring,
                elements=elements,
                links=links,
                predict=lambda: self._predict_edits(prompt, system_prompt, unread, form),
            )
            if spec.get("action") != Action.MODIFY_MODEL:
                return spec, [], [], list(not_sent)  # element-not-found short-circuit etc.
            answered = _ops(spec)
            if kept_edits or refused:
                answered = self._take_better_defaults(refused or (), answered)
                new = [m for m in answered if not any(self._repeats(m, k) for k in kept_edits)]
                stand_ins = self._stand_ins(refused or (), answered + not_sent)
                again = [m for m, by in zip(refused or (), stand_ins) if by != "same part"]
                # What the new edits put on or link to a class that is tried again comes after it.
                added = {n for m in again if m.get("action") == "add_class" for n in self._classes_of(m)} - set(
                    self._edit_state(current_model)["classes"])
                later = [m for m in new if self._classes_of(m) & added]
                spec.pop("modification", None)
                spec["modifications"] = kept_edits + [m for m in new if m not in later] + again + later
            # Deterministic missing-target validation: drop any removal/
            # edit op whose named target doesn't exist in the model, and
            # tell the user what couldn't be found.
            before = _ops(spec)
            notes = self._drop_phantom_target_ops(spec, current_model)
            after = _ops(spec)
            dropped = list(zip(notes, (m for m in before if not any(m is k for k in after))))
            ask = [(problem, None) for problem in unread]
            # A missing name the user wrote is the user's reference: asking the model again cannot find it,
            # unless it is a form of a name the diagram has.
            ask += [(note, m) for note, m in dropped
                    if not self._named_in(m, request_text) or self._is_form_of_existing(m, current_model)]
            wrong = self._check_edits(spec, current_model, respelled, last=refused is not None)
            already.update(w.reason for w in wrong if w.there)
            ask += [(w.reason, w.op) for w in wrong if w.ask]
            return spec, dropped + [(w.reason, w.op) for w in wrong], ask, answered + not_sent

        def _unread_note(parts: int) -> List[str]:
            if not parts:
                return []
            return ["I could not read one part of the change, so I left it out." if parts == 1
                    else f"I could not read {parts} parts of the change, so I left them out."]

        modification_spec, found, ask, _ = _attempt(user_prompt)
        not_found_notes = [reason for reason, _ in found]
        unread_parts = sum(1 for _, op in ask if op is None)
        if ask and modification_spec.get("action") == Action.MODIFY_MODEL:
            logger.info("[ClassDiagram] Asking again for %d part(s) that cannot be applied", len(ask))
            first = (modification_spec, guard_notes[:], list(links.notes) if links else [])
            kept_edits.extend(_ops(modification_spec))
            correction = class_prompts.correction_request(
                [self._edit_line(m) for m in kept_edits], [reason for reason, _ in ask])
            asked = [(reason, op) for reason, op in ask if op is not None]
            told = [reason for reason, op in found if not any(op is m for _, m in asked)]
            retried = [copy.deepcopy(op) for _, op in asked]
            answered: List[Dict[str, Any]] = []
            second: List[Tuple[str, Dict[str, Any]]] = []
            second_ask: list = []
            try:
                modification_spec, second, second_ask, answered = _attempt(user_prompt + correction, retried)
            except LLMPredictionError as exc:
                logger.warning("[ClassDiagram] The correction call failed (%s); keeping the first answer", exc)
                modification_spec = None
            stand_ins = self._stand_ins(retried, answered)
            if modification_spec is None or modification_spec.get("action") != Action.MODIFY_MODEL:
                modification_spec, guard_notes[:], link_notes = first
                # No better answer: an edit that was asked about goes without its wrong default.
                wrong: List[WrongEdit] = []
                if retried:
                    self._replace_ops(modification_spec, kept_edits + retried)
                    self._drop_phantom_target_ops(modification_spec, current_model)
                    wrong = self._check_edits(modification_spec, current_model, respelled, last=True)
                sent = _ops(modification_spec)
                not_found_notes = told[:]
                for (reason, _), op, by in zip(asked, retried, stand_ins):
                    done = any(op is m for m in sent)  # what is said of an edit that is sent: a part left out
                    if done or by is None:
                        not_found_notes += [w.reason for w in wrong if w.op is op] or ([] if done else [reason])
                unread_parts = 0 if answered else unread_parts
                if links:
                    links.notes[:] = link_notes
            else:
                guard_notes[:0] = [n for n in first[1] if n not in guard_notes]
                if links:
                    links.notes[:0] = [n for n in first[2] if n not in links.notes]
                # What the user was told stays told. A part that was refused again keeps its sentence,
                # unless the second answer has another edit for it or it asks for what is there by now.
                left = []
                for (reason, _), op, by in zip(asked, retried, stand_ins):
                    again = [r for r, m in second if m is op]
                    to_ask = any(m is op for _, m in second_ask)
                    in_part = any(op is m for m in _ops(modification_spec))  # it is sent without its default
                    left += [r for r in again if in_part or r != reason and to_ask or r == reason and by is None]
                new_notes = [r for r, m in second if not any(m is op for op in retried)]
                not_found_notes = told + left + [n for n in new_notes if n not in told and n not in left]
                new = [m for m in _ops(modification_spec) if not any(m is k for k in kept_edits)]
                unread_parts = max(0 if new else unread_parts, sum(1 for _, op in second_ask if op is None))
        not_found_notes = not_found_notes + _unread_note(unread_parts)

        # An edit to the values an attribute already has is reported, not applied
        # (after the loop: it is no reason to sample again).
        if not refactor_reply[0]:
            unchanged = self._drop_unchanged_attribute_ops(modification_spec, current_model)
            already.update(unchanged)
            not_found_notes = not_found_notes + unchanged
        not_found_notes = not_found_notes + self._guard_inherited_attribute_ops(
            modification_spec, current_model, request_text)

        # If every op was a phantom-target removal/edit, nothing remains to
        # apply — surface the not-found note(s) as a plain message rather
        # than shipping an empty modification.
        if not_found_notes and not (
            modification_spec.get("modification")
            or modification_spec.get("modifications")
        ):
            # With what the guards said about edits that were then taken out.
            carried = guard_notes if modification_spec.get("action") == Action.MODIFY_MODEL else []
            return _nothing_sent(carried + list(dict.fromkeys(orientation_notes)) + not_found_notes)
        # Mixed repair request (duplicate-end error alongside other
        # validation errors): the LLM handled the rest — enforce end-name
        # uniqueness deterministically on top of its output.
        sends_edits = modification_spec.get("action") == Action.MODIFY_MODEL
        if sends_edits:
            modification_spec.pop("message", None)
        if _dup_errors:
            modification_spec = self._apply_duplicate_end_post_guard(
                modification_spec, _dup_errors, current_model,
            )

        # Prevention: a NEW add_relationship must not introduce a
        # duplicate association end (same derivation as the creation
        # guard; reuses the repair helpers for the current model's ends).
        self._ensure_unique_ends_for_added_relationships(
            modification_spec, current_model,
        )
        end_notes = modification_spec.pop("message", None) if sends_edits else None

        # The reply is written last, from the edits that are sent: a guard
        # above may have dropped, renamed or turned round what the model wrote.
        if sends_edits and modification_spec.get("action") == Action.MODIFY_MODEL:
            lines: List[str] = []
            sent = _ops(modification_spec)
            shown = self._with_new_enumerations(elements, sent)
            for mod in sent:
                line = self._refactoring_line(mod, refactor_lines, sent) or self._with_removed_links(
                    self._describe_mod(mod, elements=shown), mod, current_model)
                if line not in lines:
                    lines.append(line)
            modification_spec["message"] = (
                lines[0] if len(lines) == 1 else f"Applied {len(lines)} changes:\n" + "\n".join(f"- {p}" for p in lines)
            )
            self._write_modification_message(modification_spec, shown)
            unlinked = self._unlinked_note(_ops(modification_spec), current_model)
            if unlinked:
                not_found_notes = not_found_notes + [unlinked]
        else:
            guard_notes.clear()  # an assistant message already carries them
        notes = " ".join(
            guard_notes + list(dict.fromkeys(orientation_notes)) + not_found_notes + ([end_notes] if end_notes else []))
        if notes:
            existing = modification_spec.get("message") or ""
            modification_spec["message"] = f"{existing}\n\n{notes}".strip() if existing else notes

        logger.info(
            f"[ClassDiagram] Modification spec: "
            f"batch={'modifications' in modification_spec}, "
            f"keys={list(modification_spec.keys())}"
        )

        return modification_spec
    
    def _answers_compact(self) -> bool:
        """Whether an edit is asked for in the compact form: where the provider
        enforces the schema, since there every key of the long form is written,
        set or not. A model that only gets the schema as text (JSON mode)
        leaves the unset keys out by itself and keeps the long form."""
        return COMPACT_SPEC_ENABLED and self.llm_provider.supports_structured_outputs()

    def _predict_edits(
        self, user_prompt: str, system_prompt: str, unread: List[str], form: _EditForm,
    ) -> ClassModificationResponse:
        """The model's edits in the canonical form. With the compact schema the
        answer lists only the fields it sets and is expanded here; an edit
        without a canonical form is left out and reported in *unread*. When
        nothing of a compact answer can be read, the same request is made once
        in the long form, which *form* keeps from then on: a request takes at
        most three calls (compact, long, correction)."""
        if form.compact:
            expanded, problems = None, []
            try:
                parsed = self.predict_structured(
                    user_prompt, CompactClassModificationResponse, system_prompt=system_prompt,
                    model=MODEL_GENERATION_SMALL, max_retries=0)
                if isinstance(parsed, ClassModificationResponse):
                    return parsed  # an answer already in the canonical form
                expanded, problems = expand_compact_modifications(parsed)
            except LLMPredictionError as exc:
                if not _was_unreadable(exc):
                    raise
                problems = [str(exc)]
            if expanded is not None:
                unread.extend(problems)
                return expanded
            logger.warning("[ClassDiagram] The compact answer cannot be read (%s); asking in the long form", problems)
            form.compact = False
        if system_prompt == class_prompts.MODIFY_SYSTEM_PROMPT_CLASS_COMPACT:
            system_prompt = class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
        return self.predict_structured(
            user_prompt, ClassModificationResponse, system_prompt=system_prompt, model=MODEL_GENERATION_SMALL)

    _TARGET_NAME_KEYS = ("className", "attributeName", "methodName", "constraintName", "sourceClass", "targetClass")

    @staticmethod
    def _classes_of(mod: Dict[str, Any]) -> set:
        """Lowercased names of the classes an edit is about."""
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        names = [target.get("className"), target.get("sourceClass"), target.get("targetClass"), changes.get("className")]
        return {n.strip().lower() for n in names if isinstance(n, str) and n.strip()}

    @classmethod
    def _named_in(cls, mod: Dict[str, Any], request_text: Optional[str]) -> bool:
        """Whether the user's message writes every name *mod* targets: a name
        the model did not get from the message is its own slip."""
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        names = [v.strip().lower() for k in cls._TARGET_NAME_KEYS if isinstance(v := target.get(k), str) and v.strip()]
        text = (request_text or "").lower()
        return bool(names) and all(name in text for name in names)

    def _is_form_of_existing(self, mod: Dict[str, Any], current_model: Optional[Dict[str, Any]]) -> bool:
        """Whether a name *mod* targets is not in the diagram but close to one that is
        (Customers for Customer, Kunden for Kunde): the model can point the edit at that one."""
        def close(name: Any, known: Dict[str, Any]) -> bool:
            key = self._plain_letters(name).strip().lower() if isinstance(name, str) else ""
            return bool(key) and key not in known and bool(get_close_matches(key, list(known), n=1, cutoff=0.75))

        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        classes = self._members_by_class(current_model)
        own = classes.get(str(target.get("className") or "").strip().lower(), ("", {}))[1]
        return any(close(target.get(key), classes) for key in ("className", "sourceClass", "targetClass")) or any(
            close(self._clean_member_name(target.get(key)), own) for key in ("attributeName", "methodName") if target.get(key))

    @staticmethod
    def _set_parts(mod: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``(target, changes)`` of an edit without the fields that are empty."""
        return tuple(  # type: ignore[return-value]
            {k: v for k, v in part.items() if v not in (None, [], "")} if isinstance(part := mod.get(key), dict) else {}
            for key in ("target", "changes")
        )

    @classmethod
    def _edit_line(cls, mod: Dict[str, Any]) -> str:
        """One edit as the model wrote it, without the fields it left empty."""
        target, changes = cls._set_parts(mod)
        return json.dumps({"action": mod.get("action"), **({"target": target} if target else {}),
                           **({"changes": changes} if changes else {})}, ensure_ascii=False, default=str)

    def _edited_part(self, mod: Dict[str, Any]) -> Tuple[Any, ...]:
        """What an edit is about besides its class: the member, the rule or the linked classes."""
        target, changes = self._set_parts(mod)
        if target.get("sourceClass") or target.get("targetClass"):
            return ("link", frozenset(str(target.get(k) or "").strip().lower() for k in ("sourceClass", "targetClass")))
        adds = str(mod.get("action")).startswith("add_")
        name = next((v for v in (target.get("attributeName"), target.get("methodName"), target.get("constraintName"),
                                 (changes.get("name") or changes.get("constraint")) if adds else None)
                     if isinstance(v, str)), "")
        # A new value may differ from another one only in a sign: +1 and -1.
        bare = enum_value_name(name) if mod.get("action") == "add_attribute" else self._clean_member_name(name)
        return ("member", self._plain_letters(bare).strip().lower())

    def _repeats(self, mod: Dict[str, Any], kept: Dict[str, Any]) -> bool:
        """Whether *mod* asks for nothing that the edit *kept* does not do. A class added
        again is left to :meth:`_check_edits`, which adds the members that are new."""
        action = mod.get("action")
        if action != kept.get("action") or action == "add_class":
            return False
        (target, changes), (kept_target, kept_changes) = self._set_parts(mod), self._set_parts(kept)
        if str(action).startswith("add_"):
            return (
                self._classes_of(mod) == self._classes_of(kept) and self._edited_part(mod) == self._edited_part(kept)
                and (action != "add_relationship" or all(
                    changes.get(k) == kept_changes.get(k) for k in ("name", "roleName", "relationshipType")))
            )
        if action == "modify_class" and kept_changes.get("name"):  # found by its new name by now
            kept_target = {**kept_target, "className": kept_changes["name"]}
        return target == kept_target and all(kept_changes.get(k) == v for k, v in changes.items())

    def _stand_ins(self, refused: Sequence[Dict[str, Any]], answered: List[Dict[str, Any]]) -> List[Optional[str]]:
        """For each refused edit how an edit of the second answer stands for it: ``"same part"``
        (it does the same to the same member or link, perhaps of another class, or adds an
        attribute of the same new enumeration to the class), ``"same class"``, or None. One edit
        stands for one. A class that is added is what a refused edit needs, not what stands for it."""
        new_enums = {name for m in answered if m.get("action") == "add_class" and self._set_parts(m)[1].get("isEnumeration")
                     for name in self._classes_of(m)}

        def link_name(mod: Dict[str, Any]) -> str:
            changes = self._set_parts(mod)[1] if mod.get("action") == "add_relationship" else {}
            return str(changes.get("name") or changes.get("roleName") or "").strip().lower()

        def type_of(mod: Dict[str, Any]) -> str:
            return str(self._set_parts(mod)[1].get("type") or "").strip().lower()

        def closeness(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[str, float]:
            if new.get("action") == "add_class" and old.get("action") != "add_class":
                return "", 0
            alike = SequenceMatcher(None, *(" ".join(sorted(self._classes_of(m))) for m in (old, new))).ratio()
            part = self._edited_part(old)
            if old.get("action") == new.get("action"):
                names = {link_name(old), link_name(new)} - {""}  # two names are two links between the same classes
                if part == self._edited_part(new) and (part[1] or alike > 0.75) and len(names) < 2:
                    return "same part", 2 + alike
                if old["action"] == "add_attribute" and type_of(old) == type_of(new) in new_enums and alike == 1:
                    return "same part", 1 + alike
            return ("same class", alike) if self._classes_of(old) & self._classes_of(new) else ("", 0)

        found: List[Optional[str]] = [None] * len(refused)
        used = set()
        pairs = [(closeness(old, new), i, j) for i, old in enumerate(refused) for j, new in enumerate(answered)]
        for (how, _), i, j in sorted(pairs, key=lambda pair: -pair[0][1]):
            if how and found[i] is None and j not in used:
                found[i] = how
                used.add(j)
        return found

    _WANTED_LINK_KEY = "_wantedName"
    _DIRECTED_KINDS = frozenset({"inheritance", "composition", "aggregation"})

    def _with_link(self, mod: Dict[str, Any], links: ExistingLinks, link_id: str, label: Optional[str]) -> Dict[str, Any]:
        """Also keeps the name the model gave the link until :meth:`_orient_relationship_edits` has read it."""
        found = super()._with_link(mod, links, link_id, label)
        if found.get("action") == "modify_relationship" and links.wanted:
            found["target"][self._WANTED_LINK_KEY] = links.wanted
        return found

    def _orient_relationship_edits(
        self, mods: List[Dict[str, Any]], model: Optional[Dict[str, Any]], notes: List[str],
        dropped: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Bring each edit of an existing relationship into the direction the link is stored in.

        A link is found whichever way round the model names its two classes, but
        the editor applies ``sourceMultiplicity``, ``targetMultiplicity`` and
        ``roleName`` to the ends as they are drawn. An edit written the other
        way round therefore gets its classes and multiplicities exchanged here.
        Its role then belongs to the source end, which the editor cannot rename
        by an edit: that part is not sent and *notes* says so (it used to rename
        the other end). The same holds when the model names the link by the
        role of its source end. A change of kind to one whose ends differ
        (inheritance, composition, aggregation) cannot be turned round in
        place: the link is removed and added anew in the direction asked for.
        A link of a class to itself has no direction to compare.
        """
        elements = model.get("elements") if isinstance(model, dict) else None
        relationships = model.get("relationships") if isinstance(model, dict) else None
        oriented: List[Dict[str, Any]] = []
        for mod in mods:
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            wanted = str(target.pop(self._WANTED_LINK_KEY, None) or "").strip().lower()
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else None
            if mod.get("action") == "add_relationship" and changes is not None:
                changes["sourceRole"] = None  # the editor names the target end of a new link only
            rel = (relationships or {}).get(target.get(self._LINK_ID_KEY)) if isinstance(relationships, dict) else None
            if mod.get("action") != "modify_relationship" or changes is None or not isinstance(rel, dict) or not isinstance(elements, dict):
                oriented.append(mod)
                continue
            ends = [rel.get(end) if isinstance(rel.get(end), dict) else {} for end in ("source", "target")]
            stored = [str((elements.get(end.get("element")) or {}).get("name") or "").strip() for end in ends]
            given = [str(target.get(key) or "").strip().lower() for key in ("sourceClass", "targetClass")]
            turned = stored[0].lower() != stored[1].lower() and given == [stored[1].lower(), stored[0].lower()]
            kind = str(changes.get("relationshipType") or "").lower()
            # A composition has one whole per part. When the direction asked for would give a
            # part several wholes, the link can only be a composition the way it is drawn:
            # its kind changes in place, both ends keep their names, and the reply says so.
            holds = not (kind == "composition" and is_reversed_composition(
                changes.get("sourceMultiplicity") or ends[1].get("multiplicity") or "1",
                changes.get("targetMultiplicity") or ends[0].get("multiplicity")))
            if turned and kind in self._DIRECTED_KINDS and not holds:
                notes.append(
                    f"**{stored[1]}** is the whole of this composition and **{stored[0]}** its part: the other "
                    f"way round one **{stored[1]}** would be a part of several, which a composition does not allow."
                )
            if turned and kind in self._DIRECTED_KINDS and holds:
                added = {k: v for k, v in changes.items() if v is not None and k != "sourceRole"}
                added.setdefault("sourceMultiplicity", ends[1].get("multiplicity") or None)
                added.setdefault("targetMultiplicity", ends[0].get("multiplicity") or None)
                if kind != "inheritance":
                    # The new link ends at the class the old one started from: that end keeps
                    # its role. The editor names only the target end of a new link, so the
                    # role of the other end cannot move with it, which the reply says.
                    added.setdefault("name", rel.get("name") or None)
                    added.setdefault("roleName", ends[0].get("role") or None)
                    if ends[1].get("role"):
                        notes.append(
                            f"The end at **{stored[1]}** lost its name **{ends[1]['role']}**: a link added "
                            "by chat can name one end only. It can be set again in the relationship's panel."
                        )
                oriented.append({"action": "remove_element", "target": {
                    "sourceClass": stored[0], "targetClass": stored[1], self._LINK_ID_KEY: target[self._LINK_ID_KEY]}})
                oriented.append({"action": "add_relationship", "target": {
                    "sourceClass": target.get("sourceClass"), "targetClass": target.get("targetClass")}, "changes": added})
                continue
            roles = [str(end.get("role") or "").strip().lower() for end in ends]
            # The new names of the two ends, as the model wrote them, then as the link is stored.
            new_roles = [changes.get("sourceRole"), changes.get("roleName")]
            if turned:
                target["sourceClass"], target["targetClass"] = stored
                changes["sourceMultiplicity"], changes["targetMultiplicity"] = (
                    changes.get("targetMultiplicity"), changes.get("sourceMultiplicity"))
                new_roles.reverse()
            # One new name for the end the model named by its role; the link's own name (by
            # convention the role of its target end) says nothing about the end that is meant.
            given = [r for r in new_roles if r]
            if (len(given) == 1 and wanted and roles[0] != roles[1] and wanted in roles
                    and wanted != str(rel.get("name") or "").strip().lower()):
                new_roles = [given[0], None] if wanted == roles[0] else [None, given[0]]
            changes["sourceRole"], changes["roleName"] = None, new_roles[1]
            if new_roles[0]:
                named = f" (**{ends[0].get('role')}**)" if ends[0].get("role") else ""
                notes.append(
                    f"The end of this relationship at **{stored[0]}**{named} cannot be renamed by chat yet, "
                    "so I left it as it is; its name can be changed in the relationship's panel."
                )
                if not any(v not in (None, "", []) for v in changes.values()):
                    if dropped is not None:
                        dropped.append(mod)
                    continue
            oriented.append(mod)
        return oriented

    _LINK_ID_KEY = "relationshipId"
    _LINK_NAME_KEY = "relationshipName"
    _LINK_END_KEYS = ("sourceClass", "targetClass")

    def _drop_echoes(self, mods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Strip the modify_relationship echoes of a modify_class rename
        (relationships are linked by ID and update automatically): an op
        on the renamed class that changes nothing but a name built from a
        renamed class ('ClientOrder'), not one of its own ('submits')."""
        renamed: set = set()
        for m in mods:
            if m.get("action") == "modify_class" and (m.get("changes") or {}).get("name"):
                renamed.update({(m.get("target") or {}).get("className"), m["changes"]["name"]})
        renamed.discard(None)

        def _is_rename_echo(m):
            if m.get("action") != "modify_relationship":
                return False
            target = m.get("target") or {}
            ends = {target.get(k) for k in ("sourceClass", "targetClass", "className")}
            changes = m.get("changes") or {}
            names = [changes.get(k) for k in ("name", "className") if isinstance(changes.get(k), str)]
            return bool(ends & renamed) and all(
                v is None for k, v in changes.items() if k not in ("name", "className")
            ) and all(any(r.lower() in n.lower() for r in renamed) for n in names)

        kept = [m for m in mods if not _is_rename_echo(m)]
        if len(kept) < len(mods):
            logger.info(
                f"[ClassDiagram] Stripped {len(mods) - len(kept)} "
                "spurious modify_relationship entries from class rename"
            )
        return kept

    def _existing_links(self, mod: Dict[str, Any], model: Dict[str, Any]) -> Optional[ExistingLinks]:
        action, target, changes = mod.get("action"), mod.get("target") or {}, mod.get("changes") or {}
        if action not in ("modify_relationship", "remove_element"):
            return None
        wanted = target.get("relationshipName")
        source, dest, owner = (target.get(k) for k in ("sourceClass", "targetClass", "className"))
        given = [source, dest] if source and dest else [c for c in dict.fromkeys((source, owner, dest)) if c]
        # "Delete all relationships of Order": the class stays
        all_of_one = len(given) == 1 and target.get("removeAll") and action == "remove_element" and not (
            target.get("attributeName") or target.get("methodName") or target.get("constraintName"))
        if len(given) < 2:
            if not wanted and not all_of_one:
                return None
            if given:  # the editor looks a relationship of one class up by className
                target.update(className=given[0], sourceClass=None, targetClass=None)
        elif action == "modify_relationship" and link_key(wanted) == link_key(changes.get("relationshipType")):
            wanted = target["relationshipName"] = None  # the kind it gets does not say which one
        classes = self._existing_classes(model)
        # An association reads either way, and the LLM names its ends in either order.
        source, dest = [element_ids(classes, name) for name in given] + [list(classes)] * (2 - len(given))
        links = {rid: rel for rid, rel in links_between(model, source, dest, either_way=True).items()
                 if relationship_kind(rel)}

        def names(rel: Dict[str, Any]) -> List[str]:
            kind = relationship_kind(rel)
            name = rel.get("name") or kind
            ends = [classes[link_end(rel, end)]["name"] for end in ("source", "target")]
            roles = [rel[end]["role"] for end in ("source", "target") if rel[end].get("role")]
            full = f"{name} ({' → '.join(ends)})"
            others = [name, kind, f"{name} ({kind})", *_KIND_ALIASES.get(kind, ()), *roles]
            return [*others, full] if len(given) == 2 else [full, *others, " → ".join(ends)]

        def goes_by_nothing(rel: Dict[str, Any]) -> bool:
            has_role = any(rel[end].get("role") for end in ("source", "target"))
            return not rel.get("name") and not has_role and relationship_kind(rel) != "inheritance"

        asks_for_a_kind = link_key(wanted) in {link_key(k) for kind, more in _KIND_ALIASES.items() for k in (kind, *more)}

        return ExistingLinks(
            "relationship",
            ("in the diagram", "of **{}**", "between **{}** and **{}**")[len(given)].format(*given),
            {rid: names(rel) for rid, rel in links.items()}, wanted=wanted,
            ends=given if len(given) == 2 else (), of=given[0] if all_of_one else None, either_way=True,
            unnamed=[rid for rid, rel in links.items() if goes_by_nothing(rel) and not asks_for_a_kind],
        )

    def _keep_ops_without_changes(self, mods: list, elements: Optional[Dict[str, Any]]) -> list:
        """Keep an op on a missing element: ``_drop_phantom_target_ops`` names it
        and, when every op misses, samples again."""
        if not elements:
            return []
        index = self._build_model_index({"elements": elements})
        return [m for m in mods if self._phantom_note_for_mod(m, *index) is not None]

    def generate_fallback_modification(self, request: str) -> Dict[str, Any]:
        """The reply when ``_build_modification`` crashes. It applies nothing:
        a placeholder op (``modify_class Unknown``) only made the editor report
        a second failure."""
        return self._error_response(
            "I couldn't apply that modification automatically. Could you rephrase your request? "
            "For example: *'Add a phone attribute to User'* or *'Create a relationship between "
            "Order and Product'*.",
            code=ErrorCode.GENERATION_ERROR.value, retryable=False,
        )

    # ------------------------------------------------------------------
    # Refactoring Action Expansion
    # ------------------------------------------------------------------

    _REFACTORING_ACTIONS = frozenset({
        "extract_class", "split_class", "merge_classes",
        "promote_attribute", "add_enum",
    })

    def _is_refactoring_action(self, spec: Dict[str, Any]) -> bool:
        """Return True if the modification spec contains a refactoring action."""
        mod = spec.get("modification", {})
        if isinstance(mod, dict) and mod.get("action") in self._REFACTORING_ACTIONS:
            return True
        for m in spec.get("modifications", []):
            if isinstance(m, dict) and m.get("action") in self._REFACTORING_ACTIONS:
                return True
        return False

    def _prepare_modification_spec(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
        lines: Optional[List[Tuple[Dict[str, Any], str]]] = None,
    ) -> Dict[str, Any]:
        """Expand refactoring actions into primitives, then guard against
        any relationship whose endpoint is an enumeration. *lines* receives,
        per primitive of a refactoring, the primitive and the sentence that describes it."""
        # Before the expansion, so it sees only the relationships the LLM
        # wrote: the ones a refactoring synthesises are already oriented
        # and the ones a merge copies from the canvas are the user's.
        self._fix_reversed_composition_mods(spec)
        if self._is_refactoring_action(spec):
            logger.info("[ClassDiagram] Detected refactoring action, expanding into primitives")
            spec = self._expand_refactoring_actions(spec, current_model, lines)
        self._rewrite_enum_relationship_mods(spec, current_model)
        return spec

    def _existing_classes(self, current_model: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """``{id: {"name", "type", "members", "methods"}}`` of the classes of *current_model*;
        *members* holds the lowercased attribute and literal names, *methods* those of the methods."""
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict):
            return {}
        classes = {
            eid: {"name": el["name"].strip(), "type": el["type"], "members": set(), "methods": set()}
            for eid, el in elements.items()
            if isinstance(el, dict) and el.get("type") in self._CLASS_LIKE_TYPES
            and isinstance(el.get("name"), str) and el["name"].strip()
        }
        for el in elements.values():
            kind = {"ClassAttribute": "members", "ClassMethod": "methods"}.get(el.get("type")) if isinstance(el, dict) else None
            if kind and el.get("owner") in classes:
                classes[el["owner"]][kind].add(self._clean_member_name(el.get("name")).lower())
        return classes

    def _name_classes_given_by_id(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> None:
        """Replace a class element id in a target's ``className`` /
        ``sourceClass`` / ``targetClass`` by the class name: the editor finds
        classes by name. Mutates *spec* in place."""
        names = {eid: c["name"] for eid, c in self._existing_classes(current_model).items()}
        mods = spec.get("modifications")
        for mod in mods if isinstance(mods, list) else [spec.get("modification")]:
            target = mod.get("target") if isinstance(mod, dict) else None
            if not isinstance(target, dict):
                continue
            for key in ("className", "sourceClass", "targetClass"):
                value = target.get(key)
                if isinstance(value, str) and value.strip() in names:
                    target[key] = names[value.strip()]

    def _add_members_to_existing_classes(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
        request_text: Optional[str] = None, references: str = "", already: Optional[set] = None,
    ) -> List[str]:
        """Turn an ``add_class`` of a class the diagram already has into
        ``add_attribute`` / ``add_method`` ops for the members it lacks.

        The editor skips such an ``add_class`` with all its members. A member
        the class or its generalization line already has is not added again
        (a subclass may not redeclare an inherited attribute), nor is a
        surrogate id (:meth:`_strip_surrogate_ids`). A name an earlier
        ``modify_class`` of the batch renames a class to is that class. Left
        as is for an enumeration (:meth:`_as_new_members` reads that one), and when
        the batch removes or renames that class.
        Mutates *spec*, which keeps no op when nothing is left to apply, and
        returns the notes for the reply; *already* collects the one that says
        everything is there."""
        mods = spec.get("modifications")
        mods = mods if isinstance(mods, list) else [spec.get("modification")]
        mods = [m for m in mods if isinstance(m, dict)]
        classes = self._existing_classes(current_model)
        existing = {c["name"].lower(): eid for eid, c in classes.items() if c["type"] != "Enumeration"}
        replaced = {
            str((m.get("target") or {}).get("className") or "").strip().lower()
            for m in mods
            if (m.get("action") == "remove_element"
                and not any((m.get("target") or {}).get(k) for k in (
                    "attributeName", "attributeId", "methodName", "methodId", "constraintName",
                    "relationshipName", "relationshipId", "sourceClass", "targetClass")))
            or (m.get("action") == "modify_class" and (m.get("changes") or {}).get("name"))
        }
        kept: List[Dict[str, Any]] = []
        present: List[str] = []
        notes: List[str] = []
        converted = False
        renamed_to: Dict[str, Tuple[str, str]] = {}
        for mod in mods:
            changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
            old = existing.get(str((mod.get("target") or {}).get("className") or "").strip().lower())
            if mod.get("action") == "modify_class" and old and str(changes.get("name") or "").strip():
                renamed_to[changes["name"].strip().lower()] = (old, changes["name"].strip())
            name = str(changes.get("className") or "").strip()
            eid, new_name = renamed_to.get(name.lower()) or (existing.get(name.lower()), None)
            if mod.get("action") != "add_class" or eid is None or changes.get("isEnumeration") or (
                    name.lower() in replaced and new_name is None):
                kept.append(mod)
                continue
            cls = {**classes[eid], "name": new_name or classes[eid]["name"]}
            self._strip_surrogate_ids([changes], request_text, references)
            line = self._inheritance_closure(current_model, {eid})
            present_in = {k: set().union(*(classes[i][k] for i in line if i in classes)) for k in ("members", "methods")}
            added = [
                {"action": action, "target": {"className": cls["name"]}, "changes": member}
                for key, action, has in (("attributes", "add_attribute", present_in["members"]),
                                         ("methods", "add_method", present_in["methods"]))
                for member in changes.get(key) or []
                if isinstance(member, dict) and isinstance(member.get("name"), str)
                and self._clean_member_name(member["name"]).lower() not in has
            ]
            logger.info(
                "[ClassDiagram] add_class '%s': the class exists; %d member op(s) instead",
                cls["name"], len(added),
            )
            kept += added
            converted = True
            if not added:
                present.append(cls["name"])
            if changes.get("isAbstract") and cls["type"] != "AbstractClass":
                notes.append(f"**{cls['name']}** already exists and is not abstract; I left that as it is.")
        if not converted:
            return []
        if present:
            listed = " and ".join(f"**{n}**" for n in present)
            verb = "is" if len(present) == 1 else "are"
            tail = "" if kept else ", so nothing changed"
            notes.insert(0, f"{listed} {verb} already in the diagram with those members{tail}.")
            if already is not None:
                already.add(notes[0])
        if kept:
            self._replace_ops(spec, kept)
        else:
            spec.pop("modification", None)
            spec.pop("modifications", None)
        return notes

    @staticmethod
    def _replace_ops(spec: Dict[str, Any], ops: List[Dict[str, Any]]) -> None:
        """Put *ops* (at least one) in *spec*, keeping a batch a batch."""
        if isinstance(spec.get("modifications"), list) or len(ops) > 1:
            spec.pop("modification", None)
            spec["modifications"] = ops
        else:
            spec["modification"] = ops[0]

    def _keep_identifiers_required(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Keep the identifier rules in the ``modify_attribute`` ops of *spec*:
        an identifier (``isId`` / ``isExternalId``) is never optional, and a
        class has at most one ``isId``. ``isOptional: true`` on an identifier is
        removed (an op left with no change is dropped); an attribute stored as
        optional that becomes an identifier also gets ``isOptional: false``; the
        old ``isId`` of a class whose primary key moves is cleared by an added
        op. Returns one note per repair; mutates *spec*."""
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict):
            return []
        classes = self._existing_classes(current_model)
        class_ids = {c["name"].lower(): eid for eid, c in classes.items()}
        attributes = {
            (el.get("owner"), self._clean_member_name(el.get("name")).lower()): el
            for el in elements.values()
            if isinstance(el, dict) and el.get("type") == "ClassAttribute"
        }
        mods = spec.get("modifications")
        mods = [m for m in (mods if isinstance(mods, list) else [spec.get("modification")])
                if isinstance(m, dict)]

        def _key(mod):
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            return (class_ids.get(str(target.get("className") or "").strip().lower()),
                    self._clean_member_name(target.get("attributeName")).lower())

        edits = [(m, _key(m), m["changes"]) for m in mods
                 if m.get("action") == "modify_attribute" and isinstance(m.get("changes"), dict)]
        cleared_ids = {key for _m, key, changes in edits if changes.get("isId") is False}
        kept: List[Dict[str, Any]] = []
        notes: List[str] = []
        changed = False
        for mod in mods:
            key = _key(mod)
            changes = mod.get("changes")
            adding = mod.get("action") == "add_attribute" and isinstance(changes, dict)
            if adding:  # a new attribute: its name is in changes, nothing is stored
                key = (key[0], self._clean_member_name(changes.get("name")).lower())
                attribute = {"name": changes.get("name")} if key[0] and key[1] else None
            else:
                attribute = attributes.get(key)
            if not (adding or mod.get("action") == "modify_attribute") \
                    or not isinstance(changes, dict) or attribute is None:
                kept.append(mod)
                continue
            name = self._clean_member_name(attribute.get("name"))
            owner = classes[key[0]]["name"]
            flag = {f: attribute.get(f) if changes.get(f) is None else changes[f]
                    for f in ("isId", "isExternalId")}
            if changes.get("isOptional") is True and (flag["isId"] or flag["isExternalId"]):
                changes.pop("isOptional")
                changed = True
                if adding:
                    notes.append(f"**{name}** in **{owner}** is required: an identifier cannot be optional.")
                else:
                    notes.append(
                        f"I kept **{name}** in **{owner}** required: it is marked as an identifier, "
                        "and an identifier cannot be optional. To make it optional, first remove its "
                        "identifier mark in the attribute's settings.")
                    if not any(v not in (None, "", []) for v in changes.values()):
                        continue
            kept.append(mod)
            if ((changes.get("isId") or changes.get("isExternalId")) and attribute.get("isOptional")
                    and changes.get("isOptional") is None):
                changes["isOptional"] = False
                notes.append(f"**{name}** in **{owner}** is now required: an identifier cannot be optional.")
            if changes.get("isId") is True:
                for (cls_id, attr_key), other in attributes.items():
                    if cls_id != key[0] or attr_key == key[1] or not other.get("isId") \
                            or (cls_id, attr_key) in cleared_ids:
                        continue
                    cleared_ids.add((cls_id, attr_key))
                    other_name = self._clean_member_name(other.get("name"))
                    kept.append({"action": "modify_attribute",
                                 "target": {"className": owner, "attributeName": other_name},
                                 "changes": {"isId": False}})
                    changed = True
                    notes.append(f"**{other_name}** is no longer the primary key of **{owner}**: "
                                 "a class has one.")
        if changed and kept:
            self._replace_ops(spec, kept)
        elif changed:
            spec.pop("modification", None)
            spec.pop("modifications", None)
        return notes

    def _keep_value_ranges_valid(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Keep the value-range rules in the ``add_attribute`` / ``modify_attribute`` ops of *spec*.

        Only an int or float attribute has a range, an int takes whole-number
        bounds, and the minimum is not above the maximum (the attribute's stored
        other bound counts). A bound that breaks a rule is removed from the op
        (an op left with no change is dropped) and the reply says so: the
        editor's backend would otherwise refuse the whole model. Returns one note
        per repair; mutates *spec*.
        """
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        elements = elements if isinstance(elements, dict) else {}
        classes = self._existing_classes(current_model) if elements else {}
        class_ids = {c["name"].lower(): eid for eid, c in classes.items()}
        attributes = {
            (el.get("owner"), self._clean_member_name(el.get("name")).lower()): el
            for el in elements.values()
            if isinstance(el, dict) and el.get("type") == "ClassAttribute"
        }
        mods = spec.get("modifications")
        mods = [m for m in (mods if isinstance(mods, list) else [spec.get("modification")])
                if isinstance(m, dict)]
        kept: List[Dict[str, Any]] = []
        notes: List[str] = []
        changed = False
        for mod in mods:
            changes = mod.get("changes")
            if (mod.get("action") not in ("add_attribute", "modify_attribute") or not isinstance(changes, dict)
                    or (changes.get("minValue") is None and changes.get("maxValue") is None)):
                kept.append(mod)
                continue
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            owner_name = str(target.get("className") or "").strip()
            attr_name = self._clean_member_name(
                changes.get("name") if mod["action"] == "add_attribute" else target.get("attributeName"))
            stored = (attributes.get((class_ids.get(owner_name.lower()), attr_name.lower()))
                      if mod["action"] == "modify_attribute" else None) or {}
            # An added attribute without a type is a str; an edited one the model does not hold is not judged.
            type_name = changes.get("type") or (
                "str" if mod["action"] == "add_attribute" else stored.get("attributeType"))
            requested = {k: changes[k] for k in ("minValue", "maxValue") if changes.get(k) is not None}
            where = f"**{attr_name}** in **{owner_name}**" if attr_name and owner_name else "that attribute"
            reason = None
            # The editor keeps a range only on a type it stores as int or float.
            stored_as = (self._EDITOR_TYPE_ALIASES.get(type_name.strip(), type_name.strip())
                         if isinstance(type_name, str) else type_name)
            if type_name is not None and stored_as not in ("int", "float"):
                reason = (f"{where} is `{type_name}`: only int and float attributes have a value range, "
                          "so I did not set one.")
            elif type_name is not None:
                low, high = (changes.get("minValue"), changes.get("maxValue"))
                if clean_value_range(stored_as, low, high) != (low, high):
                    # clean_value_range drops fractional int bounds and a crossed pair
                    reason = (f"The range of {where} was not set: an int attribute takes whole-number "
                              "bounds, and the minimum cannot be above the maximum.")
                else:
                    kept_range = self._stored_value_range(stored, stored_as)
                    low = low if low is not None else kept_range.get("minValue")
                    high = high if high is not None else kept_range.get("maxValue")
                    if (isinstance(low, (int, float)) and isinstance(high, (int, float))
                            and not isinstance(low, bool) and not isinstance(high, bool) and low > high):
                        reason = (f"The range of {where} was not set: the minimum would be above "
                                  "the maximum it already has.")
            if reason is None:
                kept.append(mod)
                continue
            for key in requested:
                changes.pop(key, None)
            changed = True
            notes.append(reason)
            if mod["action"] == "add_attribute" or any(v not in (None, "", []) for v in changes.values()):
                kept.append(mod)
        if changed and kept:
            self._replace_ops(spec, kept)
        elif changed:
            spec.pop("modification", None)
            spec.pop("modifications", None)
        return notes

    def _keep_max_lengths_valid(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Keep the maximum-length rule in the ``add_attribute`` / ``modify_attribute`` ops of *spec*.

        Only a str attribute has a maximum length, and it is a whole number of at
        least 1. A length that breaks the rule is removed from the op (an op left
        with no change is dropped) and the reply says so: the editor's backend
        would otherwise refuse the whole model. A 0 stays in a ``modify_attribute``
        op, where it removes the length. Returns one note per repair or removal;
        mutates *spec*.
        """
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        elements = elements if isinstance(elements, dict) else {}
        classes = self._existing_classes(current_model) if elements else {}
        class_ids = {c["name"].lower(): eid for eid, c in classes.items()}
        attributes = {
            (el.get("owner"), self._clean_member_name(el.get("name")).lower()): el
            for el in elements.values()
            if isinstance(el, dict) and el.get("type") == "ClassAttribute"
        }
        mods = spec.get("modifications")
        mods = [m for m in (mods if isinstance(mods, list) else [spec.get("modification")])
                if isinstance(m, dict)]
        kept: List[Dict[str, Any]] = []
        notes: List[str] = []
        changed = False
        for mod in mods:
            changes = mod.get("changes")
            if (mod.get("action") not in ("add_attribute", "modify_attribute") or not isinstance(changes, dict)
                    or changes.get("maxLength") is None):
                kept.append(mod)
                continue
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            owner_name = str(target.get("className") or "").strip()
            attr_name = self._clean_member_name(
                changes.get("name") if mod["action"] == "add_attribute" else target.get("attributeName"))
            stored = (attributes.get((class_ids.get(owner_name.lower()), attr_name.lower()))
                      if mod["action"] == "modify_attribute" else None) or {}
            # An added attribute without a type is a str; an edited one the model does not hold is not judged.
            type_name = changes.get("type") or (
                "str" if mod["action"] == "add_attribute" else stored.get("attributeType"))
            where = f"**{attr_name}** in **{owner_name}**" if attr_name and owner_name else "that attribute"
            if changes["maxLength"] == 0:
                if mod["action"] == "add_attribute":
                    changes.pop("maxLength")
                elif stored.get("maxLength") is not None:
                    notes.append(f"The maximum length of {where} was removed.")
                kept.append(mod)
                continue
            stored_as = (self._EDITOR_TYPE_ALIASES.get(type_name.strip(), type_name.strip())
                         if isinstance(type_name, str) else type_name)
            reason = None
            if type_name is not None and not is_text_type(stored_as):
                reason = (f"{where} is `{type_name}`: only str attributes have a maximum length, "
                          "so I did not set one.")
            elif clean_max_length("str", changes.get("maxLength")) is None:
                reason = (f"The maximum length of {where} was not set: it must be a whole number "
                          "of at least 1.")
            if reason is None:
                kept.append(mod)
                continue
            changes.pop("maxLength", None)
            changed = True
            notes.append(reason)
            if mod["action"] == "add_attribute" or any(v not in (None, "", []) for v in changes.values()):
                kept.append(mod)
        if changed and kept:
            self._replace_ops(spec, kept)
        elif changed:
            spec.pop("modification", None)
            spec.pop("modifications", None)
        return notes

    @staticmethod
    def _digits_note(problem: str, where: str, type_name: Optional[str]) -> str:
        """Why the digits of an attribute were not set, for the reply (*problem* is ``stated_digits_problem``'s)."""
        if problem == "type":
            return (f"{where} is `{type_name}`: only float attributes have a number of digits, "
                    "so I did not set one.")
        if problem == "total":
            return (f"The digits of {where} were not set: tell me also how many digits it has in all, "
                    "not only how many come after the point.")
        if problem == "many":
            return (f"The digits of {where} were not set: a database holds at most {MAX_PRECISION} digits in all, "
                    f"{MAX_SCALE} of them after the point.")
        return (f"The digits of {where} were not set: it needs at least 1 digit in all, "
                "and no more than that after the point.")

    def _keep_new_digits_valid(self, classes: Any) -> List[str]:
        """Keep only a valid ``precision`` / ``scale`` on the attributes of new *classes*, and return one note
        per attribute that lost them. An attribute without a type that has them is a float."""
        notes: List[str] = []
        for cls in classes if isinstance(classes, list) else []:
            for attribute in (cls.get("attributes") or [] if isinstance(cls, dict) else []):
                precision, scale = attribute.get("precision"), attribute.get("scale")
                if not precision and not scale:  # 0 of both is how some models write that none is stated
                    attribute.pop("precision", None)
                    attribute.pop("scale", None)
                    continue
                if not cls.get("isEnumeration") and (not attribute.get("type") or is_decimal_type(attribute["type"])):
                    attribute["type"] = "float"
                problem = stated_digits_problem(attribute.get("type"), attribute, precision, scale)
                if problem is None:
                    continue
                attribute.pop("precision", None)
                attribute.pop("scale", None)
                if not cls.get("isEnumeration"):
                    notes.append(self._digits_note(
                        problem, f"**{attribute.get('name')}** in **{cls.get('className')}**", attribute.get("type")))
        return notes

    def _keep_digits_valid(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Keep the rules of ``precision`` and ``scale`` (see ``stated_digits_problem``) in the ops of *spec*.

        A pair is judged with what the attribute has by then: its type and its stored other number, and what an
        earlier op of the batch sets. One that breaks a rule is removed from the op (an op left with no change
        is dropped) and the reply says so: the editor would ignore it. ``precision: 0`` stays in a
        ``modify_attribute`` op, where it removes both. Returns the notes; mutates *spec*.
        """
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        elements = elements if isinstance(elements, dict) else {}
        classes = self._existing_classes(current_model) if elements else {}
        known = {}
        for el in elements.values():
            if isinstance(el, dict) and el.get("type") == "ClassAttribute" and el.get("owner") in classes:
                key = (classes[el["owner"]]["name"].lower(), self._clean_member_name(el.get("name")).lower())
                known[key] = {"type": el.get("attributeType"), **self._stored_digits(el, el.get("attributeType"))}
        mods = spec.get("modifications")
        mods = [m for m in (mods if isinstance(mods, list) else [spec.get("modification")]) if isinstance(m, dict)]
        kept: List[Dict[str, Any]] = []
        notes: List[str] = []
        for mod in mods:
            kept.append(mod)
            changes = mod.get("changes")
            if not isinstance(changes, dict):
                continue
            if mod.get("action") == "add_class":
                notes.extend(self._keep_new_digits_valid([changes]))
            if mod.get("action") not in ("add_attribute", "modify_attribute"):
                continue
            adds = mod["action"] == "add_attribute"
            target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
            owner_name = str(target.get("className") or "").strip()
            attr_name = self._clean_member_name(changes.get("name") if adds else target.get("attributeName"))
            now = {} if adds else known.get((owner_name.lower(), attr_name.lower()), {})
            if not adds and not owner_name:  # the one attribute of that name, when the edit names no class
                same = [found for (_owner, name), found in known.items() if name == attr_name.lower()]
                now = same[0] if len(same) == 1 else {}
            precision, scale = changes.get("precision"), changes.get("scale")
            stated = {"precision": precision, "scale": scale}
            asked = precision is not None or scale is not None
            type_name = changes.get("type") or ("float" if adds and asked else now.get("type"))
            if asked and is_decimal_type(type_name) and (adds or changes.get("type")):
                changes["type"] = type_name = "float"  # the editor's word for any decimal number
            where = f"**{attr_name}** in **{owner_name}**" if attr_name and owner_name else "that attribute"
            if precision == 0:
                changes.pop("scale", None)
                if adds or not is_decimal_type(type_name or "float"):
                    changes.pop("precision")
                    if not adds and not changes.get("type"):
                        notes.append(f"{where} is `{type_name}`, which has no limit on its digits.")
                now = {"type": type_name}
            elif asked:
                if precision is None:
                    precision = now.get("precision")
                elif scale is None and now.get("scale") is not None:
                    changes["scale"] = scale = now["scale"]
                # An attribute the model does not hold is reported by a later check.
                problem = stated_digits_problem(type_name or "float", stated, precision, scale)
                if problem:
                    changes.pop("precision", None)
                    changes.pop("scale", None)
                    notes.append(self._digits_note(problem, where, type_name))
                else:
                    now = {"type": type_name, "precision": precision, "scale": scale}
            elif changes.get("type"):
                now = {**(now if is_decimal_type(type_name) else {}), "type": type_name}
            if asked and not adds and not any(v not in (None, []) for v in changes.values()):
                kept.pop()
            known[(owner_name.lower(), self._clean_member_name(changes.get("name") or attr_name).lower())] = now
        if kept and len(kept) < len(mods):
            self._replace_ops(spec, kept)
        elif not kept:
            spec.pop("modification", None)
            spec.pop("modifications", None)
        return notes

    def _expand_refactoring_actions(
        self, spec: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
        lines: Optional[List[Tuple[Dict[str, Any], str]]] = None,
    ) -> Dict[str, Any]:
        """Expand high-level refactoring actions into batches of primitive modifications.

        Each refactoring action (extract_class, split_class, etc.) is decomposed
        into a list of standard modification primitives (add_attribute,
        remove_element, add_relationship, etc.) that the frontend already knows
        how to apply.

        Returns a new spec with all refactoring actions expanded.
        """
        # Collect all inner modifications (single or batch)
        if "modifications" in spec and isinstance(spec["modifications"], list):
            raw_mods = list(spec["modifications"])
        elif "modification" in spec and isinstance(spec["modification"], dict):
            raw_mods = [spec["modification"]]
        else:
            return spec

        expanded: List[Dict[str, Any]] = []
        messages: List[str] = []
        # Pairs the LLM links itself in the same batch: an expansion must not
        # add a second association between them.
        linked = {
            frozenset(((m.get("target") or {}).get("sourceClass"),
                       (m.get("target") or {}).get("targetClass")))
            for m in raw_mods if m.get("action") == "add_relationship"
        }
        # Classes a merge created earlier in this batch, with their member
        # names (the editor's add_class skips a name that already exists).
        created: Dict[str, set] = {}

        for mod in raw_mods:
            action = mod.get("action", "")
            if action in ("extract_class", "split_class"):
                # split_class arrives as one op per new class, shaped like extract_class.
                sub_mods, msg = self._expand_extract_class(mod, current_model, linked)
            elif action == "merge_classes":
                sub_mods, msg = self._expand_merge_classes(mod, current_model, created)
            elif action == "promote_attribute":
                sub_mods, msg = self._expand_promote_attribute(mod, current_model, linked)
            elif action == "add_enum":
                sub_mods, msg = self._expand_add_enum(mod, current_model)
            else:
                # Not a refactoring action; pass through as-is
                expanded.append(mod)
                continue
            expanded.extend(sub_mods)
            messages.append(msg)
            if lines is not None:
                lines.extend((sub, msg) for sub in sub_mods)

        if not expanded:
            # Every refactor lacked a name it needs: say so, apply nothing.
            return assistant_message(" ".join(messages))

        result = dict(spec)
        # Always use batch format for expanded results
        result.pop("modification", None)
        result["modifications"] = expanded
        if messages:
            result["message"] = " ".join(messages)
        return result

    @staticmethod
    def _incomplete_refactor(action: str, needs: str) -> tuple:
        """No primitives for a refactor the LLM left without a required name."""
        logger.warning("[ClassDiagram] %s without %s; not applied", action, needs)
        return [], f"I couldn't apply the {action.replace('_', ' ')}: it needs {needs}."

    @staticmethod
    def _refactor_relationship(
        source: str, target: str, changes: Dict[str, Any], default_type: str,
    ) -> Dict[str, Any]:
        """The link a refactor adds from the source class to the class it created.

        Inheritance runs the other way: the created class is the subclass. So
        do a Composition and an Aggregation, whose target is the whole: the
        created class is the part of the class it came from, and the target
        end is named after that class.
        """
        rel_type = changes.get("relationshipType") or default_type
        name = changes.get("roleName") or f"has{target}"
        source_mult = changes.get("sourceMultiplicity") or "1"
        target_mult = changes.get("targetMultiplicity") or "1"
        if rel_type == "Inheritance":
            source, target = target, source
        elif whole_part_kind(rel_type):
            source, target = target, source
            source_mult, target_mult = target_mult, source_mult
            name = target[:1].lower() + target[1:]
        return {
            "action": "add_relationship",
            "target": {"sourceClass": source, "targetClass": target},
            "changes": {
                "relationshipType": rel_type,
                "sourceMultiplicity": source_mult,
                "targetMultiplicity": target_mult,
                "name": name,
            },
        }

    def _expand_extract_class(
        self, mod: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
        linked: frozenset = frozenset(),
    ) -> tuple:
        """Expand extract_class (or one part of a split_class) into primitive modifications.

        Reads target.className (source class), changes.className (new class)
        and changes.attributes (the attributes to move; target.attributeName
        as a comma list also works). Produces an add_class carrying the moved
        attributes with their current types, a remove_element per moved
        attribute, and a Composition (or changes.relationshipType) linking the
        source and the new class.
        """
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        source_class = target.get("className")
        new_class = changes.get("className") or changes.get("name")
        names = [a["name"] for a in changes.get("attributes") or [] if a.get("name")]
        if not names and target.get("attributeName"):
            names = [n.strip() for n in target["attributeName"].split(",") if n.strip()]
        if not (source_class and new_class and names):
            return self._incomplete_refactor(
                mod.get("action", "extract_class"),
                "the source class, the new class name and the attributes to move")

        current = {a["name"]: a for a in self._class_members(source_class, current_model)[0]}
        moved = [current.get(n) or {"name": n, "type": "str", "visibility": "public"} for n in names]

        primitives: List[Dict[str, Any]] = [{
            "action": "add_class",
            "target": {"className": new_class},
            "changes": {"className": new_class, "attributes": moved, "methods": []},
        }]
        primitives += [
            {"action": "remove_element",
             "target": {"className": source_class, "attributeName": n}}
            for n in names if n in current
        ]
        if frozenset((source_class, new_class)) not in linked:
            primitives.append(self._refactor_relationship(
                source_class, new_class, changes, "Composition"))

        verb = "Split" if mod.get("action") == "split_class" else "Extracted"
        msg = (
            f"{verb} **{new_class}** out of **{source_class}** with "
            f"attributes: {', '.join(f'`{n}`' for n in names)}."
        )
        return primitives, msg

    def _expand_merge_classes(
        self, mod: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
        created: Optional[Dict[str, set]] = None,
    ) -> tuple:
        """Expand merge_classes into primitive modifications.

        Reads target.className (the class merged away) and changes.name (the
        class it merges into, existing or new). The surviving class receives
        the absorbed class's attributes, methods and relationships; then the
        absorbed class is removed (which drops its own relationships).
        """
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        absorbed = target.get("className")
        survivor = changes.get("name") or changes.get("className")
        if not (absorbed and survivor) or absorbed == survivor:
            return self._incomplete_refactor(
                "merge_classes", "the class to merge and a different class to merge it into")
        created = {} if created is None else created

        attrs, methods, absorbed_id = self._class_members(absorbed, current_model)
        survivor_attrs, survivor_methods, survivor_id = self._class_members(survivor, current_model)
        primitives: List[Dict[str, Any]] = []
        # A class has one primary key: a second one that moves in stays an identifier.
        keyed = created.setdefault("\0with a primary key", set())
        if survivor in keyed or any(a.get("isId") for a in survivor_attrs):
            for attr in attrs:
                if attr.pop("isId", None):
                    attr["isExternalId"] = True
        if any(a.get("isId") for a in attrs + survivor_attrs):
            keyed.add(survivor)

        if survivor_id is None and survivor not in created:
            # New class: the editor's add_class carries the members in one op.
            created[survivor] = {x["name"].lower() for x in attrs + methods}
            primitives.append({
                "action": "add_class",
                "target": {"className": survivor},
                "changes": {"className": survivor, "attributes": attrs, "methods": methods},
            })
        else:
            # Existing class: add_class would be skipped, so extend it in place.
            have = created.setdefault(survivor, set()) | {
                x["name"].lower() for x in survivor_attrs + survivor_methods}
            for action, members in (("add_attribute", attrs), ("add_method", methods)):
                for member in members:
                    if member["name"].lower() not in have:
                        have.add(member["name"].lower())
                        primitives.append({"action": action, "target": {"className": survivor},
                                           "changes": member})
            created[survivor] |= have

        primitives += self._redirected_relationships(absorbed_id, survivor_id, survivor, current_model)
        primitives.append({"action": "remove_element", "target": {"className": absorbed}})

        msg = f"Merged **{absorbed}** into **{survivor}**."
        return primitives, msg

    def _redirected_relationships(
        self, absorbed_id: Optional[str], survivor_id: Optional[str], survivor: str,
        current_model: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """add_relationship ops re-creating the absorbed class's links on the survivor.

        A link between the two merged classes is dropped (it would become a
        self-association), and so is one to a non-class element (an OCL
        constraint box). Source role names and explicit navigability are not
        expressible in add_relationship and are not carried over. The editor
        writes changes.name to the target end, so the end name is kept and the
        relationship label becomes that name.
        """
        if absorbed_id is None or not isinstance(current_model, dict):
            return []
        elements = current_model.get("elements") or {}
        relationships = current_model.get("relationships") or {}
        out: List[Dict[str, Any]] = []
        for rel in relationships.values():
            if not isinstance(rel, dict):
                continue
            src = (rel.get("source") or {}).get("element")
            tgt = (rel.get("target") or {}).get("element")
            if absorbed_id not in (src, tgt) or {src, tgt} == {absorbed_id, survivor_id}:
                continue
            if rel.get("type") == "ClassOCLLink" or any(
                    end != absorbed_id and (elements.get(end) or {}).get("type") not in self._CLASS_LIKE_TYPES
                    for end in (src, tgt)):
                continue
            names = [
                survivor if end == absorbed_id else (elements.get(end) or {}).get("name")
                for end in (src, tgt)
            ]
            if not all(names):
                continue
            out.append({
                "action": "add_relationship",
                "target": {"sourceClass": names[0], "targetClass": names[1]},
                "changes": {
                    # Editor type ("ClassComposition") -> assistant type ("Composition").
                    "relationshipType": re.sub(r"^Class", "", rel.get("type") or "") or "Association",
                    "sourceMultiplicity": (rel.get("source") or {}).get("multiplicity") or "1",
                    "targetMultiplicity": (rel.get("target") or {}).get("multiplicity") or "1",
                    "name": (rel.get("target") or {}).get("role") or rel.get("name") or "",
                },
            })
        return out

    def _expand_promote_attribute(
        self, mod: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
        linked: frozenset = frozenset(),
    ) -> tuple:
        """Expand promote_attribute into primitive modifications.

        Reads target.className + target.attributeName (the attribute) and
        changes.className (the new class; defaults to the capitalised
        attribute name). The new class gets changes.attributes, or else the
        promoted attribute itself; the attribute leaves the source class, and
        a Composition makes the new class a part of the source class, as the
        editor's own promote_attribute does.
        """
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        source_class = target.get("className")
        attribute = target.get("attributeName")
        if not (source_class and attribute):
            return self._incomplete_refactor(
                "promote_attribute", "the class and the attribute to promote")
        new_class = changes.get("className") or changes.get("name") or attribute[:1].upper() + attribute[1:]

        current = {a["name"]: a for a in self._class_members(source_class, current_model)[0]}
        new_attrs = [
            {k: v for k, v in a.items() if v is not None}
            for a in changes.get("attributes") or [] if a.get("name")
        ] or [current.get(attribute) or {"name": attribute, "type": "str", "visibility": "public"}]

        primitives: List[Dict[str, Any]] = [{
            "action": "add_class",
            "target": {"className": new_class},
            "changes": {"className": new_class, "attributes": new_attrs, "methods": []},
        }]
        if attribute in current:
            primitives.append({
                "action": "remove_element",
                "target": {"className": source_class, "attributeName": attribute},
            })
        if frozenset((source_class, new_class)) not in linked:
            primitives.append(self._refactor_relationship(
                source_class, new_class, changes, "Composition"))

        msg = (
            f"Promoted `{attribute}` from **{source_class}** into a new "
            f"**{new_class}** class with {len(new_attrs)} attribute(s)."
        )
        return primitives, msg

    def _expand_add_enum(
        self, mod: Dict[str, Any], current_model: Optional[Dict[str, Any]] = None,
    ) -> tuple:
        """Expand add_enum into primitive modifications.

        Reads the same fields as add_class with isEnumeration: changes.className
        (the enumeration) and changes.attributes (its literals). An optional
        target.className + target.attributeName is retyped to the enumeration.
        """
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        enum_name = changes.get("className") or changes.get("name")
        values = [a["name"] for a in changes.get("attributes") or [] if a.get("name")]
        if not (enum_name and values):
            return self._incomplete_refactor("add_enum", "the enumeration name and its values")

        # Literals stay untyped: typing them by the enum name rendered "Low: Status".
        primitives: List[Dict[str, Any]] = [{
            "action": "add_class",
            "target": {"className": enum_name},
            "changes": {
                "className": enum_name,
                "isEnumeration": True,
                "attributes": [{"name": v, "visibility": "public"} for v in values],
                "methods": [],
            },
        }]
        used_by = target if target.get("className") and target.get("attributeName") else {}
        if used_by:
            primitives.append({
                "action": "modify_attribute",
                "target": {"className": target["className"], "attributeName": target["attributeName"]},
                "changes": {"type": enum_name},
            })
        return primitives, self._enumeration_sentence(primitives[0]["changes"], used_by)

    # ------------------------------------------------------------------
    # Attribute Resolution Helpers
    # ------------------------------------------------------------------

    _VISIBILITY_SYMBOLS = {"+": "public", "-": "private", "#": "protected", "~": "package"}

    @staticmethod
    def _stored_value_range(attribute: Dict[str, Any], type_name: Optional[str]) -> Dict[str, Any]:
        """The ``minValue`` / ``maxValue`` a stored attribute keeps when it moves to another class."""
        low, high = clean_value_range(type_name, attribute.get("minValue"), attribute.get("maxValue"))
        return {key: bound for key, bound in (("minValue", low), ("maxValue", high)) if bound is not None}

    @staticmethod
    def _stored_max_length(attribute: Dict[str, Any], type_name: Optional[str]) -> Dict[str, Any]:
        """The ``maxLength`` a stored attribute keeps when it moves to another class."""
        length = clean_max_length(type_name, attribute.get("maxLength"))
        return {} if length is None else {"maxLength": length}

    @staticmethod
    def _stored_digits(attribute: Dict[str, Any], type_name: Optional[str]) -> Dict[str, Any]:
        """The ``precision`` / ``scale`` a stored attribute keeps when it moves to another class."""
        digits = {key: attribute[key] for key in ("precision", "scale") if attribute.get(key) is not None}
        return digits if digits_problem(type_name, digits.get("precision"), digits.get("scale")) is None else {}

    def _class_members(
        self, class_name: str, current_model: Optional[Dict[str, Any]],
    ) -> tuple:
        """Return ``(attributes, methods, class_id)`` of *class_name* in *current_model*.

        Members come back in the shape add_class / add_attribute / add_method
        take in ``changes`` (name, type or returnType + parameters,
        visibility). Reads the editor format (members are separate
        ClassAttribute / ClassMethod elements owned by the class) and inline
        member dicts. ``class_id`` is None when the class is absent.
        """
        elements = current_model.get("elements") if isinstance(current_model, dict) else None
        if not isinstance(elements, dict):
            return [], [], None
        class_id = next(
            (eid for eid, el in elements.items()
             if isinstance(el, dict) and el.get("name") == class_name
             and el.get("type") in _CLASS_ELEMENT_TYPES),
            None,
        )
        if class_id is None:
            return [], [], None

        attrs: List[Dict[str, Any]] = []
        methods: List[Dict[str, Any]] = []
        cls = elements[class_id]
        members = [(el, el.get("type") == "ClassMethod") for el in elements.values()
                   if isinstance(el, dict) and el.get("owner") == class_id
                   and el.get("type") in ("ClassAttribute", "ClassMethod")]
        members += [(m, key == "methods") for key in ("attributes", "methods")
                    for m in cls.get(key) or [] if isinstance(m, dict)]
        for el, is_method in members:
            raw = (el.get("name") or "").strip()
            name = self._clean_member_name(raw)
            if not name:
                continue
            spec: Dict[str, Any] = {
                "name": name,
                "visibility": el.get("visibility") or self._VISIBILITY_SYMBOLS.get(raw[:1], "public"),
            }
            if is_method:
                # Editor methods carry the signature in the name: "+ f(a: int): bool".
                params = re.search(r"\(([^)]*)\)", raw)
                spec["parameters"] = el.get("parameters") or [
                    {"name": p.split(":")[0].strip(), "type": p.split(":", 1)[1].strip()}
                    if ":" in p else {"name": p.strip()}
                    for p in (params.group(1).split(",") if params else []) if p.strip()
                ]
                returns = raw.rsplit("):", 1)
                spec["returnType"] = (
                    (returns[1].strip() if len(returns) == 2 else None)
                    or el.get("returnType") or el.get("attributeType") or "any"
                )
                for key in ("code", "implementationType"):
                    if el.get(key):
                        spec[key] = el[key]
                methods.append(spec)
            else:
                inline_type = el.get("type") if el.get("type") != "ClassAttribute" else None
                spec["type"] = el.get("attributeType") or inline_type or (
                    raw.split(":", 1)[1].strip() if ":" in raw else "str")
                # Every flag the attribute stores: without the identifier marks the
                # app stopped refusing duplicates after a merge or an extraction.
                for key in ("isOptional", "isDerived", "defaultValue", "isId", "isExternalId"):
                    if el.get(key) not in (None, False, ""):
                        spec[key] = el[key]
                spec.update(self._stored_value_range(el, spec["type"]))
                spec.update(self._stored_max_length(el, spec["type"]))
                spec.update(self._stored_digits(el, spec["type"]))
                attrs.append(spec)
        return attrs, methods, class_id
