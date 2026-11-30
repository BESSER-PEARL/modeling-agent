"""
Base Diagram Handler
Provides common functionality for all diagram type handlers.

Positions are computed **after** the LLM returns semantic content by the
deterministic :pymod:`layout_engine` – the LLM is never asked to produce
pixel coordinates.
"""

import copy
import json
import logging
import random
import sys
import time
import uuid
from typing import Callable, Dict, Any, FrozenSet, List, NamedTuple, Optional, Sequence, Type
from abc import ABC, abstractmethod

from pydantic import BaseModel

from common.agent_config import LLM_MAX_TOKENS_SMALL, LLM_MAX_TOKENS_LARGE, LLM_TEMPERATURE
from common.settings import AgentSettings
from llm.byok import is_active as byok_is_active, user_key_fault
from llm.model_config import MODEL_CLASSIFIER, MODEL_GENERATION_SMALL
from llm.provider import LLMProvider, OutputTruncated
from llm.retry import is_transient
from .layout_engine import apply_layout
from common.errors import (
    ErrorCode, LLMPredictionError, ModelRefusal, build_error_response,
    is_key_rejection, non_recoverable_cause, _RECOVERY_HINTS,
)

from utilities.image_inputs import content_text, openai_content
from utilities.json_repair import loads_tolerant, validate_llm_json
from protocol.actions import Action, assistant_message

logger = logging.getLogger(__name__)

# Full prompt/response content is DEBUG-only by default: prompts embed
# conversation history and the user's model summaries, which must not land
# in plaintext INFO logs (compliance + log volume). Set LOG_PROMPTS=1 to
# restore INFO-level content logging for a debugging session.
_LOG_PROMPTS = AgentSettings().log_prompts
_log_content = logger.info if _LOG_PROMPTS else logger.debug

# Longest new member name a rename reply quotes: the schemas' member-name cap.
_MAX_QUOTED_NAME = 50


# ---------------------------------------------------------------------------
# Lightweight schema validation helpers
# ---------------------------------------------------------------------------

def _check_type(value: Any, expected: type, path: str) -> Optional[str]:
    """Return an error string if *value* is not an instance of *expected*."""
    if not isinstance(value, expected):
        return f"{path}: expected {expected.__name__}, got {type(value).__name__}"
    return None


def validate_spec(
    spec: Dict[str, Any],
    required_keys: Dict[str, type],
    optional_keys: Optional[Dict[str, type]] = None,
    label: str = "spec",
) -> List[str]:
    """Validate that *spec* contains *required_keys* with matching types.

    Returns a list of human-readable error strings (empty == valid).
    """
    errors: List[str] = []
    if not isinstance(spec, dict):
        return [f"{label}: expected a JSON object, got {type(spec).__name__}"]

    for key, expected_type in required_keys.items():
        if key not in spec:
            errors.append(f"{label}.{key}: missing required field")
        else:
            err = _check_type(spec[key], expected_type, f"{label}.{key}")
            if err:
                errors.append(err)

    if optional_keys:
        for key, expected_type in optional_keys.items():
            if key in spec:
                err = _check_type(spec[key], expected_type, f"{label}.{key}")
                if err:
                    errors.append(err)

    return errors


# Reusable required-key dicts for the most common specs -----------------

SINGLE_CLASS_REQUIRED = {"className": str}
SINGLE_CLASS_OPTIONAL = {"attributes": list, "methods": list}

SYSTEM_CLASS_REQUIRED = {"classes": list}
SYSTEM_CLASS_OPTIONAL = {"systemName": str, "relationships": list}

SINGLE_OBJECT_REQUIRED = {"objectName": str, "className": str}
SINGLE_OBJECT_OPTIONAL = {"classId": str, "attributes": list}

SYSTEM_OBJECT_REQUIRED = {"objects": list}
SYSTEM_OBJECT_OPTIONAL = {"systemName": str, "links": list}

SINGLE_STATE_REQUIRED = {"stateName": str}
SINGLE_STATE_OPTIONAL = {"stateType": str, "entryAction": str, "exitAction": str, "doActivity": str}

SYSTEM_STATE_REQUIRED = {"states": list}
SYSTEM_STATE_OPTIONAL = {"systemName": str, "transitions": list}

MODIFICATION_REQUIRED = {"modification": dict}
MODIFICATION_INNER_REQUIRED = {"action": str, "target": dict}

# ---------------------------------------------------------------------------
# Error taxonomy — now delegated to the unified ``common.errors`` module.
# The module-level alias is kept so that existing references within this
# file (e.g. _error_response) continue to resolve.
# ---------------------------------------------------------------------------
_ERROR_RECOVERY = _RECOVERY_HINTS

# Appended to the request when a structured reply was cut off at the token cap.
_CONCISE_RETRY_NOTE = (
    "\n\nIMPORTANT: Your previous response was too long and was "
    "truncated. Be CONCISE. Output ONLY the minimal JSON matching "
    "the schema — no extra fields, no elaboration, no unnecessary data."
)


def _raise_if_provider_fault(error: Exception) -> None:
    """A refused or limited key (the user's or the shared one) is no case for
    "please rephrase" or a fallback diagram: hand the provider's error to the
    caller, which says what to do."""
    cause = non_recoverable_cause(error)
    if (
        user_key_fault(error) is not None
        or is_key_rejection(error)
        or type(cause).__name__ == "RateLimitError"
    ):
        raise cause from None


def _after_transport_retries(error: Optional[BaseException]) -> bool:
    """Whether *error* or its cause is a timeout, connection error or 5xx: the
    client's own retries (``llm.retry`` on the shared key, the SDK's on a
    user's key) already gave up on it, so another attempt only adds waiting."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if is_transient(error):
            return True
        error = error.__cause__ or error.__context__
    return False


class ReplyNow(NamedTuple):
    """Returned by a ``_prepare_*`` hook to answer with ``reply`` and skip the LLM."""

    reply: Dict[str, Any]


class BaseDiagramHandler(ABC):
    """Base class for all diagram type handlers"""

    def __init__(self, llm):
        """Initialize handler with LLM instance"""
        self.llm = llm

    @property
    def llm_provider(self) -> LLMProvider:
        """Every LLM call of the handler goes through this, over the injected LLM."""
        return LLMProvider(self.llm)

    @abstractmethod
    def get_diagram_type(self) -> str:
        """Return the diagram type this handler supports"""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt for this diagram type"""
        pass

    # ------------------------------------------------------------------
    # Generation template. Each public entry point runs the handler's
    # ``_prepare_*`` hook (everything before the LLM call: prompts, model
    # normalisation), then its ``_build_*`` hook (LLM call, repair, layout,
    # reply) inside the failure handling. An exception from ``_prepare_*``
    # propagates to the caller, whose error reply answers it; from
    # ``_build_*``, an ``LLMPredictionError`` (refusals included) becomes the
    # ``_*_failure_reply`` and any other exception the ``_*_crash_reply``.
    # The hooks after ``_prepare_*`` get its result as ``prepared``.
    # ------------------------------------------------------------------

    #: Reply when the LLM call of ``generate_complete_system`` fails.
    _SYSTEM_FAILURE_MESSAGE: str = "I couldn't generate that diagram. Please try again or rephrase your request."
    #: Reply when the LLM call of ``generate_single_element`` fails.
    _SINGLE_FAILURE_MESSAGE: str = "I couldn't generate that element. Please try again or rephrase your request."
    #: ``errorCode`` of those replies; None keeps ``_error_response``'s default.
    _LLM_FAILURE_CODE: Optional[str] = None
    #: Reply when ``_build_system`` / ``_build_single_element`` crashes; nothing is applied.
    _SYSTEM_CRASH_MESSAGE: str = (
        "Something went wrong while building that diagram, so your current diagram is unchanged. "
        "Please try again."
    )
    _SINGLE_CRASH_MESSAGE: str = (
        "Something went wrong while building that element, so your diagram is unchanged. Please try again."
    )

    def generate_complete_system(
        self, user_request: str, existing_model: Optional[Dict[str, Any]] = None, **kwargs,
    ) -> Dict[str, Any]:
        """Generate a complete diagram (template method around ``_build_system``)."""
        tag = self.get_diagram_type()
        logger.info(f"[{tag}] generate_complete_system called with: {user_request[:120]!r}")
        prepared = self._prepare_system(user_request, existing_model, **kwargs)
        if isinstance(prepared, ReplyNow):
            return prepared.reply
        try:
            return self._build_system(user_request, existing_model, prepared=prepared, **kwargs)
        except LLMPredictionError as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_complete_system LLM FAILED: {exc}")
            return self._system_failure_reply(exc, user_request, existing_model, prepared=prepared, **kwargs)
        except Exception as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_complete_system FAILED: {exc}", exc_info=True)
            return self._system_crash_reply(exc, user_request, existing_model, prepared=prepared, **kwargs)

    def _prepare_system(
        self, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Any:
        """Work before the LLM call; a crash here propagates. May return ``ReplyNow``."""
        return None

    @abstractmethod
    def _build_system(
        self, user_request: str, existing_model: Optional[Dict[str, Any]], *, prepared: Any = None, **kwargs,
    ) -> Dict[str, Any]:
        """LLM → repair → layout → reply envelope for a complete diagram."""

    def _system_failure_reply(
        self, exc: Exception, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self._error_response(self._SYSTEM_FAILURE_MESSAGE, code=self._LLM_FAILURE_CODE)

    def _system_crash_reply(
        self, exc: Exception, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self._error_response(self._SYSTEM_CRASH_MESSAGE, code=ErrorCode.GENERATION_ERROR.value)

    def generate_single_element(
        self, user_request: str, existing_model: Optional[Dict[str, Any]] = None, **kwargs,
    ) -> Dict[str, Any]:
        """Generate one element (template method around ``_build_single_element``)."""
        tag = self.get_diagram_type()
        prepared = self._prepare_single_element(user_request, existing_model, **kwargs)
        if isinstance(prepared, ReplyNow):
            return prepared.reply
        try:
            return self._build_single_element(user_request, existing_model, prepared=prepared, **kwargs)
        except LLMPredictionError as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_single_element LLM FAILED: {exc}")
            return self._single_failure_reply(exc, user_request, existing_model, prepared=prepared, **kwargs)
        except Exception as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_single_element FAILED: {exc}", exc_info=True)
            return self._single_crash_reply(exc, user_request, existing_model, prepared=prepared, **kwargs)

    def _prepare_single_element(
        self, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Any:
        """Work before the LLM call; a crash here propagates. May return ``ReplyNow``."""
        return None

    @abstractmethod
    def _build_single_element(
        self, user_request: str, existing_model: Optional[Dict[str, Any]], *, prepared: Any = None, **kwargs,
    ) -> Dict[str, Any]:
        """LLM → repair → layout → reply envelope for one element."""

    def _single_failure_reply(
        self, exc: Exception, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self._error_response(self._SINGLE_FAILURE_MESSAGE, code=self._LLM_FAILURE_CODE)

    def _single_crash_reply(
        self, exc: Exception, user_request: str, existing_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self._error_response(self._SINGLE_CRASH_MESSAGE, code=ErrorCode.GENERATION_ERROR.value)

    def _error_response(
        self,
        error_code_or_message: str = "generation_error",
        details: str = "",
        *,
        message: Optional[str] = None,
        code: Optional[str] = None,
        retryable: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Return a structured error payload with recovery hints.

        Delegates to :func:`common.errors.build_error_response` for the actual
        payload construction.

        **Backward compatible**: existing callers that pass a human-readable
        message as the first positional argument (with an optional ``code=``
        keyword) continue to work.  The method detects whether the first arg
        is a known error code or a legacy message string.

        Args:
            error_code_or_message: Either a known error code string **or**
                a legacy human-readable message string.  When a known error
                code is given the taxonomy message is used; otherwise the
                value is treated as the display message.
            details: Extra context appended to the taxonomy message.
            message: Explicit message override (takes priority over both the
                taxonomy message and the legacy first-arg message).
            code: Explicit error code override (takes priority over the
                first-arg code detection).
            retryable: Override for the retryable flag.
        """
        # Handlers call this from their ``except LLMPredictionError`` blocks with
        # a canned message; a refusal must instead say the model declined.
        handling = sys.exc_info()[1]
        if isinstance(handling, ModelRefusal):
            message, code, retryable = handling.user_message(), ErrorCode.MODEL_REFUSAL.value, False

        # Detect whether first arg is a known error code or a legacy message
        first_arg = error_code_or_message
        is_known_code = first_arg in _ERROR_RECOVERY

        if code is not None:
            effective_code = code
            legacy_message = first_arg if not is_known_code else None
        elif is_known_code:
            effective_code = first_arg
            legacy_message = None
        else:
            effective_code = "generation_error"
            legacy_message = first_arg

        # Resolve the ErrorCode enum value (fall back to UNKNOWN for
        # unrecognised strings so the enum constructor never raises).
        try:
            error_code_enum = ErrorCode(effective_code)
        except ValueError:
            error_code_enum = ErrorCode.UNKNOWN

        # Priority: explicit message= > legacy positional message > empty
        # (build_error_response will fill from the taxonomy if empty)
        if message is not None:
            effective_message = message
        elif legacy_message is not None:
            effective_message = legacy_message
        else:
            effective_message = ""

        payload = build_error_response(
            error_code_enum,
            effective_message,
            diagram_type=self.get_diagram_type(),
            details=details,
            retryable=retryable,
        )
        # Keep legacy key for backward compat
        payload["error_code"] = effective_code
        return payload

    # ------------------------------------------------------------------
    # Friendly modification message helpers
    # ------------------------------------------------------------------

    _ACTION_LABELS = {
        'modify_class': 'Updated',
        'add_attribute': 'Added attribute to',
        'modify_attribute': 'Updated attribute in',
        'remove_attribute': 'Removed attribute from',
        'add_method': 'Added method to',
        'modify_method': 'Updated method in',
        'remove_method': 'Removed method from',
        'add_relationship': 'Added relationship to',
        'modify_relationship': 'Updated relationship in',
        'remove_relationship': 'Removed relationship from',
        'remove_element': 'Removed',
        'add_class': 'Added',
        'rename': 'Renamed',
        'modify_state': 'Updated',
        'add_state': 'Added',
        'remove_state': 'Removed',
        'add_transition': 'Added transition to',
        'modify_transition': 'Updated transition in',
        'remove_transition': 'Removed transition from',
        'modify_intent': 'Updated',
        'add_intent': 'Added',
        'add_rag_element': 'Added knowledge base',
        'add_state_body': 'Added reply to',
        'add_intent_training_phrase': 'Added training phrase to',
        'modify_object': 'Updated',
        'add_object': 'Added',
        'add_link': 'Added link to',
        'add_ocl_constraint': 'Added OCL constraint on',
        'add_task': 'Added',
        'add_gateway': 'Added',
        'add_event': 'Added',
        'add_flow': 'Added flow to',
        'modify_node': 'Updated',
        'remove_flow': 'Removed flow from',
    }

    # Actions on a member (attribute / method) of an element: verb, member kind
    # and preposition, so the reply names both ("Updated attribute **aliases**
    # in **Brand**."). ``remove_element`` on a member is resolved from the target.
    _MEMBER_ACTIONS = {
        'add_attribute': ('Added', 'attribute', 'to'),
        'modify_attribute': ('Updated', 'attribute', 'in'),
        'remove_attribute': ('Removed', 'attribute', 'from'),
        'add_method': ('Added', 'method', 'to'),
        'modify_method': ('Updated', 'method', 'in'),
        'remove_method': ('Removed', 'method', 'from'),
        'modify_attribute_value': ('Updated', 'attribute', 'on'),  # User Profile
    }
    # Target keys naming the element that owns the member, first match wins. A
    # User Profile target can also carry the class of its profile box, so its
    # profile name comes first.
    _MEMBER_OWNER_KEYS = ('profileName', 'className', 'objectName')

    @staticmethod
    def _sanitize_target_name(name: str) -> str:
        """Strip JSON artifacts the LLM may leak into names."""
        import re
        if not isinstance(name, str):
            return 'element'
        # Remove JSON punctuation like },. or { and stray quotes
        cleaned = re.sub(r"[{}\[\],;'\"]+", '', name).strip()
        return cleaned or 'element'

    @classmethod
    def _friendly_mod_message(cls, action: str, target_name: str) -> str:
        """Turn a raw action + target into a user-friendly message."""
        target_name = cls._sanitize_target_name(target_name)
        label = cls._ACTION_LABELS.get(action)
        if label:
            return f"{label} **{target_name}**."
        # Fallback: humanize the action string
        human = action.replace('_', ' ').capitalize()
        return f"{human} **{target_name}**."

    @staticmethod
    def _clean_member_name(raw: Optional[str]) -> str:
        """A displayed member reduced to its bare name; types whose members
        carry a type or parameters ("email: str") override this."""
        return (raw or "").strip()

    @classmethod
    def _member_name(cls, value: Any, known: Optional[FrozenSet[str]] = frozenset()) -> Optional[str]:
        """The bare member name in *value* when a reply may quote it, else
        ``None``. The model sometimes writes prose, garbled tokens or the prompt
        itself into a member-name field, so a name is quoted only when it is an
        identifier or a member of the model (*known*: lowercased bare names).
        ``known=None``: the handler keeps no member index, quote it as written."""
        if not isinstance(value, str) or not value.strip():
            return None
        value = cls._sanitize_target_name(value)
        if known is None:
            return value
        bare = cls._clean_member_name(value)
        return bare if bare.isidentifier() or bare.lower() in known else None

    def _known_member_names(self, elements: Optional[Dict[str, Any]]) -> Optional[FrozenSet[str]]:
        """Lowercased bare names of the members in *elements*, which a reply may
        quote even when they are not identifiers ("first-name" is what a
        validation repair renames), or ``None`` when the handler keeps no such
        index (its replies quote member names as written)."""
        return None

    @classmethod
    def _describe_member_change(
        cls, action: str, target: dict, mod: Optional[dict] = None, known: Optional[FrozenSet[str]] = None,
    ) -> Optional[str]:
        """The reply for a change to an attribute or method, naming the member
        and its owner (``"Updated attribute **aliases** in **Brand**."``), or
        ``None`` when *action* is not a member change or has no owner."""
        owner = next((target.get(k) for k in cls._MEMBER_OWNER_KEYS if target.get(k)), None)
        changes = (mod or {}).get('changes') if isinstance(mod, dict) else None
        changes = changes if isinstance(changes, dict) else {}
        if action == 'remove_element':
            kind = 'attribute' if target.get('attributeName') else 'method' if target.get('methodName') else None
            if kind is None:
                return None
            verb, prep = 'Removed', 'from'
        elif action in cls._MEMBER_ACTIONS:
            verb, kind, prep = cls._MEMBER_ACTIONS[action]
        else:
            return None
        target_member = cls._member_name(target.get(f'{kind}Name'), known)
        named = cls._member_name(changes.get('name'), known)
        new_name = None
        # An add names its new member in changes.name; target.<kind>Name names
        # an existing one and is null for an add.
        if action.startswith('add_'):
            member = named or target_member
        elif not target.get(f'{kind}Name') and named and known and named.lower() in known:
            # No target name: the editor finds the member by changes.name.
            member = named
        else:
            member = target_member
            # A rename quotes the name the editor sets, even one that is not an identifier.
            raw = changes.get('name')
            if isinstance(raw, str) and raw.strip() and '\n' not in raw and len(raw) <= _MAX_QUOTED_NAME:
                new_name = cls._sanitize_target_name(raw)
        if not owner:
            return None
        owner = cls._sanitize_target_name(owner)
        if not member:
            # Never fall back to the owner's name: "Removed **Person**." reads
            # as the class being removed.
            return f"{verb} {'an' if kind == 'attribute' else 'a'} {kind} {prep} **{owner}**."
        if action.startswith('modify_') and new_name and new_name != member:
            return f"Renamed {kind} **{member}** to **{new_name}** in **{owner}**."
        return f"{verb} {kind} **{member}** {prep} **{owner}**."

    def _describe_modification(
        self, action: str, target: dict, mod: Optional[dict] = None, elements: Optional[Dict[str, Any]] = None,
    ) -> str:
        """The reply sentence for one modification."""
        member_change = self._describe_member_change(action, target, mod, self._known_member_names(elements))
        if member_change:
            return member_change
        name = self._build_mod_target_name(action, target, mod, elements=elements)
        return self._friendly_mod_message(action, name)

    def _build_mod_target_name(
        self, action: str, target: dict, mod: dict = None, elements: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Name the element a modification targets, for the reply message.

        A change to a named attribute or method is described in full by
        :meth:`_describe_member_change` before this is consulted.

        Subclasses may override to extend with diagram-specific resolution
        (e.g. BPMN flow endpoint lookup). The full ``mod`` dict is passed so
        overrides can inspect ``changes`` without needing a separate hook.
        ``elements`` is the current model's element map for THIS request; it
        is passed explicitly (never cached on the handler, which is a
        singleton shared by every session).
        """
        class_name = (
            target.get('className') or target.get('stateName')
            or target.get('objectName') or target.get('nodeName')
            or target.get('elementName')  # Component / Deployment diagram
        )
        # Resolve elementId → name via the request's element map when elementName is absent
        if not class_name and target.get('elementId'):
            eid = target['elementId']
            el = (elements or {}).get(eid)
            class_name = (el.get('name') if isinstance(el, dict) else None) or eid

        attr_name = self._member_name(target.get('attributeName'))
        method_name = self._member_name(target.get('methodName'))
        rel_source = target.get('sourceClass')
        rel_target = target.get('targetClass')

        # Relationship target
        if rel_source and rel_target:
            return f"{rel_source} → {rel_target}"

        # Agent transition endpoints (source → target state)
        src_state = target.get('sourceStateName')
        tgt_state = target.get('targetStateName')
        if src_state and tgt_state:
            return f"{src_state} → {tgt_state}"
        if src_state or tgt_state:
            return src_state or tgt_state

        # Agent intent / RAG names, then a generic changes.name fallback, before
        # giving up on the literal 'element'.
        intent_name = target.get('intentName')
        rag_name = target.get('name')
        changes = (mod or {}).get('changes') if isinstance(mod, dict) else None
        changes_name = changes.get('name') if isinstance(changes, dict) else None

        return (class_name or attr_name or method_name or intent_name
                or rag_name or changes_name or 'element')

    def _friendly_batch_message(self, mods: list, elements: Optional[Dict[str, Any]] = None) -> str:
        """Produce a friendly summary for a batch of modifications."""
        parts = []
        for m in mods:
            act = m.get('action', 'modification')
            t = m.get('target', {})
            parts.append(self._describe_modification(act, t, m, elements=elements))
        if len(parts) == 1:
            return parts[0]
        return f"Applied {len(parts)} changes:\n" + "\n".join(f"- {p}" for p in parts)

    #: Reply when the LLM call of ``generate_modification`` fails, and its ``errorCode``.
    _MODIFY_FAILURE_MESSAGE: str = "I couldn't process that modification. Please try again or rephrase your request."
    _MODIFY_FAILURE_CODE: Optional[str] = None

    def generate_modification(
        self, user_request: str, current_model: Optional[Dict[str, Any]] = None, **kwargs,
    ) -> Dict[str, Any]:
        """Modify the current diagram (template method around ``_build_modification``)."""
        tag = self.get_diagram_type()
        logger.info(f"[{tag}] generate_modification called with: {user_request[:120]!r}")
        prepared = self._prepare_modification(user_request, current_model, **kwargs)
        if isinstance(prepared, ReplyNow):
            return prepared.reply
        try:
            return self._build_modification(user_request, current_model, prepared=prepared, **kwargs)
        except LLMPredictionError as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_modification LLM FAILED: {exc}")
            return self._modification_failure_reply(exc, user_request, current_model, prepared=prepared, **kwargs)
        except Exception as exc:
            _raise_if_provider_fault(exc)
            logger.error(f"[{tag}] generate_modification FAILED: {exc}", exc_info=True)
            return self._modification_crash_reply(exc, user_request, current_model, prepared=prepared, **kwargs)

    def _prepare_modification(
        self, user_request: str, current_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Any:
        """Work before the LLM call; a crash here propagates. May return ``ReplyNow``."""
        return None

    def _build_modification(
        self, user_request: str, current_model: Optional[Dict[str, Any]], *, prepared: Any = None, **kwargs,
    ) -> Dict[str, Any]:
        """LLM → validate → ``modify_model`` envelope. The default is a
        placeholder for diagram types without modification support."""
        return {
            "action": Action.MODIFY_MODEL,
            "modification": {
                "action": "modify_element",
                "target": {"elementName": "unknown"},
                "changes": {"name": "modified"}
            },
            "diagramType": self.get_diagram_type(),
            "message": "Modification not implemented for this diagram type."
        }

    def _modification_failure_reply(
        self, exc: Exception, user_request: str, current_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self._error_response(self._MODIFY_FAILURE_MESSAGE, code=self._MODIFY_FAILURE_CODE)

    def _modification_crash_reply(
        self, exc: Exception, user_request: str, current_model: Optional[Dict[str, Any]], **kwargs,
    ) -> Dict[str, Any]:
        return self.generate_fallback_modification(user_request)

    def generate_fallback_modification(self, request: str) -> Dict[str, Any]:
        """Reply when ``_build_modification`` crashes; needed only while the
        handler keeps the default ``_modification_crash_reply``."""
        raise NotImplementedError(
            f"{type(self).__name__} implements neither generate_fallback_modification "
            "nor _modification_crash_reply"
        )

    def _keep_ops_without_changes(self, mods: list, elements: Optional[Dict[str, Any]]) -> list:
        """Of a reply whose ops all lack changes, those the handler resolves
        itself instead of having them dropped (none by default)."""
        return []

    # ------------------------------------------------------------------
    # Shared modification response handling
    # ------------------------------------------------------------------

    def _execute_modification(
        self,
        user_prompt: str,
        system_prompt: str,
        response_schema: Type[BaseModel],
        *,
        post_processor: Optional[Callable[[list], list]] = None,
        spec_processor: Optional[Callable[["BaseDiagramHandler", Dict[str, Any]], Dict[str, Any]]] = None,
        elements: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a structured modification LLM call and build the response spec.

        This is the shared implementation for all diagram handlers'
        ``generate_modification()`` success path.  Each handler builds its
        own prompts, wraps this call in its own try/except block, and
        optionally passes ``post_processor`` / ``spec_processor`` callbacks
        for handler-specific logic.

        Args:
            user_prompt: The full prompt including model context.
            system_prompt: System-level instructions (can be empty string).
            response_schema: Pydantic model for structured output.
            post_processor: Optional callable to clean up *mod_list* before
                wrapping (e.g., strip spurious rename-related relationship
                mods).  Signature: ``(mod_list) -> mod_list``.
            spec_processor: Optional callable to transform the wrapped
                *modification_spec* dict before validation (e.g., expand
                refactoring actions).
                Signature: ``(handler, spec) -> spec``.
            elements: The current model's element map, used to name elements
                referenced by id in the friendly reply message.

        Returns:
            Modification spec dict ready to send to the frontend.
        """
        # Modifications are small, schema-constrained, latency-sensitive
        # outputs → the SMALL generation tier (see model_config).
        parsed = self.predict_structured(
            user_prompt, response_schema, system_prompt=system_prompt,
            model=MODEL_GENERATION_SMALL,
        )

        # Element-not-found short-circuit (used by BPMN and compatible schemas).
        # When the LLM signals the target element doesn't exist, surface its
        # explanation as a plain text reply rather than attempting an empty update.
        if not getattr(parsed, 'elementFound', True):
            return assistant_message(getattr(parsed, 'message', 'The requested element was not found.'))

        mod_list = parsed.model_dump()["modifications"]

        # Handler-specific cleanup of the raw modification list
        if post_processor is not None:
            mod_list = post_processor(mod_list)

        # A modify_* op without changes has nothing to apply. Dropped after the
        # post-processor so a handler's own checks (e.g. a missing target) run first.
        unchanged = [
            m for m in mod_list
            if str(m.get("action", "")).startswith("modify_") and not isinstance(m.get("changes"), dict)
        ]
        # Only when no op has changes: a kept op would still be listed in a batch reply.
        resolved = (
            self._keep_ops_without_changes(unchanged, elements)
            if unchanged and len(unchanged) == len(mod_list) else []
        )
        no_changes = [
            {"index": i, "reason": f"{m.get('action')} has no changes"}
            for i, m in enumerate(mod_list)
            if any(m is u for u in unchanged) and not any(m is r for r in resolved)
        ]
        if no_changes:
            for skip in no_changes:
                logger.warning(
                    f"[{self.get_diagram_type()}] Skipping invalid modifications[{skip['index']}]: {skip['reason']}"
                )
            dropped = {skip["index"] for skip in no_changes}
            if len(dropped) == len(mod_list):
                # The generation-error code lets an editor repair request report it unchanged.
                return self._error_response(
                    "I couldn't turn that request into a concrete change to the diagram. "
                    "Could you say which element to change and how?",
                    code=ErrorCode.GENERATION_ERROR.value, retryable=False,
                )
            mod_list = [m for i, m in enumerate(mod_list) if i not in dropped]

        if len(mod_list) == 1:
            modification_spec: Dict[str, Any] = {
                "action": Action.MODIFY_MODEL, "modification": mod_list[0],
            }
        else:
            modification_spec = {
                "action": Action.MODIFY_MODEL, "modifications": mod_list,
            }

        # Handler-specific spec-level transformation (e.g. refactoring expansion)
        if spec_processor is not None:
            modification_spec = spec_processor(self, modification_spec)
            if modification_spec.get("action") == Action.ASSISTANT_MESSAGE:
                return modification_spec  # nothing left to apply

        self.validate_modification_spec(modification_spec)
        if no_changes:
            modification_spec['_skipped_modifications'] = (
                no_changes + modification_spec.get('_skipped_modifications', [])
            )

        modification_spec.setdefault('action', Action.MODIFY_MODEL)
        modification_spec.setdefault('diagramType', self.get_diagram_type())

        self._write_modification_message(modification_spec, elements)

        return modification_spec

    def _write_modification_message(
        self, modification_spec: Dict[str, Any], elements: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Describe the operations of *modification_spec* in its ``message``
        unless one is set, and note the operations skipped as invalid."""
        if 'message' not in modification_spec:
            if 'modifications' in modification_spec and isinstance(modification_spec['modifications'], list):
                modification_spec['message'] = self._friendly_batch_message(
                    modification_spec['modifications'], elements=elements,
                )
            elif 'modification' in modification_spec and isinstance(modification_spec['modification'], dict):
                mod = modification_spec['modification']
                act = mod.get('action', 'modification')
                target = mod.get('target', {})
                modification_spec['message'] = self._describe_modification(act, target, mod, elements=elements)

        # Surface partial-validation skips so the user knows something was
        # dropped (otherwise a 4-of-5 batch silently looks like a 4-of-4).
        skipped = modification_spec.get('_skipped_modifications')
        if skipped:
            existing = modification_spec.get('message') or ''
            note = (
                f"\n\nNote: I skipped {len(skipped)} part(s) I couldn't "
                f"parse — the rest were applied."
            )
            modification_spec['message'] = (existing + note).strip()

    # ------------------------------------------------------------------
    # Server-side reference guardrail (opt-in per handler)
    # ------------------------------------------------------------------
    # A handler opts in by declaring which actions reference existing
    # elements; ``_validate_mod_refs`` then drops every modification whose
    # reference resolves neither in the current model nor in an element
    # added / renamed earlier in the SAME batch, so a hallucinated name is
    # never applied to a substitute element.

    #: Target keys holding the element id / display name.
    _REF_ID_KEY = "elementId"
    _REF_NAME_KEY = "elementName"
    #: Actions whose ``target`` must name an existing element.
    _REF_TARGET_ACTIONS: frozenset = frozenset()
    #: Actions whose ``changes.source`` / ``changes.target`` must exist.
    _REF_ENDPOINT_ACTIONS: frozenset = frozenset()
    #: Add actions → element type they create (registered in the batch preview).
    _REF_ADD_ACTIONS: Dict[str, str] = {}
    #: Actions that rename (``changes.name``) / remove the target element.
    _REF_RENAME_ACTIONS: frozenset = frozenset()
    _REF_REMOVE_ACTIONS: frozenset = frozenset()
    #: Element types a NAME lookup may match (None = any element).
    _REF_NAMED_TYPES: Optional[frozenset] = None

    def _resolve_element_ref(self, ref: Optional[str], elements: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Look up an element by id (exact key), then by name (case-insensitive)."""
        if not ref or not isinstance(elements, dict):
            return None
        el = elements.get(ref)
        if isinstance(el, dict):
            return el
        lower = ref.strip().lower()
        for el in elements.values():
            if not isinstance(el, dict):
                continue
            if self._REF_NAMED_TYPES is not None and el.get("type") not in self._REF_NAMED_TYPES:
                continue
            if (el.get("name") or "").strip().lower() == lower:
                return el
        return None

    def _mod_target_ref(self, mod: Dict[str, Any]) -> Optional[str]:
        target = mod.get("target") or {}
        return target.get(self._REF_ID_KEY) or target.get(self._REF_NAME_KEY)

    def _ref_exists(self, mod: Dict[str, Any], elements: Dict[str, Any]) -> bool:
        """True when every element reference in *mod* resolves in *elements*."""
        action = mod.get("action", "")
        if action in self._REF_TARGET_ACTIONS:
            ref = self._mod_target_ref(mod)
            return ref is None or self._resolve_element_ref(ref, elements) is not None
        if action in self._REF_ENDPOINT_ACTIONS:
            changes = mod.get("changes") or {}
            return all(
                ref is None or self._resolve_element_ref(ref, elements) is not None
                for ref in (changes.get("source"), changes.get("target"))
            )
        return True

    def _preview_added_element(self, mod: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The element an add action creates, as later batch entries will see it."""
        element_type = self._REF_ADD_ACTIONS.get(mod.get("action", ""))
        if element_type is None:
            return None
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        name = target.get(self._REF_NAME_KEY) or changes.get("name")
        if not name:
            return None
        return {"type": element_type, "name": name}

    def _apply_preview_mod(self, mod: Dict[str, Any], elements: Dict[str, Any]) -> Dict[str, Any]:
        """Return the element map as it looks AFTER *mod* is applied.

        Lets later modifications in the same batch reference elements added or
        renamed earlier in the response, while references to elements that
        never existed are still rejected.
        """
        preview = dict(elements)
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}

        added = self._preview_added_element(mod)
        if added is not None:
            for alias in (target.get(self._REF_ID_KEY), target.get(self._REF_NAME_KEY), changes.get("name")):
                if alias:
                    preview[alias] = added
            return preview

        action = mod.get("action", "")
        if action not in self._REF_RENAME_ACTIONS and action not in self._REF_REMOVE_ACTIONS:
            return preview
        element = self._resolve_element_ref(self._mod_target_ref(mod), preview)
        if element is None:
            return preview
        keys = [key for key, candidate in preview.items() if candidate is element]
        if action in self._REF_REMOVE_ACTIONS:
            for key in keys:
                del preview[key]
            return preview
        new_name = changes.get("name")
        if new_name and new_name != element.get("name"):
            updated = {**element, "name": new_name}
            for key in keys:
                preview[key] = updated
            preview.setdefault(new_name, updated)
        return preview

    def _validate_mod_refs(self, result: Dict[str, Any], elements: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Drop modifications whose element refs cannot be resolved.

        *elements* is the current model's element map for this request. Refs
        resolve against it plus the elements earlier modifications in the same
        batch add or rename. If every modification is dropped, the result
        becomes an ``assistant_message`` so the user gets an explanation
        instead of a silent no-op.
        """
        if not elements or result.get("action") != Action.MODIFY_MODEL:
            return result
        tag = self.get_diagram_type()

        if "modifications" in result:
            mods = result["modifications"]
            preview = dict(elements)
            valid = []
            for mod in mods:
                if self._ref_exists(mod, preview):
                    valid.append(mod)
                    preview = self._apply_preview_mod(mod, preview)
            dropped = len(mods) - len(valid)
            if dropped:
                logger.info(f"[{tag}] Dropped {dropped} modification(s) with unresolved element ref(s)")
            if not valid:
                return assistant_message(
                    "I couldn't find the element(s) you described in the current diagram. "
                    "Please check the names and try again.",
                )
            result = dict(result)
            result["modifications"] = valid
            if dropped:
                result["message"] = self._friendly_batch_message(valid, elements=elements)
            return result

        if "modification" in result and not self._ref_exists(result["modification"], elements):
            logger.info(f"[{tag}] Dropped modification with unresolved element ref")
            return assistant_message(
                "I couldn't find that element in the current diagram. "
                "Please check the name and try again.",
            )
        return result

    # ------------------------------------------------------------------
    # Layout helpers – deterministic positioning after LLM generation
    # ------------------------------------------------------------------

    def apply_single_layout(
        self, spec: Dict[str, Any], existing_model: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply the deterministic layout engine to a single-element spec."""
        return apply_layout(spec, self.get_diagram_type(), mode="single",
                            existing_model=existing_model)

    def apply_system_layout(
        self, system_spec: Dict[str, Any], existing_model: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply the deterministic layout engine to a complete-system spec."""
        return apply_layout(system_spec, self.get_diagram_type(), mode="system",
                            existing_model=existing_model)

    # ------------------------------------------------------------------
    # LLM call with retry
    # ------------------------------------------------------------------

    def _predict_raw(
        self, prompt: str, model: Optional[str] = None, *, max_tokens: Optional[int] = None,
        images: Sequence[str] = (), system: Optional[str] = None, json_mode: bool = False,
    ) -> str:
        """Single free-text (or JSON-mode) LLM call honoring a per-call model
        override (see ``model_config``) on the user's key when one is active.
        ``images`` (data URLs) go with the prompt; ``system`` is a static prefix."""
        return self.llm_provider.complete(
            prompt, model=model, temperature=LLM_TEMPERATURE, max_tokens=max_tokens,
            images=images, system=system, json_mode=json_mode,
        )

    # NOTE: This adds an extra LLM round-trip (2–4s latency).
    def predict_with_retry(
        self, prompt: str, max_retries: int = 1, *, model: Optional[str] = None,
        max_tokens: Optional[int] = None, images: Sequence[str] = (), system: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        """Call the LLM with automatic retry and jittered exponential backoff.

        Rate-limit handling is delegated to OpenAI's API (429 responses)
        and the retry loop below — no local semaphore is used.

        Retry improvements:
        - Jitter added to backoff delays to prevent thundering-herd retries.

        Args:
            prompt: Full prompt to send.
            max_retries: Number of additional attempts after the first (default 1).
            model: Optional per-call model override (see ``model_config``).
            images: Optional image data URLs sent with the prompt.
            system: Optional static instruction prefix (cached on an Anthropic key).
            json_mode: Ask for a JSON object; a reply cut off at the token cap
                raises ``OutputTruncated``.

        Returns:
            Non-empty string response.

        Raises:
            LLMPredictionError: If all attempts return empty or fail.
        """
        last_error: Optional[Exception] = None
        last_error_type: str = "unknown"
        total_attempts = 1 + max_retries
        for attempt in range(total_attempts):
            # Jittered exponential backoff before retries (0s, ~2-3s, ~4-5s, …)
            if attempt > 0:
                base_delay = 2 ** attempt
                jitter = random.uniform(0, 1)
                backoff = base_delay + jitter
                logger.info(
                    f"[{self.get_diagram_type()}] Retrying in {backoff:.1f}s "
                    f"(attempt {attempt + 1}/{total_attempts}, "
                    f"last_error_type={last_error_type})"
                )
                time.sleep(backoff)

            effective_prompt = prompt

            try:
                logger.info(
                    f"[{self.get_diagram_type()}] LLM call started "
                    f"(attempt {attempt + 1}/{total_attempts}, "
                    f"prompt_len={len(effective_prompt)})"
                )
                response = self._predict_raw(
                    effective_prompt, model=model, max_tokens=max_tokens, images=images,
                    system=system, json_mode=json_mode,
                )

                if response and response.strip():
                    return response
                last_error = LLMPredictionError("LLM returned empty response")
                last_error_type = "llm_failure"
                logger.warning(
                    f"[{self.get_diagram_type()}] Empty LLM response "
                    f"(attempt {attempt + 1}/{total_attempts})"
                )
            except LLMPredictionError:
                raise
            except json.JSONDecodeError as exc:
                last_error = LLMPredictionError(f"JSON parse error: {exc}")
                last_error_type = "parse_error"
                logger.warning(
                    f"[{self.get_diagram_type()}] JSON parse error "
                    f"(attempt {attempt + 1}/{total_attempts}): {exc}"
                )
            except Exception as exc:
                exc_name = type(exc).__name__
                exc_str = str(exc).lower()
                # Rate-limit: don't retry, tell the user to wait
                if "RateLimitError" in exc_name or "429" in exc_str or "rate limit" in exc_str:
                    raise LLMPredictionError(
                        f"API rate limit reached. Please wait a moment and try again. ({exc})"
                    ) from exc
                if non_recoverable_cause(exc) is not None:
                    raise LLMPredictionError(f"LLM call failed (non-retryable): {exc}") from exc
                if is_transient(exc):
                    raise LLMPredictionError(f"LLM call failed after the client's retries: {exc}") from exc
                last_error = LLMPredictionError(str(exc))
                last_error_type = "llm_failure"
                logger.warning(
                    f"[{self.get_diagram_type()}] LLM call failed "
                    f"(attempt {attempt + 1}/{total_attempts}): {exc}"
                )
        raise last_error or LLMPredictionError("LLM prediction failed after all retries")

    # ------------------------------------------------------------------
    # Structured output via OpenAI .parse() — eliminates JSON repair
    # ------------------------------------------------------------------

    # Schema names that produce small outputs (single element or modification).
    # These get a lower max_completion_tokens to speed up the API call.
    _SMALL_OUTPUT_SCHEMAS = {
        "SingleClassSpec", "SingleObjectSpec", "SingleStateSpec",
        "SingleGUIElementSpec", "SingleQuantumGateSpec", "AgentSingleElementSpec",
        "ObjectModificationResponse",
        "StateMachineModificationResponse", "GUIModificationSpec",
        "QuantumModificationSpec", "AgentModificationResponse",
        "BPMNModificationResponse",
        "UserProfileModificationResponse",
        "ComponentModificationResponse",
        "DeploymentModificationResponse",
    }
    _SMALL_OUTPUT_MAX_TOKENS = LLM_MAX_TOKENS_SMALL
    _LARGE_OUTPUT_MAX_TOKENS = LLM_MAX_TOKENS_LARGE

    def _structured_max_tokens(self, response_schema: Type[BaseModel]) -> int:
        """Completion budget for a structured call, chosen per schema.

        Handlers whose outputs exceed the shared LARGE tier (e.g. multi-page
        GUI authoring) override this for their schemas.
        """
        if response_schema.__name__ in self._SMALL_OUTPUT_SCHEMAS:
            return self._SMALL_OUTPUT_MAX_TOKENS
        return self._LARGE_OUTPUT_MAX_TOKENS

    def predict_structured(
        self,
        prompt: str,
        response_schema: Type[BaseModel],
        *,
        max_retries: int = 1,
        system_prompt: str = "",
        temperature: float = LLM_TEMPERATURE,
        model: Optional[str] = None,
        images: Sequence[str] = (),
        max_tokens: Optional[int] = None,
    ) -> BaseModel:
        """Call the LLM with OpenAI Structured Outputs, returning a validated Pydantic model.

        Uses ``client.beta.chat.completions.parse()`` which guarantees the
        response conforms to the Pydantic schema — no manual JSON cleaning,
        repair loops, or regex extraction needed.

        Falls back to ``predict_with_retry`` + manual parsing if the OpenAI
        client doesn't support ``.parse()`` (older SDK versions).

        Args:
            prompt: The user/request prompt.
            response_schema: Pydantic model class defining the expected output.
            max_retries: Number of retry attempts (default 1).
            system_prompt: Optional system instruction prepended to messages.
            temperature: LLM temperature (default 0.2).
            model: Optional per-call model override (see ``model_config``);
                defaults to the handler's LLM instance model.
            images: Optional image data URLs sent with the prompt.
            max_tokens: Completion budget; defaults to the schema's
                (``_structured_max_tokens``).

        Returns:
            Validated Pydantic model instance.

        Raises:
            LLMPredictionError: If all attempts fail.
        """
        provider = self.llm_provider
        max_tokens = max_tokens or self._structured_max_tokens(response_schema)
        # A user's Anthropic / Mistral / custom key goes through provider.parse
        # (JSON mode, cached system prefix), which carries no images. Image
        # calls on such a key and server clients without ``.parse()`` take the
        # prompt-only fallback.
        if not provider.supports_structured_outputs() and (images or not byok_is_active()):
            logger.info(
                f"[{self.get_diagram_type()}] Structured outputs unavailable, "
                "falling back to predict_with_retry"
            )
            return self._structured_fallback(
                prompt, response_schema, system_prompt, max_retries, model=model,
                images=images, max_tokens=max_tokens,
            )
        effective_model = provider.model_for(model)[1]

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": openai_content(prompt, images)})

        last_error: Optional[Exception] = None
        total_attempts = 1 + max_retries
        truncated = False

        for attempt in range(total_attempts):
            if attempt > 0:
                backoff = 2 ** attempt + random.uniform(0, 1)
                logger.info(
                    f"[{self.get_diagram_type()}] Structured retry in {backoff:.1f}s "
                    f"(attempt {attempt + 1}/{total_attempts})"
                )
                time.sleep(backoff)

                # If previous attempt was truncated, use a modified messages
                # list with a conciseness instruction appended to the last
                # user message (without mutating the original list).
                if truncated:
                    logger.info(
                        f"[{self.get_diagram_type()}] Previous attempt was truncated — "
                        "appending conciseness instruction for retry"
                    )
                    messages = copy.deepcopy(messages)
                    for msg in reversed(messages):
                        if msg.get("role") == "user":
                            # With images the content is a part list, text first.
                            part, key = (msg["content"][0], "text") if images else (msg, "content")
                            part[key] += _CONCISE_RETRY_NOTE
                            break

            try:
                logger.info(
                    f"🤖 [{self.get_diagram_type()}] Structured LLM call started "
                    f"(attempt {attempt + 1}/{total_attempts}, "
                    f"schema={response_schema.__name__}, "
                    f"model={effective_model}, "
                    f"max_tokens={max_tokens})"
                )
                # Lengths stay at INFO; full content is DEBUG-only (or INFO
                # with LOG_PROMPTS=1) because prompts embed user data.
                for i, msg in enumerate(messages):
                    role = msg.get("role", "?")
                    content = content_text(msg.get("content", ""))
                    logger.debug(
                        f"📝 [{self.get_diagram_type()}] Prompt msg[{i}] role={role} "
                        f"len={len(content)} chars"
                    )
                    _log_content(
                        f"📝 [{self.get_diagram_type()}] Prompt msg[{i}] content:\n{content}"
                    )
                try:
                    parsed = provider.parse(
                        messages, response_schema, temperature=temperature,
                        max_tokens=max_tokens, model=model,
                    )
                except OutputTruncated as exc:
                    if truncated or attempt + 1 >= total_attempts:
                        raise LLMPredictionError(str(exc)) from exc
                    logger.warning(
                        f"⚠️ [{self.get_diagram_type()}] Response TRUNCATED "
                        f"(max_tokens={max_tokens}); retrying once with a concise instruction"
                    )
                    truncated = True
                    continue

                # Response content is DEBUG-only (LOG_PROMPTS=1 restores INFO)
                # — it contains the user's generated model data.
                _log_content(
                    f"📤 [{self.get_diagram_type()}] Parsed response: "
                    f"{parsed.model_dump_json()[:3000]}"
                )

                logger.info(
                    f"✅ [{self.get_diagram_type()}] Structured output success "
                    f"(schema={response_schema.__name__}, attempt={attempt + 1})"
                )
                return parsed

            except LLMPredictionError:
                raise
            except Exception as exc:
                # Non-retryable errors: bail immediately instead of wasting retries
                exc_name = type(exc).__name__
                if (
                    "BadRequestError" in exc_name or "AuthenticationError" in exc_name or "RateLimitError" in exc_name
                    or "429" in str(exc) or non_recoverable_cause(exc) is not None
                ):
                    raise LLMPredictionError(f"Structured parse failed (non-retryable): {exc}") from exc
                if is_transient(exc):
                    raise LLMPredictionError(f"Structured parse failed after the client's retries: {exc}") from exc
                last_error = LLMPredictionError(f"Structured parse failed: {exc}")
                logger.warning(
                    f"[{self.get_diagram_type()}] Structured parse attempt "
                    f"{attempt + 1}/{total_attempts} failed: {exc}"
                )

        raise last_error or LLMPredictionError("Structured prediction failed after all retries")

    def _structured_fallback(
        self,
        prompt: str,
        response_schema: Type[BaseModel],
        system_prompt: str,
        max_retries: int,
        model: Optional[str] = None,
        images: Sequence[str] = (),
        max_tokens: Optional[int] = None,
    ) -> BaseModel:
        """Fallback path when structured outputs API is unavailable.

        Uses predict_with_retry + JSON mode, then validates against the schema.
        """
        # Build the schema description for the prompt so the LLM knows the shape
        schema_desc = ""
        try:
            schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
            schema_desc = f"\n\nExpected JSON schema:\n{schema_json}\n"
        except Exception as exc:
            logger.debug(f"Could not serialize schema for prompt (best-effort): {exc}")

        # The rules and the schema are the static prefix, ahead of the request.
        system = (
            f"{system_prompt}{schema_desc}\n\nIMPORTANT: Return ONLY valid JSON matching "
            "this schema. No markdown, no explanation."
        ).strip()

        def _predict(request: str) -> str:
            return self.predict_with_retry(
                request, max_retries=max_retries, model=model, images=images, max_tokens=max_tokens,
                system=system, json_mode=True,
            )

        try:
            response = _predict(prompt)
        except OutputTruncated:
            logger.warning(
                f"⚠️ [{self.get_diagram_type()}] JSON response TRUNCATED; "
                "retrying once with a concise instruction"
            )
            response = _predict(prompt + _CONCISE_RETRY_NOTE)
        json_text = self.clean_json_response(response)

        try:
            parsed = validate_llm_json(response_schema, json_text)
        except Exception as exc:
            raise LLMPredictionError(
                f"Failed to validate LLM response against "
                f"{response_schema.__name__}: {exc}"
            )

        return parsed

    # Threshold: requests shorter than this are "simple" and skip the
    # reasoning pass, saving one full LLM round-trip (~1-3 s).
    _TWO_PASS_MIN_LENGTH = 250

    def predict_two_pass_structured(
        self,
        user_request: str,
        system_prompt: str,
        reasoning_prompt: str,
        response_schema: Type[BaseModel],
        *,
        temperature: float = 0.2,
        raw_request: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_model: Optional[str] = None,
        images: Sequence[str] = (),
        max_tokens: Optional[int] = None,
    ) -> BaseModel:
        """Two-pass generation with structured output for pass 2.

        Pass 1 (reasoning): Free-text design analysis via ``predict_with_retry``
        (handles retry and caching internally).
        Pass 2 (structured): Converts reasoning into a validated Pydantic model
        via ``predict_structured``, guaranteeing schema conformance.

        For short / simple requests (< _TWO_PASS_MIN_LENGTH chars) the
        reasoning pass is skipped and a single structured call is made
        directly — the LLM can handle simple systems without a chain-of-
        thought preamble.

        Falls back to single-pass structured if reasoning fails.

        Args:
            user_request: The (possibly context-enriched) request, including
                conversation history and the workspace context block.
            raw_request: The original user message *before* context
                enrichment. Used for the fast-path length check so that
                conversation history / workspace context never push a trivial
                request onto the expensive reasoning pass. Falls back to
                ``user_request`` when not provided.
            model: Optional per-call model override for the structured pass.
            reasoning_model: Optional per-call model override for the
                free-text reasoning pass (see ``model_config``).
            images: Optional image data URLs sent with both passes.
            max_tokens: Completion budget of the structured pass; defaults to
                the schema's (``_structured_max_tokens``).
        """
        # Fast path: simple requests don't need a reasoning pass.
        # Judge "simple" by the raw user message length when the caller
        # provides it — the enriched ``user_request`` includes conversation
        # history and workspace context, which would inflate the check.
        simple_check = (raw_request or user_request).strip()
        if len(simple_check) < self._TWO_PASS_MIN_LENGTH:
            logger.info(
                f"⚡ [{self.get_diagram_type()}] Simple request ({len(simple_check)} chars) "
                "— skipping reasoning pass, using single-pass structured"
            )
            return self.predict_structured(
                f"User Request: {user_request}",
                response_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                model=model,
                images=images,
                max_tokens=max_tokens,
            )

        # Pass 1: Design reasoning (free-text)
        logger.info(f"🧠 [{self.get_diagram_type()}] Two-pass structured: reasoning pass")
        try:
            reasoning = self.predict_with_retry(
                reasoning_prompt, max_retries=1, model=reasoning_model, images=images,
            )
        except ModelRefusal:
            raise  # the single-pass fallback would only be declined again
        except Exception as exc:
            if non_recoverable_cause(exc) is not None or _after_transport_retries(exc):
                raise  # the single-pass call would fail the same way
            logger.warning(
                f"[{self.get_diagram_type()}] Reasoning pass failed ({exc}), "
                "falling back to single-pass structured"
            )
            return self.predict_structured(
                f"User Request: {user_request}",
                response_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                model=model,
                images=images,
                max_tokens=max_tokens,
            )

        if not reasoning or not reasoning.strip():
            logger.warning(f"[{self.get_diagram_type()}] Reasoning pass empty, falling back")
            return self.predict_structured(
                f"User Request: {user_request}",
                response_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                model=model,
                images=images,
                max_tokens=max_tokens,
            )

        logger.info(
            f"🧠 [{self.get_diagram_type()}] Two-pass structured: reasoning complete "
            f"({len(reasoning)} chars), starting structured pass"
        )

        # Pass 2: Structured output using the reasoning as context.
        # The enriched ``user_request`` (conversation history + workspace
        # context block) is embedded here — and only here — so the structured
        # pass sees the workspace state exactly once. The reasoning pass works
        # from the raw request (callers build ``reasoning_prompt`` from
        # ``raw_request`` when available), avoiding sending the full enriched
        # context twice.
        structured_prompt = (
            f"Design analysis (use this as your guide):\n{reasoning}\n\n"
            f"User Request: {user_request}\n\n"
            "Convert the design analysis above into the exact JSON format specified."
        )

        return self.predict_structured(
            structured_prompt,
            response_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            model=model,
            images=images,
            max_tokens=max_tokens,
        )

    # ------------------------------------------------------------------
    # JSON / text utilities
    # ------------------------------------------------------------------

    def clean_json_response(self, response: str) -> str:
        """Clean JSON response from LLM — strip markdown fences, leading prose, etc."""
        text = response.strip()
        # Remove markdown code fences
        if text.startswith('```json'):
            text = text[7:]
        elif text.startswith('```'):
            text = text[3:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()
        # Skip any leading prose to find the JSON object/array
        for i, ch in enumerate(text):
            if ch in ('{', '['):
                return text[i:].strip()
        # No JSON opener found — return text as-is and let the caller handle it
        return text

    def generate_uuid(self) -> str:
        """Generate a unique UUID"""
        return str(uuid.uuid4())

    def parse_json_safely(self, json_text: str) -> Optional[Dict[str, Any]]:
        """Parse JSON with error handling"""
        try:
            result = loads_tolerant(json_text)
            logger.debug(f"[BaseHandler] JSON parsed successfully, keys: {list(result.keys()) if isinstance(result, dict) else type(result).__name__}")
            return result
        except json.JSONDecodeError as e:
            logger.error(f"❌ [BaseHandler] JSON parse failed: {e}. Text (first 300 chars): {json_text[:300]!r}")
            return None

    def parse_and_validate(
        self,
        raw_response: str,
        required_keys: Dict[str, type],
        optional_keys: Optional[Dict[str, type]] = None,
        label: str = "LLM response",
    ) -> Dict[str, Any]:
        """Clean, parse, and validate an LLM response in one call.

        Returns the parsed dict on success.
        Raises ``ValueError`` with a descriptive message on failure.
        """
        json_text = self.clean_json_response(raw_response)
        spec = self.parse_json_safely(json_text)
        if spec is None:
            raise ValueError(f"Could not parse JSON from LLM response: {json_text[:200]}")

        errors = validate_spec(spec, required_keys, optional_keys, label=label)
        if errors:
            joined = "; ".join(errors)
            logger.warning(f"[{self.get_diagram_type()}] Schema validation failed: {joined}")
            raise ValueError(f"Schema validation failed: {joined}")

        return spec

    def validate_modification_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a modification response from the LLM.

        Supports both single ``modification`` (dict) and batch
        ``modifications`` (list of dicts).

        For a batch, partial failure is tolerated: invalid inner entries
        are dropped and recorded under ``spec["_skipped_modifications"]``
        as ``{"index": int, "reason": str}`` so the caller can surface
        them in the user-facing message. The valid entries proceed.
        Only when **every** inner entry is invalid does the call raise
        ``ValueError`` — at that point there is nothing to apply and the
        outer fallback path is the right place to land.

        For a single ``modification``, any error still raises immediately
        (there's nothing to keep).
        """
        # Batch path: "modifications" is a list of inner objects
        if 'modifications' in spec and isinstance(spec['modifications'], list):
            kept: List[Dict[str, Any]] = []
            skipped: List[Dict[str, Any]] = []
            for i, inner in enumerate(spec['modifications']):
                inner_errors = validate_spec(
                    inner, MODIFICATION_INNER_REQUIRED,
                    label=f"modifications[{i}]",
                )
                if inner_errors:
                    reason = "; ".join(inner_errors)
                    skipped.append({"index": i, "reason": reason})
                    logger.warning(
                        f"[{self.get_diagram_type()}] Skipping invalid "
                        f"modifications[{i}]: {reason}"
                    )
                else:
                    kept.append(inner)

            if not kept:
                # All entries invalid — keep historical behaviour.
                joined = " | ".join(s["reason"] for s in skipped)
                raise ValueError(
                    f"All {len(skipped)} modification entries were invalid: {joined}"
                )

            spec['modifications'] = kept
            if skipped:
                spec['_skipped_modifications'] = skipped
            return spec

        # Single path: "modification" is a dict
        errors = validate_spec(spec, MODIFICATION_REQUIRED, label="modification")
        if errors:
            raise ValueError("; ".join(errors))

        inner = spec["modification"]
        inner_errors = validate_spec(inner, MODIFICATION_INNER_REQUIRED, label="modification.inner")
        if inner_errors:
            raise ValueError("; ".join(inner_errors))

        return spec

    def extract_name_from_request(self, request: str, default: str = "New") -> str:
        """Extract a name from user request"""
        words = request.split()
        for i, word in enumerate(words):
            if word.lower() in ['create', 'add', 'make', 'new', 'generate']:
                if i + 1 < len(words):
                    next_word = words[i + 1]
                    if next_word.lower() not in ['a', 'an', 'the', 'class', 'object', 'state', 'agent']:
                        if i + 2 < len(words):
                            return words[i + 2].capitalize()
                        return next_word.capitalize()
        return default

    # ------------------------------------------------------------------
    # Two-pass generation (design reasoning → structured JSON)
    # ------------------------------------------------------------------

    def predict_two_pass(
        self,
        user_request: str,
        system_prompt: str,
        reasoning_prompt: str,
        *,
        model: Optional[str] = None,
        reasoning_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Two-pass LLM generation: first reason about the design, then generate JSON.

        Pass 1 (reasoning): The LLM thinks step-by-step about what the domain
        needs — which entities, attributes, and relationships make sense.
        This pass uses free-text output (no JSON mode).

        Pass 2 (structured): The LLM converts the reasoning into the target
        JSON schema.  The reasoning from pass 1 is included as context.

        ``model`` / ``reasoning_model`` are optional per-call overrides for
        the JSON and reasoning passes respectively (see ``model_config``).

        Returns the raw JSON string from pass 2.
        """
        # Pass 1: Design reasoning (free-text) — delegates to predict_with_retry
        # which handles retry and backoff internally.
        logger.info(f"[{self.get_diagram_type()}] Two-pass: starting reasoning pass")
        try:
            reasoning = self.predict_with_retry(
                reasoning_prompt, max_retries=1, model=reasoning_model,
            )
        except ModelRefusal:
            raise  # the single-pass fallback would only be declined again
        except Exception as exc:
            if non_recoverable_cause(exc) is not None or _after_transport_retries(exc):
                raise  # the single-pass call would fail the same way
            logger.warning(
                f"[{self.get_diagram_type()}] Reasoning pass failed ({exc}), "
                "falling back to single-pass"
            )
            return self.predict_with_retry(
                f"{system_prompt}\n\nUser Request: {user_request}",
                model=model, max_tokens=max_tokens,
            )

        if not reasoning or not reasoning.strip():
            logger.warning(f"[{self.get_diagram_type()}] Reasoning pass returned empty, falling back")
            return self.predict_with_retry(
                f"{system_prompt}\n\nUser Request: {user_request}",
                model=model, max_tokens=max_tokens,
            )

        logger.info(
            f"[{self.get_diagram_type()}] Two-pass: reasoning complete "
            f"({len(reasoning)} chars), starting JSON pass"
        )

        # Pass 2: Structured JSON generation using the reasoning as context
        structured_prompt = (
            f"{system_prompt}\n\n"
            f"Design analysis (use this as your guide):\n{reasoning}\n\n"
            f"User Request: {user_request}\n\n"
            "Now convert the design analysis above into the exact JSON format specified. "
            "Return ONLY the JSON, no explanations."
        )

        return self.predict_with_retry(structured_prompt, model=model, max_tokens=max_tokens)

    # ------------------------------------------------------------------
    # Error recovery: JSON repair
    # ------------------------------------------------------------------

    def self_correct(
        self,
        original_response: str,
        validation_errors: List[str],
        system_prompt: str,
        user_request: str,
    ) -> Optional[str]:
        """Self-correcting error recovery: show the LLM its validation errors
        and ask it to fix them.

        This is called when a generated spec passes JSON parsing but fails
        schema or domain validation.  Instead of falling back to a static
        template, the LLM gets a second chance with explicit feedback about
        what went wrong.

        Returns the corrected JSON string, or ``None`` if correction fails.
        """
        error_list = "\n".join(f"- {e}" for e in validation_errors[:10])
        correction_prompt = (
            f"{system_prompt}\n\n"
            f"Your previous response had these validation errors:\n{error_list}\n\n"
            f"Original user request: {user_request}\n\n"
            f"Your previous (invalid) response:\n{original_response[:3000]}\n\n"
            "Fix ALL the validation errors listed above and return the corrected JSON. "
            "Return ONLY valid JSON, no explanations."
        )

        try:
            logger.info(
                f"[{self.get_diagram_type()}] Self-correcting: "
                f"{len(validation_errors)} error(s) to fix"
            )
            # Mechanical fix-up → cheapest tier (see model_config).
            corrected = self._predict_raw(correction_prompt, model=MODEL_CLASSIFIER)

            if corrected and corrected.strip():
                cleaned = self.clean_json_response(corrected)
                # Verify it parses
                json.loads(cleaned)
                logger.info(f"[{self.get_diagram_type()}] Self-correction succeeded")
                return cleaned
        except Exception as exc:
            logger.warning(f"[{self.get_diagram_type()}] Self-correction failed: {exc}")
        return None

    def parse_validate_or_correct(
        self,
        raw_response: str,
        required_keys: Dict[str, type],
        optional_keys: Optional[Dict[str, type]] = None,
        label: str = "LLM response",
        system_prompt: str = "",
        user_request: str = "",
    ) -> Dict[str, Any]:
        """Parse, validate, and self-correct if validation fails.

        This is the most resilient parsing pipeline:
        1. Clean + parse JSON
        2. Validate against schema
        3. If validation fails, try self-correction (LLM fixes its own errors)
        4. If that fails, try JSON repair
        5. If everything fails, raise ValueError

        Returns the validated dict.
        """
        json_text = self.clean_json_response(raw_response)
        spec = self.parse_json_safely(json_text)

        if spec is None:
            # Try repair first
            schema_hint = f"Required keys: {list(required_keys.keys())}"
            repaired = self.repair_json_response(json_text, schema_hint)
            if repaired:
                spec = self.parse_json_safely(repaired)
            if spec is None:
                raise ValueError(f"Could not parse JSON: {json_text[:200]}")

        errors = validate_spec(spec, required_keys, optional_keys, label=label)
        if not errors:
            return spec

        # Try self-correction
        if system_prompt and user_request:
            corrected_json = self.self_correct(
                raw_response, errors, system_prompt, user_request,
            )
            if corrected_json:
                corrected_spec = self.parse_json_safely(corrected_json)
                if corrected_spec is not None:
                    retry_errors = validate_spec(
                        corrected_spec, required_keys, optional_keys, label=label,
                    )
                    if not retry_errors:
                        return corrected_spec
                    logger.warning(
                        f"[{self.get_diagram_type()}] Self-corrected response still has errors: "
                        f"{retry_errors}"
                    )

        joined = "; ".join(errors)
        logger.warning(f"[{self.get_diagram_type()}] Schema validation failed: {joined}")
        raise ValueError(f"Schema validation failed: {joined}")

    def repair_json_response(self, malformed_json: str, schema_hint: str) -> Optional[str]:
        """Attempt to repair malformed JSON by sending it back to the LLM.

        This is a last-resort recovery step when ``parse_json_safely`` fails.
        The LLM receives the broken JSON and the expected schema, and tries
        to fix syntax errors.

        Returns the repaired JSON string, or ``None`` if repair also fails.
        """
        repair_prompt = (
            "The following JSON is malformed and could not be parsed. "
            "Fix the syntax errors and return ONLY the corrected JSON, nothing else.\n\n"
            f"Expected schema: {schema_hint}\n\n"
            f"Malformed JSON:\n{malformed_json[:3000]}"
        )
        try:
            # Mechanical fix-up → cheapest tier (see model_config).
            response = self._predict_raw(repair_prompt, model=MODEL_CLASSIFIER)
            if response and response.strip():
                cleaned = self.clean_json_response(response)
                # Verify it actually parses
                import json as _json
                _json.loads(cleaned)
                logger.info(f"[{self.get_diagram_type()}] JSON repair succeeded")
                return cleaned
        except Exception as exc:
            logger.warning(f"[{self.get_diagram_type()}] JSON repair failed: {exc}")
        return None

    def parse_and_validate_with_repair(
        self,
        raw_response: str,
        required_keys: Dict[str, type],
        optional_keys: Optional[Dict[str, type]] = None,
        label: str = "LLM response",
    ) -> Dict[str, Any]:
        """Like ``parse_and_validate`` but attempts JSON repair on parse failure.

        Falls back to ``repair_json_response`` when the initial parse fails,
        giving the LLM a second chance to produce valid JSON.
        """
        json_text = self.clean_json_response(raw_response)
        spec = self.parse_json_safely(json_text)

        if spec is None:
            # Attempt repair
            schema_hint = f"Required keys: {list(required_keys.keys())}"
            if optional_keys:
                schema_hint += f", Optional keys: {list(optional_keys.keys())}"
            repaired = self.repair_json_response(json_text, schema_hint)
            if repaired:
                spec = self.parse_json_safely(repaired)

        if spec is None:
            raise ValueError(f"Could not parse JSON from LLM response (even after repair): {json_text[:200]}")

        errors = validate_spec(spec, required_keys, optional_keys, label=label)
        if errors:
            joined = "; ".join(errors)
            logger.warning(f"[{self.get_diagram_type()}] Schema validation failed: {joined}")
            raise ValueError(f"Schema validation failed: {joined}")

        return spec

    # ------------------------------------------------------------------
    # Degraded generation fallback for complex failures
    # ------------------------------------------------------------------

    def _extract_element_names(self, user_request: str, element_label: str = "entity") -> List[str]:
        """Ask the LLM to extract element names from a user request.

        This is used by the degraded fallback path when full system generation
        fails.  The LLM is asked to return just the names (a simple task that
        is much less likely to fail than generating a full schema).

        Args:
            user_request: The original user request text.
            element_label: What to call the elements (e.g. "class", "state",
                "entity") in the extraction prompt.

        Returns:
            A list of name strings.  Empty list on failure.
        """
        extraction_prompt = (
            f"From this request, extract ONLY the {element_label} names the user wants. "
            "Return a JSON array of strings. Example: [\"User\", \"Product\", \"Order\"]\n\n"
            f"Request: {user_request}\n\n"
            "Return ONLY the JSON array, no explanations."
        )
        try:
            # Name extraction is a trivial task → cheapest tier (see model_config).
            response = self.predict_with_retry(
                extraction_prompt, max_retries=1, model=MODEL_CLASSIFIER,
            )
            cleaned = self.clean_json_response(response)
            names = json.loads(cleaned)
            if isinstance(names, list) and len(names) > 0:
                return [str(n) for n in names if isinstance(n, str) and n.strip()]
        except Exception as exc:
            logger.warning(
                f"[{self.get_diagram_type()}] Could not extract {element_label} names: {exc}"
            )
        return []

    def _generate_degraded_system(
        self,
        user_request: str,
        existing_model: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Attempt degraded generation: extract names first, then fill details.

        This two-step approach is a safety net when ``generate_complete_system``
        fails after all retries.  It is cheaper and more reliable because each
        LLM call is smaller.

        Subclasses that override ``generate_complete_system`` can call this
        from their exception handler as a last resort before falling back to
        ``generate_fallback_element``.

        Returns ``None`` if even the degraded approach fails, so the caller
        can fall through to a static fallback.
        """
        diagram_type = self.get_diagram_type()
        logger.info(f"[{diagram_type}] Attempting degraded generation fallback")

        # Step 1: Extract just the names (simple, high success rate)
        element_label = {
            "ClassDiagram": "class",
            "StateMachine": "state",
            "ObjectDiagram": "object",
            "AgentDiagram": "agent",
        }.get(diagram_type, "entity")

        names = self._extract_element_names(user_request, element_label)
        if not names:
            logger.warning(f"[{diagram_type}] Degraded fallback: no names extracted")
            return None

        # Step 2: Generate each element individually
        elements: List[Dict[str, Any]] = []
        for name in names[:10]:  # Cap to prevent excessive LLM calls
            try:
                single_prompt = (
                    f"{self.get_system_prompt()}\n\n"
                    f"User Request: Create a {name} {element_label} with appropriate "
                    f"attributes for a system about: {user_request}\n\n"
                    "Return ONLY valid JSON, no markdown, no explanation."
                )
                resp = self.predict_with_retry(single_prompt, max_retries=1)
                cleaned = self.clean_json_response(resp)
                spec = self.parse_json_safely(cleaned)
                if spec and isinstance(spec, dict):
                    spec.pop("position", None)
                    elements.append(spec)
                    logger.info(f"[{diagram_type}] Degraded fallback: generated {name}")
            except Exception as exc:
                logger.warning(
                    f"[{diagram_type}] Degraded fallback: failed to generate {name}: {exc}"
                )

        if not elements:
            return None

        logger.info(
            f"[{diagram_type}] Degraded fallback: produced "
            f"{len(elements)}/{len(names)} elements"
        )
        return {
            "elements": elements,
            "names": [n for n in names[:10] if n.strip()],
        }
