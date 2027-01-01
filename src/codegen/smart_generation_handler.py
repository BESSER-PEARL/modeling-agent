"""The dispatch shape of a generation verdict and the ``trigger_smart_generator`` payload.

The unified classifier decides the generation sub-route
(``route`` ∈ {"smart", "deterministic", "modeling", "other"}) in its one call;
``generation_handler._classification_to_legacy`` adapts that verdict into
:class:`GenerationClassification`, which no LLM fills.
"""

from __future__ import annotations

import logging
from itertools import takewhile
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel
from common.agent_config import MAX_USER_MESSAGE_CHARS
from conversation.reply_copy import SPEC_DRIVEN_NAME
from prompts import spec_driven as spec_prompts
from protocol.message_limits import validate_message_length
from protocol.actions import Action
from routing.unified_classifier import _DETERMINISTIC_GENERATOR_TYPES

logger = logging.getLogger(__name__)


class GenerationClassification(BaseModel):
    """A generation verdict in the shape the dispatch code reads."""

    route: Literal["smart", "deterministic", "modeling", "other"]
    generator_type: Optional[_DETERMINISTIC_GENERATOR_TYPES] = None
    refined_instructions: Optional[str] = None
    provider: Literal["anthropic", "openai"] = "anthropic"
    reason: str


# ---------------------------------------------------------------------
# Payload assembly for the smart-gen path
# ---------------------------------------------------------------------


def _agreed_lines(instructions: str) -> str:
    """The target and architecture lines the instructions start with
    (``generation_handler._agreed_target``)."""
    return "\n".join(takewhile(lambda line: line.startswith(("Target: ", "Architecture: ")),
                               instructions.splitlines()))


def build_trigger_smart_generator_payload(
    classification: GenerationClassification,
    original_request: str = "",
    mode: Optional[str] = None,
    previous_result_gone: bool = False,
    remember_newest: bool = True,
    primary_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the WebSocket ``trigger_smart_generator`` action payload.

    Requires a classification whose ``route == 'smart'``. It names no
    ``llmModel``: the user's pick in the editor, else the BESSER backend's
    default for the provider (the deployment's model catalog first) runs.

    ``original_request`` is the user's verbatim app description. It is
    appended because ``refined_instructions`` is a 1-3 paragraph summary,
    and the run's gap analyser diffs the request against the model: the
    summary drops details (status vocabularies, business rules) and can
    absorb assistant wording the user never wrote.

    ``mode`` overrides the editor's own choice between editing the existing app
    and rebuilding; without it the editor decides.

    ``previous_result_gone`` says the run has no earlier code to build on: the
    user's request follows a starting point that says so.

    ``remember_newest=False`` says the request's last later-request section is a
    message that states nothing new (a retry, a fix): it is sent as
    ``remember_newest: false`` so the editor does not keep it as part of the
    project's request.

    ``primary_kind`` is the model that drives the run, where facts settle it
    (``generation_handler._primary_kind``), sent as ``primaryKindOverride``: the
    editor passes it to BESSER as ``primary_kind_override``. Unset, BESSER
    decides it. The generator is always BESSER's choice.
    """
    if classification.route != "smart":
        raise ValueError(
            "build_trigger_smart_generator_payload called with non-smart classification"
        )
    instructions = (classification.refined_instructions or "").strip()
    if not instructions:
        raise ValueError("smart classification has no refined_instructions")

    agreed = _agreed_lines(instructions)
    original = (original_request or "").strip()
    validate_message_length(original, label="The original specification")
    point = spec_prompts.starting_point(bool(original)) if previous_result_gone else ""
    if original and original != instructions:
        # The summary is kept (it can carry a stack the user accepted with a
        # plain "yes") but labelled as possibly inaccurate, since a summary can
        # contradict the spec (e.g. name a database the user did not ask for).
        # Also when it contains the request: the harness reads the user's
        # requirements only from after the verbatim marker.
        instructions = spec_prompts.framed_instructions(instructions, original, point)
    elif original:
        instructions = spec_prompts.with_starting_point(f"{spec_prompts.VERBATIM_MARKER}\n\n{original}", point)
    else:
        instructions = spec_prompts.with_starting_point(instructions, point)
    if len(instructions) > MAX_USER_MESSAGE_CHARS and original:
        # The machine summary is optional; the accepted user specification is
        # not. Do not reject or clip a 64k spec just because framing was added.
        instructions = spec_prompts.with_starting_point(original, point)
        # The target the user confirmed stays while it fits.
        with_target = spec_prompts.with_starting_point(
            f"{agreed}\n\n{spec_prompts.VERBATIM_MARKER}\n\n{original}", point)
        if agreed and len(with_target) <= MAX_USER_MESSAGE_CHARS:
            instructions = with_target
    validate_message_length(instructions, label="The generation instructions")

    provider = classification.provider or "anthropic"

    # Short, neutral run banner: the editor picks edit or rebuild after this,
    # so the banner names neither. Key and provider were in the confirmation.
    payload = {
        "action": Action.TRIGGER_SMART_GENERATOR,
        "instructions": instructions,
        "provider": provider,
        "message": f"Starting the {SPEC_DRIVEN_NAME}…",
    }
    if mode:
        payload["mode"] = mode
    if not remember_newest:
        payload["remember_newest"] = False
    if primary_kind:
        payload["primaryKindOverride"] = primary_kind
    return payload
