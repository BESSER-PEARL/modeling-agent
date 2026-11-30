"""A modeling-help answer is prepared for the diagram the classifier named."""

from types import SimpleNamespace
from unittest.mock import patch

import app.state_bodies as sb
from common.session_keys import UNIFIED_CLASSIFICATION
from protocol.types import AssistantRequest, WorkspaceContext
from utilities.user_metamodel import format_user_metamodel_guide
from tests.conftest import FakeSession


def _help_prompt(message, target_diagram_type):
    session = FakeSession()
    session.set(UNIFIED_CLASSIFICATION, SimpleNamespace(target_diagram_type=target_diagram_type))
    request = AssistantRequest(message=message, context=WorkspaceContext(active_diagram_type="ClassDiagram"))
    prompts = []
    with patch.object(sb, "_common_preamble", return_value=request), \
         patch.object(sb, "stream_llm_response", side_effect=lambda _s, _llm, p, **_k: prompts.append(p)):
        sb.modeling_help_body(session)
    return prompts[0]


def test_a_user_class_question_gets_class_diagram_guidance():
    """'Should the User model have an email attribute?' was answered from the User
    Profile metamodel guide (Accessibility, Disability, ...) although the classifier
    said ClassDiagram: the words 'user model' overrode its verdict."""
    prompt = _help_prompt("Should the User model have an email attribute?", "ClassDiagram")

    assert format_user_metamodel_guide() not in prompt


def test_user_profile_help_still_gets_the_metamodel_guide():
    prompt = _help_prompt("which elements describe an old user with sight issues?", "UserDiagram")

    assert format_user_metamodel_guide() in prompt
