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


def _describe_prompt(message, active, snapshot_user_model):
    session = FakeSession()
    request = AssistantRequest(message=message, context=WorkspaceContext(
        active_diagram_type=active,
        project_snapshot={"diagrams": {"UserDiagram": [{"model": snapshot_user_model}]}},
    ))
    prompts = []
    with patch.object(sb, "_common_preamble", return_value=request), \
         patch.object(sb, "_build_full_project_summary", return_value="One class: User"), \
         patch.object(sb, "stream_llm_response", side_effect=lambda _s, _llm, p, **_k: prompts.append(p)):
        sb.describe_model_body(session)
    return prompts[0]


EMPTY_USER_SEED = {"elements": {}, "relationships": {}, "size": {"width": 1400, "height": 740}}
USER_BOX = {"elements": {"u1": {"id": "u1", "type": "UserModelName", "name": "Elderly", "className": "User"}},
            "relationships": {}}


def test_describe_leaves_the_user_profile_guide_out_of_a_project_without_profiles():
    """Every editor project carries an empty UserDiagram seed, so the 5 KB User
    Profile guide went into every describe prompt; the words 'user model' added it too."""
    prompt = _describe_prompt("what does my user model store?", "ClassDiagram", EMPTY_USER_SEED)

    assert format_user_metamodel_guide() not in prompt


def test_describe_includes_the_user_profile_guide_when_the_project_has_a_profile():
    assert format_user_metamodel_guide() in _describe_prompt("what does my model do?", "ClassDiagram", USER_BOX)
    assert format_user_metamodel_guide() in _describe_prompt("what is this?", "UserDiagram", EMPTY_USER_SEED)
