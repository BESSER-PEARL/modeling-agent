"""``context.changeTarget``: where the user's next change goes, the app or the model.

After a Spec-Driven run, "could you improve the UI design a bit?" was answered
with the GUI diagram's "How would you like me to create your screens?" when the
user meant the app just built (2 December 2026). The editor now sends its
indicator as a fact; the classifier is shown it and decides from it.
"""

import json

import pytest

from prompts.classifier import SYSTEM_PROMPT
from protocol.adapters import parse_v2_payload
from routing.unified_classifier import _build_user_block


def _request(**context):
    inner = {
        "action": "user_message", "protocolVersion": "2.0", "message": "improve the UI design a bit",
        "context": {"activeDiagramType": "GUINoCodeDiagram", **context},
    }
    return parse_v2_payload({"action": "user_message", "message": json.dumps(inner)})


class TestParse:
    @pytest.mark.parametrize("value", ["app", "model"])
    def test_app_and_model_are_read(self, value):
        assert _request(changeTarget=value).context.change_target == value

    @pytest.mark.parametrize("value", ["App", " app", "code", "", 1, True, None, ["app"], {"to": "app"}])
    def test_anything_else_is_dropped(self, value):
        assert _request(changeTarget=value).context.change_target is None

    def test_an_older_editor_sends_nothing(self):
        assert _request().context.change_target is None


class TestClassifierFact:
    def test_the_app_is_a_fact_line(self):
        block = _build_user_block(_request(changeTarget="app"))
        assert "CHANGE TARGET: the app" in block
        assert "CHANGE TARGET: the model" not in block

    def test_the_model_is_a_fact_line(self):
        block = _build_user_block(_request(changeTarget="model"))
        assert "CHANGE TARGET: the model" in block
        assert "CHANGE TARGET: the app" not in block

    def test_no_line_without_the_field(self):
        assert "CHANGE TARGET" not in _build_user_block(_request())

    def test_the_line_comes_before_the_workspace(self):
        block = _build_user_block(_request(changeTarget="app"))
        assert block.index("CHANGE TARGET") < block.index("WORKSPACE CONTEXT")


def test_the_rulebook_names_the_block_and_states_its_rule():
    assert "CHANGE TARGET" in SYSTEM_PROMPT.split("# 1.")[0], "listed among the context blocks"
    [rule] = [line for line in SYSTEM_PROMPT.splitlines() if line.startswith("CHANGE TARGET:")]
    assert "the app" in rule and "the model" in rule
    assert "explicit" in rule
