"""'Save to GitHub' in the chat opens the editor's GitHub save, not Render.

Live evidence (experimental, 2026-11-20 13:03 UTC): right after a Spec-Driven
run, "save to github" was classified generator_type='deploy' and the agent
answered "Opening the **Deploy to Render** dialog", because the agent had no
GitHub save action. The test pins the ``github`` route end to end.
"""

from codegen.generation_handler import handle_generation_request
from codegen.smart_generation_handler import GenerationClassification
from protocol.actions import Action
from tests.conftest import FakeSession
from tests.test_generation_handler import _make_request, _patch_classifier


def test_github_save_emits_the_editor_action(monkeypatch):
    _patch_classifier(
        monkeypatch,
        GenerationClassification(route="deterministic", generator_type="github", reason="test"),
    )
    reply = handle_generation_request(FakeSession(), _make_request("save to github"))
    assert reply["action"] == Action.TRIGGER_GITHUB_SAVE == "trigger_github_save"
    assert "Render" not in reply["message"]
