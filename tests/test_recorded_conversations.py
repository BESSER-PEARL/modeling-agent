"""Whole recorded conversations, played again without a model: every message must get the same reply and changes.

A recording that no longer fits (a new schema, one more model call) fails here by name. Write ``expect`` anew only
after reading what changed for the user.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("baf.core.session")

from tests.conversation_replay import ReplayedAgent, changes_in  # noqa: E402

RECORDED = sorted((Path(__file__).parent / "fixtures" / "conversations").glob("*.json"))


def test_there_are_recordings():
    assert RECORDED


@pytest.mark.parametrize("path", RECORDED, ids=lambda path: path.stem)
def test_a_recorded_conversation_gets_the_same_replies(path, monkeypatch):
    conversation = json.loads(path.read_text(encoding="utf-8"))
    agent = ReplayedAgent(monkeypatch)

    for number, turn in enumerate(conversation["turns"], 1):
        frames = agent.say(turn["sent"], turn["answers"])
        got = [
            {key: value for key, value in (
                ("action", frame.get("action")), ("message", frame.get("message") or frame.get("content")),
                ("diagram", frame.get("diagramId")), ("changes", changes_in(frame)),
            ) if value}
            for frame in frames
        ]
        assert got == turn["expect"], f"message {number}: {turn['sent']['message']}"
