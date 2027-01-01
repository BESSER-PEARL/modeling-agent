"""The question before a change that deletes many elements says which ones.

It read "most or all of your current ClassDiagram. Since the instruction was short ..." for 4 elements of 44.
"""

import pytest

pytest.importorskip("baf.core.session")

from execution.model_operations import (  # noqa: E402
    _build_destructive_modify_confirmation, _removed_top_level_elements,
)
from tests.conftest import FakeSession  # noqa: E402


def _remove(**target):
    return {"action": "remove_element", "target": target}


def _question(removed, existing):
    session = FakeSession()
    _build_destructive_modify_confirmation(session, "ClassDiagram", removed, existing, {})
    return session.last_reply_json()["message"]


def test_the_question_names_what_goes():
    message = _question(["Laboratory", "LabTest", "Sample"], 44)
    assert "remove 3 of the 44 element(s) of your ClassDiagram: **Laboratory**, **LabTest**, **Sample**." in message
    assert "most or all" not in message


def test_a_long_list_is_cut():
    message = _question([f"Class{i}" for i in range(14)], 14)
    assert "**Class9** (+4 more)" in message and "Class10" not in message


def test_only_whole_elements_count_and_an_id_is_shown_by_its_name():
    plan = {"modifications": [
        _remove(className="Sample"), _remove(classId="c7"), _remove(className="Order", attributeName="total"),
        {"action": "add_class", "target": {"className": "New"}},
    ]}
    assert _removed_top_level_elements(plan, {"c7": {"name": "LabTest", "type": "Class"}}) == ["Sample", "LabTest"]
