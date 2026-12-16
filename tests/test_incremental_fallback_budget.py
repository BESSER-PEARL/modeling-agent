"""The class diagram's per-class fallback has a call budget.

After a structured call that fails on content (a JSON-mode model's reply that
does not validate), ``_incremental_system_fallback`` made one extraction call
and one call per class for up to 10 classes, each with one retry: up to 22
sequential calls when the model keeps answering empty, and stub classes for
every failure. Now each fallback call is one attempt, at most
``_FALLBACK_MAX_CLASSES`` classes are asked for, the loop stops after two
failed classes in a row, and a fallback that builds nothing says so instead
of injecting name-only stubs.
"""

import json

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler

TEN = "Create a school system with students, teachers, courses, rooms, grades, exams, terms, clubs, buses and parents"


class _FallbackLLM:
    """BAF-style LLM without a client. The full-diagram call always fails on
    content; the fallback's calls are counted and answered by *per_class*."""

    name = "gpt-4o-mini"

    def __init__(self, per_class, names=None):
        self.fallback_calls = 0
        self._per_class = per_class
        self._names = names

    def predict(self, prompt, **kwargs):
        if "extract ONLY the class/entity names" in prompt:
            self.fallback_calls += 1
            return json.dumps(self._names) if self._names else ""
        if "User Request: Create a " in prompt and " class with appropriate attributes" in prompt:
            self.fallback_calls += 1
            return self._per_class(prompt)
        return "not json"  # the full-diagram call: a content failure


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)


def _class_reply(prompt):
    name = prompt.split("User Request: Create a ", 1)[1].split(" class", 1)[0]
    return json.dumps({"className": name, "attributes": [{"name": "name", "type": "str"}], "methods": []})


def test_a_model_that_answers_nothing_costs_three_calls_and_gets_a_clear_reply():
    llm = _FallbackLLM(per_class=lambda prompt: "")

    result = ClassDiagramHandler(llm).generate_complete_system(TEN, raw_request=TEN)

    assert llm.fallback_calls == 3  # the extraction, then two classes in a row
    assert result["action"] == "assistant_message"
    assert "systemSpec" not in result
    assert "unchanged" in result["message"]


def test_a_working_fallback_asks_for_at_most_the_class_cap_and_names_the_rest():
    names = ["Student", "Teacher", "Course", "Room", "Grade", "Exam", "Term", "Club", "Bus", "Parent"]
    llm = _FallbackLLM(per_class=_class_reply, names=names)

    result = ClassDiagramHandler(llm).generate_complete_system(TEN, raw_request=TEN)

    cap = ClassDiagramHandler._FALLBACK_MAX_CLASSES
    assert llm.fallback_calls == 1 + cap
    assert [c["className"] for c in result["systemSpec"]["classes"]] == names[:cap]
    for left_out in names[cap:]:
        assert f"**{left_out}**" in result["message"]


def test_one_failed_class_between_good_ones_keeps_going():
    names = ["Student", "Teacher", "Course"]

    def flaky(prompt):
        return "" if "Create a Teacher class" in prompt else _class_reply(prompt)

    llm = _FallbackLLM(per_class=flaky, names=names)

    result = ClassDiagramHandler(llm).generate_complete_system(TEN, raw_request=TEN)

    assert llm.fallback_calls == 1 + 3
    assert [c["className"] for c in result["systemSpec"]["classes"]] == names
