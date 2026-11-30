"""Tests for the auto-generate GUI completion message.

The "Auto-generate" GUI path previously only emitted "Generating GUI…" and
never confirmed completion. ``confirmation._build_auto_gui_message`` now
resolves the class diagram and returns a success message naming the pages that
were created.
"""

from unittest.mock import MagicMock

import pytest

import utilities.model_resolution as model_resolution
from app import confirmation


@pytest.fixture
def run_message(monkeypatch):
    """Build the auto-GUI message with the class-diagram resolver patched."""
    def _run(model=None, raise_=False) -> str:
        if raise_:
            def _boom(request):
                raise RuntimeError("no context")
            monkeypatch.setattr(model_resolution, "resolve_class_diagram", _boom)
        else:
            monkeypatch.setattr(model_resolution, "resolve_class_diagram", lambda request: model)
        return confirmation._build_auto_gui_message(request=MagicMock(message=""))
    return _run


# A ClassDiagram model with two real classes and one enumeration. Only the two
# Class elements should become pages (the Genre enum is excluded).
_CLASS_MODEL = {
    "elements": {
        "c1": {"id": "c1", "name": "Book", "type": "Class"},
        "c2": {"id": "c2", "name": "Member", "type": "Class"},
        "e1": {"id": "e1", "name": "Genre", "type": "Enumeration"},
    },
    "relationships": {},
}


def test_message_confirms_completion_and_names_pages(run_message):
    msg = run_message(_CLASS_MODEL)
    # Confirms it is DONE (not just "Generating…").
    assert "screen" in msg
    assert "Generating" not in msg
    # Names the two real classes as pages; the enum is not a page.
    assert "Book" in msg
    assert "Member" in msg
    assert "Genre" not in msg
    # Page count reflects the two classes.
    assert "2" in msg


def test_message_falls_back_when_no_classes(run_message):
    msg = run_message({"elements": {}, "relationships": {}})
    # Still confirms completion even without resolvable page names.
    assert "screen" in msg
    assert "Generating" not in msg


def test_message_falls_back_when_resolver_raises(run_message):
    msg = run_message(raise_=True)
    # Never raises; degrades to a generic completion message.
    assert "screen" in msg


def test_message_truncates_long_page_lists(run_message):
    elements = {
        f"c{i}": {"id": f"c{i}", "name": f"Class{i}", "type": "Class"}
        for i in range(9)
    }
    msg = run_message({"elements": elements, "relationships": {}})
    assert "9" in msg          # total count
    assert "more" in msg       # "(+N more)" suffix for >6 pages
