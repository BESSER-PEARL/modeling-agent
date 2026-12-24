"""The agent's Component output, end to end through BESSER's Component profile.

The spec the handler replies with is converted to editor JSON as the
frontend's converter does it, then read by BESSER's ``process_component_diagram``
and exported to B-UML (``component_model_to_code`` validates every typed
dependency) and back to JSON. A Literal cannot express the role rules, so the
second case feeds a stale LLM answer — retired kinds, a reversed «supervises»,
two collaborations on one pair, one across roles, one with itself — and checks
that only the handler's check stands between it and a refused export.

The BESSER side runs in ``besser_component_probe.py`` (its own interpreter).
It uses the checkout in ``BESSER_CHECKOUT`` (default: the workspace sibling
``../BESSER``) and the interpreter in ``BESSER_PYTHON`` (default: this one),
and skips when that BESSER is not importable or predates the profile.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from diagram_handlers.types.component_diagram_handler import ComponentDiagramHandler
from schemas import SystemComponentSpec

_HERE = Path(__file__).resolve().parent
_PROBE = _HERE / "besser_component_probe.py"
_CHECKOUT = Path(os.environ.get("BESSER_CHECKOUT") or _HERE.parent.parent / "BESSER")
_PYTHON = os.environ.get("BESSER_PYTHON") or sys.executable


def _besser(spec):
    args = [_PYTHON, str(_PROBE)]
    if (_CHECKOUT / "besser").is_dir():
        args.append(str(_CHECKOUT))
    proc = subprocess.run(args, input=json.dumps({"spec": spec}), capture_output=True, text=True,
                          timeout=300, cwd=str(_HERE))
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if "skip" in report:
        pytest.skip(report["skip"])
    return report


def _handler_reply(monkeypatch, payload):
    spec = SystemComponentSpec.model_validate(payload)
    monkeypatch.setattr(ComponentDiagramHandler, "predict_two_pass_structured", lambda self, **kw: spec)
    return ComponentDiagramHandler(None).generate_complete_system("a multi-agent system")


def test_the_contract_fixture_exports_with_every_kind_typed(monkeypatch):
    payload = json.loads((_HERE / "fixtures" / "contract" / "component_spec.json").read_text(encoding="utf-8"))
    reply = _handler_reply(monkeypatch, payload)
    assert _besser(reply["systemSpec"]) == {"edges": [
        ["Knowledge Base", "VectorStore", None, None],
        ["Planner", "Retriever", "supervises", None],
        ["Planner", "Writer", "supervises", None],
        ["Retriever", "Knowledge Base", "uses", None],
        ["Retriever", "WebSearch", "uses", None],
        ["Writer", "GPT", "uses", None],
        ["Writer", "Planner", "submits", None],
        ["Writer", "Retriever", "collaborates", "reciprocal"],
        ["Writer", "Summarize", "knows", None],
    ]}


_STALE = {
    "systemName": "Review Team",
    "components": [
        {"id": "lead", "name": "Lead", "stereotype": "supervision"},
        {"id": "coder", "name": "Coder", "stereotype": "solution"},
        {"id": "tester", "name": "Tester", "stereotype": "solution"},
        {"id": "lint", "name": "Lint", "stereotype": "skill"},
        {"id": "gpt", "name": "GPT", "stereotype": "llm"},
    ],
    "dependencies": [
        {"source": "coder", "target": "lint", "stereotype": "has"},
        {"source": "coder", "target": "lead", "stereotype": "revises"},
        {"source": "lead", "target": "tester", "stereotype": "delegates"},
        {"source": "tester", "target": "lead", "stereotype": "supervises"},
        {"source": "coder", "target": "lint", "stereotype": "uses"},
        {"source": "tester", "target": "gpt", "stereotype": "granted"},
        {"source": "coder", "target": "tester", "stereotype": "collaborates"},
        {"source": "tester", "target": "coder", "stereotype": "collaborates"},
        {"source": "lead", "target": "coder", "stereotype": "collaborates"},
        {"source": "coder", "target": "coder", "stereotype": "collaborates"},
    ],
}


@pytest.mark.parametrize(("dependency", "refused_by"), [
    ({"source": "tester", "target": "lead", "stereotype": "supervises"}, "editor: a supervises dependency"),
    ({"source": "coder", "target": "lint", "stereotype": "uses"}, "AgenticEdge[USES] target must be a Tool"),
])
def test_a_stale_llm_answer_is_refused_without_the_check(dependency, refused_by):
    # Calibrates the probe: each raw dependency really does break the editor or BESSER.
    raw = SystemComponentSpec.model_validate({**_STALE, "dependencies": [dependency]}).model_dump()
    assert refused_by.lower() in _besser(raw)["error"].lower()


def test_a_collaboration_with_a_null_direction_exports_without_one():
    # The editor leaves a null direction off the edge, and BESSER reads a missing one as reciprocal.
    dependency = {"source": "coder", "target": "tester", "stereotype": "collaborates"}
    raw = SystemComponentSpec.model_validate({**_STALE, "dependencies": [dependency]}).model_dump()
    assert raw["dependencies"][0]["collaborationDirection"] is None
    assert _besser(raw) == {"edges": [["Coder", "Tester", "collaborates", None]]}


def test_a_stale_llm_answer_exports_after_the_check(monkeypatch):
    reply = _handler_reply(monkeypatch, _STALE)
    assert _besser(reply["systemSpec"]) == {"edges": [
        ["Coder", "Lead", "submits", None],
        ["Coder", "Lint", "knows", None],
        ["Coder", "Lint", "knows", None],
        ["Coder", "Tester", "collaborates", "reciprocal"],
        ["Lead", "Coder", None, None],
        ["Lead", "Tester", "supervises", None],
        ["Lead", "Tester", "supervises", None],
        ["Tester", "GPT", None, None],
    ]}
    assert reply["message"].count("\n- ") == 9
