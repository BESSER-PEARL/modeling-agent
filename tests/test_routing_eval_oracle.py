"""The scoreboard's --oracle answers a row with its own label, so a failing row
must mean the code after the classifier is wrong, never the oracle itself."""

import importlib.util
from pathlib import Path

import pytest

_RUN_PY = Path(__file__).parent / "routing_eval" / "run.py"
_spec = importlib.util.spec_from_file_location("routing_eval_run", _RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

_ROWS = {row["id"]: row for row in run.load_cases()}


@pytest.mark.parametrize("row_id", [
    "origin-built-how-see",
    "plan-prereq-generate-django-with-classes",
    "plan-prereq-gui-no-classes",
    "plan-nonweb-overridden-by-web-app",
    "plan-multi-three-parking",
])
def test_oracle_verdict_passes_its_own_row(row_id):
    """--oracle listed these rows as failing on every run although the planner
    and guards handle a correct verdict for them: the oracle built a wrong one."""
    row = _ROWS[row_id]
    provider = run.OracleProvider()
    provider.row.value = row
    verdicts = run.classify(row, provider)
    assert run.passes(row, verdicts["final"]), verdicts["final"]


def test_a_row_carries_the_change_target_to_the_classifier():
    """``workspace.change_target`` reaches the request as ``context.changeTarget`` does."""
    from routing.unified_classifier import _build_user_block

    row = {"id": "x", "message": "make it nicer", "workspace": {"change_target": "model"}, "expect": {}}
    request = run.build_request(row)
    assert request.context.change_target == "model"
    assert "CHANGE TARGET: the model" in _build_user_block(request)
    assert run.build_request({**row, "workspace": {}}).context.change_target is None


def test_a_row_with_an_unknown_change_target_is_refused():
    with pytest.raises(SystemExit):
        run.build_request({"id": "x", "message": "m", "workspace": {"change_target": "code"}, "expect": {}})


@pytest.mark.parametrize("row_id", sorted(i for i, r in _ROWS.items() if r["file"] == "change_target"))
def test_oracle_passes_every_change_target_row(row_id):
    row = _ROWS[row_id]
    provider = run.OracleProvider()
    provider.row.value = row
    assert run.passes(row, run.classify(row, provider)["final"])


def test_the_change_target_rows_exist():
    assert sum(r["file"] == "change_target" for r in _ROWS.values()) >= 30


@pytest.mark.parametrize("row_id", sorted(i for i, r in _ROWS.items() if r["file"] == "tabs"))
def test_oracle_passes_every_tab_row(row_id):
    row = _ROWS[row_id]
    provider = run.OracleProvider()
    provider.row.value = row
    assert run.passes(row, run.classify(row, provider)["final"])


def test_a_row_shows_the_classifier_its_tabs_and_scores_the_one_it_picks():
    from routing.unified_classifier import _build_user_block

    row = _ROWS["tab-named-other-01"]
    block = _build_user_block(run.build_request(row))
    assert '"Shop" (open): 3 class' in block and '"Warehouse": 2 class' in block
    assert run.passes(row, {**row["expect"], "intent": "modify_model_intent", "target_tab": "Warehouse"})
    assert not run.passes(row, {**row["expect"], "intent": "modify_model_intent", "target_tab": None})


def test_the_rule_for_the_tab_stands_in_the_rulebook():
    from prompts.classifier import SYSTEM_PROMPT

    section = SYSTEM_PROMPT.split("# 3. Which diagrams")[1].split("\n# 4.")[0]
    assert "\ntarget_tab: " in section
