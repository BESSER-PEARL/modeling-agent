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
