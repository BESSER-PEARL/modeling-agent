"""Type-check ratchet: fail when pyright (basic mode, src/ only; settings in
pyproject.toml's [tool.pyright]) reports MORE errors than BASELINE.

The count may only go down: lower BASELINE when you fix some. Run from the
repository root inside the environment the agent is installed in (pyright
resolves imports through it):

    python scripts/typecheck.py

Most of the baseline is reportArgumentType / reportOptional* on dict payloads
typed as Optional or Any; a new error is almost always a real one.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

# 252 since the develop 8.2.0 merge (231 before): the 21 new errors are all in code
# develop added (class_diagram_handler 10, state_bodies 2, generation_signals 2, one each
# elsewhere); the merge's own changes add none.
# 270 since the 2026-12-02 develop merge: develop's 8.2.0 refresh added 28 errors in
# new code (gui_html_converter 12, model_context 5, confirmation 5, bpmn orphan repair 5,
# provider 3, ...) and dropped others with the code it removed; the merge fixed the
# cheap ones (callable annotations, implicit Optional, None into helpers): net +18.
BASELINE = 270

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    # The pyright installed next to this interpreter (requirements-dev.txt),
    # else the one on PATH; told which Python to resolve imports in, so a
    # run without an activated venv counts the same errors as CI.
    pyright = shutil.which("pyright", path=str(Path(sys.executable).parent)) or shutil.which("pyright")
    if pyright is None:
        print("::error::pyright is not installed (pip install -r requirements-dev.txt).", file=sys.stderr)
        return 1
    result = subprocess.run(
        [pyright, "--outputjson", "--pythonpath", sys.executable],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    # Exit 0: no errors, 1: errors found. Anything else (a crash, a config
    # error) means the project was not checked: never count that as few errors.
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        report = None
    if result.returncode not in (0, 1) or report is None:
        print(result.stdout[-4000:], result.stderr[-4000:], sep="\n", file=sys.stderr)
        print(f"::error::pyright could not type-check the project (exit {result.returncode}).", file=sys.stderr)
        return 1

    errors = [d for d in report.get("generalDiagnostics", []) if d.get("severity") == "error"]
    print(f"pyright errors: {len(errors)} (baseline {BASELINE}, {report['summary']['filesAnalyzed']} files)")
    if len(errors) > BASELINE:
        for d in errors[-50:]:
            line = d.get("range", {}).get("start", {}).get("line", 0) + 1
            print(f"{d.get('file')}:{line}: {d.get('rule', '')} {d.get('message', '')}", file=sys.stderr)
        print(f"::error::{len(errors)} pyright errors, more than the baseline of {BASELINE}.", file=sys.stderr)
        return 1
    if len(errors) < BASELINE:
        print(f"::notice::Down to {len(errors)} errors: lower BASELINE in scripts/typecheck.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
