"""File-size ratchet: fail when a Python file in src/ is longer than MAX_LINES,
unless ALLOWLIST names it, and then when it is longer than its listed count.

Allowlisted files may only shrink: when one does, lower its count (or drop it
once it is under MAX_LINES) in the same commit. Split a growing file along its
seams instead of raising its count.

    python scripts/check_file_size.py
"""

from __future__ import annotations

import sys
from pathlib import Path

MAX_LINES = 1000

# path (from the repository root) -> its line count when it was listed. Re-counted
# once when the code was first formatted with ruff format (line breaks, not code), and
# once more when develop's 8.2.0 features were merged in (code those files gained on
# develop before this ratchet applied to it), and on the 2026-12-02 merge: develop's
# refresh grew gui_design_system (+51, copy-section/theme fixes), model_operations (+104,
# destructive-edit and same-turn screen fixes), file_conversion_handler (+136, typed
# message, merged files, partial reads) and model_context (+75, OCL constraint blocks,
# per-section caps); the rest shrank with the single-element path develop removed.
# On the 2026-12-08 merge (React Flow released on develop) upstream's code grew
# class_diagram_handler (+127: connection fixes #115, identifier and enumeration-literal
# rules #120), v4_to_v3 (+71: reasoning states, converter hardening), model_context
# (+20: reasoning-state summary, net of a duplicate OCL line dropped), gui_nocode handler
# (+6: nested-grid fit), generation_handler (+2: abandon rule) and model_operations (+1).
# On the second 2026-12-08 merge (develop 9922870) upstream's code grew
# class_diagram_handler (+63: #121 identifier rules in modify_attribute / add_attribute),
# v4_to_v3 (+31: v4 method signatures rebuilt), model_operations (+13: one class-model
# read in the GUI reasoning pass, isId on built attributes) and the gui_nocode handler
# (+8: same); upstream wrote +52 / +31 / +10 / +5, the rest is ruff format wrapping it.
# On the third 2026-12-08 merge (develop ab5c143) upstream's code grew
# class_diagram_handler (+209: ab5c143's guard keeping a subclass attribute change off
# the parent and its siblings, +168 upstream, the rest ruff format and two type narrows),
# file_conversion_handler (+26: usage-cap reply for vision calls) and state_bodies (+13:
# chat-cap checks before a turn calls a model).
ALLOWLIST: dict[str, int] = {
    "src/app/state_bodies.py": 1198,
    "src/codegen/generation_handler.py": 1061,
    "src/diagram_handlers/core/base_handler.py": 1656,
    "src/diagram_handlers/types/bpmn_diagram_handler.py": 1100,
    "src/diagram_handlers/types/class_diagram_handler.py": 5142,
    "src/diagram_handlers/types/gui_design_system.py": 1196,
    "src/diagram_handlers/types/gui_nocode_diagram_handler.py": 1086,
    "src/execution/model_operations.py": 1504,
    "src/ingestion/file_conversion_handler.py": 1255,
    "src/protocol/v4_to_v3.py": 1153,
    "src/utilities/model_context.py": 1528,
}

ROOT = Path(__file__).resolve().parent.parent


def line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def main() -> int:
    failures: list[str] = []
    notices: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        lines = line_count(path)
        limit = ALLOWLIST.get(rel, MAX_LINES)
        if lines > limit:
            if rel in ALLOWLIST:
                failures.append(f"{rel}: {lines} lines, more than its allowlisted {limit} (it may only shrink)")
            else:
                failures.append(f"{rel}: {lines} lines, more than {MAX_LINES}: split it")
        elif rel in ALLOWLIST and lines < limit:
            if lines <= MAX_LINES:
                notices.append(f"{rel}: {lines} lines, now under {MAX_LINES}: drop it from ALLOWLIST")
            else:
                notices.append(f"{rel}: down to {lines} lines: lower its ALLOWLIST count")
    for rel in sorted(ALLOWLIST):
        if not (ROOT / rel).is_file():
            failures.append(f"{rel}: allowlisted but missing: drop it from ALLOWLIST")

    for notice in notices:
        print(f"::notice::{notice} (scripts/check_file_size.py)")
    for failure in failures:
        print(f"::error::{failure}", file=sys.stderr)
    if failures:
        return 1
    print(f"File sizes OK ({len(ALLOWLIST)} allowlisted files over {MAX_LINES} lines).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
