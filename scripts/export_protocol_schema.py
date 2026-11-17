"""Write the wire contract (src/protocol/wire.py) to schemas/agent-protocol.schema.json.

The editor generates its TypeScript protocol types from that file. The output
is deterministic (sorted keys, two-space indent, trailing newline), so CI runs
this script and fails on ``git diff --exit-code``; tests/test_protocol_schema.py
checks the same.

    python scripts/export_protocol_schema.py          # rewrite the file
    python scripts/export_protocol_schema.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from protocol.wire import json_schema

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "agent-protocol.schema.json"


def render() -> str:
    return json.dumps(json_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail instead of writing when the file is stale")
    args = parser.parse_args(argv)

    text = render()
    current = SCHEMA_PATH.read_text(encoding="utf-8") if SCHEMA_PATH.exists() else None
    if args.check:
        if current != text:
            print(f"{SCHEMA_PATH.name} is stale: run python scripts/export_protocol_schema.py", file=sys.stderr)
            return 1
        return 0
    if current != text:
        SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCHEMA_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {SCHEMA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
