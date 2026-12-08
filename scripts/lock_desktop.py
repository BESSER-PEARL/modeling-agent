"""Write (or check) the desktop bundle's hash-locked requirements.

The BESSER desktop app bundles this agent into its own Python
(``packages/desktop/scripts/bundle-python.mjs`` in the Web Modeling Editor),
installing its dependencies with ``pip install --require-hashes --no-deps -r
<lock>``. This script derives that lock, ``requirements-desktop.lock``, from
``requirements.txt``. The agent trains no BAF intent classifier, so nothing in
it needs TensorFlow: a ``[tensorflow]`` extra of besser-agentic-framework, if
one comes back, is dropped (as ``bundle-python.mjs`` drops it from unlocked
requirements).

It is ``uv pip compile --universal --generate-hashes`` for Python 3.11, so
one file covers Linux x64, macOS arm64/x64 and Windows x64 (environment
markers pick the platform's packages). Packages the agent never imports but
its dependencies require (``EXCLUDED``) are left out; the bundle installs with
``--no-deps``, so they are never downloaded.

uv reads the existing lock as preferences: re-running without a change to
``requirements.txt`` reproduces it, and a change re-resolves only what it must.
To move every pin forward, delete the lock first (or pass ``--upgrade``).

    python scripts/lock_desktop.py                # write the lock
    python scripts/lock_desktop.py --check        # exit 1 when the lock is stale (CI)
    python scripts/lock_desktop.py --upgrade      # re-resolve every pin

Needs ``uv`` on PATH (``pip install uv``) and network access to PyPI.
"""

from __future__ import annotations

import argparse
import difflib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"
LOCK = ROOT / "requirements-desktop.lock"
PYTHON_VERSION = "3.11"

# Required by a dependency, never imported by the agent (checked by a test run
# and an agent start without them; see docs/source/deployment.rst, "Desktop
# bundle"):
EXCLUDED = {
    # streamlit (BAF's optional web UI, which the agent never starts) needs it
    # only for st.dataframe and friends.
    "pyarrow": "streamlit",
    # chromadb's default local embedding function; the agent passes OpenAIEmbeddings.
    "onnxruntime": "chromadb",
    # chromadb's distributed (server) segment directory; the agent runs an
    # embedded client.
    "kubernetes": "chromadb",
}

_BAF_EXTRA = re.compile(r"^(\s*besser-agentic-framework)\[([^\]]*)\]", re.IGNORECASE | re.MULTILINE)


def desktop_requirements(text: str) -> str:
    """requirements.txt as the desktop bundle installs it: a ``[tensorflow]``
    extra of besser-agentic-framework dropped (the same rule as
    ``agentRequirements`` in bundle-python.mjs)."""

    def strip(match: re.Match[str]) -> str:
        kept = [e.strip() for e in match.group(2).split(",") if e.strip() and e.strip().lower() != "tensorflow"]
        return f"{match.group(1)}[{','.join(kept)}]" if kept else match.group(1)

    return _BAF_EXTRA.sub(strip, text)


def compile_lock(output: Path, *, upgrade: bool = False) -> None:
    uv = shutil.which("uv")
    if uv is None:
        sys.exit("uv is not on PATH: pip install uv")
    command = "python scripts/lock_desktop.py"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "requirements-desktop.in"
        source.write_text(desktop_requirements(REQUIREMENTS.read_text(encoding="utf-8")), encoding="utf-8")
        args = [
            uv,
            "pip",
            "compile",
            str(source),
            "--output-file",
            str(output),
            "--universal",
            "--python-version",
            PYTHON_VERSION,
            "--generate-hashes",
            "--no-annotate",
            "--quiet",
            "--custom-compile-command",
            command,
        ]
        for name in sorted(EXCLUDED):
            args += ["--no-emit-package", name]
        if upgrade:
            args.append("--upgrade")
        subprocess.run(args, check=True, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail when the committed lock is stale")
    parser.add_argument("--upgrade", action="store_true", help="re-resolve every pin")
    args = parser.parse_args(argv)

    if not args.check:
        compile_lock(LOCK, upgrade=args.upgrade)
        print(f"wrote {LOCK.relative_to(ROOT)}")
        return 0
    if not LOCK.exists():
        print(f"{LOCK.name} is missing\nRun: python scripts/lock_desktop.py   (and commit the result)")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / LOCK.name
        shutil.copyfile(LOCK, fresh)  # the committed pins are uv's preferences
        compile_lock(fresh)
        old, new = LOCK.read_text(encoding="utf-8"), fresh.read_text(encoding="utf-8")
    if old != new:
        diff = "".join(
            difflib.unified_diff(
                old.splitlines(True), new.splitlines(True), f"{LOCK.name} (committed)", f"{LOCK.name} (fresh)", n=0
            )
        )
        print(f"{LOCK.name} is stale:\n{diff[:4000]}")
        print("Run: python scripts/lock_desktop.py   (and commit the result)")
        return 1
    print("The desktop lock is current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
