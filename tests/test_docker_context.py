"""What `docker build .` copies into the image (`COPY . .` minus .dockerignore)."""

from fnmatch import fnmatchcase
from pathlib import Path

import pytest

DOCKERIGNORE = Path(__file__).resolve().parent.parent / ".dockerignore"


def _excluded(path: str) -> bool:
    """Docker's rule: a pattern matches the path or a parent folder; the last match wins."""
    lines = [line.strip() for line in DOCKERIGNORE.read_text().splitlines()]
    parts = path.split("/")
    prefixes = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    excluded = False
    for line in lines:
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line.lstrip("!").rstrip("/")
        if any(fnmatchcase(prefix, pattern) for prefix in prefixes):
            excluded = not negated
    return excluded


@pytest.mark.parametrize("path", [".env", ".env.production", "application.log", "uml_vector_store/chroma.sqlite3"])
def test_local_secrets_and_state_stay_out_of_the_image(path):
    """The documented build (`docker build .` with OPENAI_API_KEY in .env beside the
    Dockerfile) baked the key, the local log and the local UML index into the image."""
    assert _excluded(path)


@pytest.mark.parametrize("path", ["src/app/agent_setup.py", "uml_specs/formal-17-12-05.pdf", "README.md",
                                  "ca-certs-extra/proxy.crt", "patches/websocket_platform.py"])
def test_what_the_build_copies_stays_in(path):
    assert not _excluded(path)
