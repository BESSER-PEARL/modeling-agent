"""Generation requests: generator settings (required fields, inline key=value parsing, validation, the settings question and its pending state)."""

from __future__ import annotations

import re
from typing import Any

from baf.core.session import Session

from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG, PENDING_GENERATOR_TYPE
from protocol.types import AssistantRequest
from routing.generation_signals import EXPORT_FORMATS

# Sentinel value for pending_generator when the user has been shown the
# generator selection menu and we're waiting for their choice.
_AWAITING_SELECTION = "_awaiting_selection"

GENERATOR_REQUIRED_FIELDS: dict[str, list[str]] = {
    "django": [],
    "backend": [],
    "sql": ["dialect"],
    "sqlalchemy": ["dbms"],
    "jsonschema": ["mode"],
    "smartdata": [],
    "qiskit": ["backend", "shots"],
    "rest_api": [],
    "rdf": [],
    "export": ["format"],
    "deploy": [],
    "github": [],
}

DIALECT_VALUES = ["sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"]
MODE_VALUES = ["regular", "smart_data"]
QISKIT_BACKENDS = ["aer_simulator", "fake_backend", "ibm_quantum"]

# Common ways users actually spell a dialect/DBMS that don't match a
# DIALECT_VALUES entry verbatim (e.g. "postgres" instead of "postgresql").
# Without this, a message that clearly names a dialect ("postgres SQL")
# would still trigger the "which dialect?" config prompt.
_DIALECT_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "sql server": "mssql",
    "sqlserver": "mssql",
    "maria": "mariadb",
}


def _resolve_dialect(lower_message: str) -> str | None:
    """Return the canonical DIALECT_VALUES name mentioned in *lower_message*.

    Checks exact ``DIALECT_VALUES`` first, then the common aliases above
    (word-boundary matched so e.g. "psql" doesn't match inside an
    unrelated word). Returns ``None`` when no dialect/DBMS is named.
    """
    for dialect in DIALECT_VALUES:
        if re.search(r"\b" + re.escape(dialect) + r"\b", lower_message):
            return dialect
    for alias, canonical in _DIALECT_ALIASES.items():
        if re.search(r"\b" + re.escape(alias) + r"\b", lower_message):
            return canonical
    return None


def _sanitize_identifier(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", (value or "").strip()).strip("_").lower()
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned


# Diagram-type tokens used to detect "generate a <diagram>" requests that
# should be treated as modeling (creation), not code generation.
_DIAGRAM_TYPE_TOKENS = [
    "class diagram",
    "object diagram",
    "state machine",
    "state diagram",
    "agent diagram",
    "gui diagram",
    "quantum circuit",
    "quantum diagram",
    "structural diagram",
    "domain model",
    "structural model",
    "bpmn",
    "business process",
    "process diagram",
    "component diagram",
    "deployment diagram",
]


def _extract_project_name_from_context(request: AssistantRequest) -> str:
    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict) and isinstance(snapshot.get("name"), str):
        return _sanitize_identifier(snapshot["name"], "besser_project")
    return "besser_project"


def _extract_app_name_from_context(request: AssistantRequest) -> str:
    snapshot = request.context.project_snapshot
    if not isinstance(snapshot, dict):
        return "core_app"

    diagrams = snapshot.get("diagrams")
    active_type = request.context.active_diagram_type
    if isinstance(diagrams, dict):
        active = diagrams.get(active_type)
        if isinstance(active, dict) and isinstance(active.get("title"), str):
            return _sanitize_identifier(active["title"], "core_app")
    return "core_app"


def parse_inline_generator_config(
    generator_type: str,
    message: str,
    request: AssistantRequest,
    existing_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = dict(existing_config or {})
    lower = (message or "").lower()

    if generator_type == "django":
        match_project = re.search(r"(?:project[_\s]?name|project)\s*[:=]\s*([a-zA-Z0-9_\-]+)", lower)
        if match_project:
            config["project_name"] = _sanitize_identifier(match_project.group(1), "besser_project")

        match_app = re.search(r"(?:app[_\s]?name|app)\s*[:=]\s*([a-zA-Z0-9_\-]+)", lower)
        if match_app:
            config["app_name"] = _sanitize_identifier(match_app.group(1), "core_app")

        if "containerization" not in config:
            if "docker" in lower or "container" in lower:
                config["containerization"] = True
            elif "no docker" in lower or "without docker" in lower:
                config["containerization"] = False

    elif generator_type == "sql":
        dialect = _resolve_dialect(lower)
        if dialect:
            config["dialect"] = dialect

    elif generator_type == "sqlalchemy":
        dbms = _resolve_dialect(lower)
        if dbms:
            config["dbms"] = dbms

    elif generator_type == "jsonschema":
        if "smart" in lower:
            config["mode"] = "smart_data"
        elif "regular" in lower:
            config["mode"] = "regular"

    elif generator_type == "backend":
        # Backend generator: optional framework preference
        for fw in ["fastapi", "flask", "django"]:
            if fw in lower:
                config["framework"] = fw
                break

    elif generator_type == "smartdata":
        # SmartData generator: optional output format
        if "json" in lower:
            config["output_format"] = "json"
        elif "rdf" in lower:
            config["output_format"] = "rdf"

    elif generator_type == "qiskit":
        for backend in QISKIT_BACKENDS:
            if backend in lower:
                config["backend"] = backend
                break
        shots_match = re.search(r"shots?\s*[:=]?\s*(\d+)", lower)
        if shots_match:
            config["shots"] = int(shots_match.group(1))

    elif generator_type == "export":
        for fmt in EXPORT_FORMATS:
            if fmt in lower:
                config["format"] = fmt
                break

    # Deploy: no inline config needed — the frontend dialog handles everything.

    return config


def _required_missing(generator_type: str, config: dict[str, Any]) -> list[str]:
    required_fields = GENERATOR_REQUIRED_FIELDS.get(generator_type, [])
    return [field for field in required_fields if field not in config or config[field] in (None, "", [])]


def _validate_config(generator_type: str, config: dict[str, Any]) -> list[str]:
    """Return list of validation error messages for invalid config values."""
    errors = []
    if generator_type in ("sql",) and "dialect" in config:
        if config["dialect"] not in DIALECT_VALUES:
            errors.append(f"Invalid SQL dialect '{config['dialect']}'. Valid: {', '.join(DIALECT_VALUES)}")
    if generator_type in ("sqlalchemy",) and "dbms" in config:
        if config["dbms"] not in DIALECT_VALUES:
            errors.append(f"Invalid DBMS '{config['dbms']}'. Valid: {', '.join(DIALECT_VALUES)}")
    if generator_type == "jsonschema" and "mode" in config:
        if config["mode"] not in MODE_VALUES:
            errors.append(f"Invalid mode '{config['mode']}'. Valid: {', '.join(MODE_VALUES)}")
    if generator_type == "qiskit" and "backend" in config:
        if config["backend"] not in QISKIT_BACKENDS:
            errors.append(f"Invalid backend '{config['backend']}'. Valid: {', '.join(QISKIT_BACKENDS)}")
    return errors


def _build_config_prompt(
    generator_type: str,
    missing_fields: list[str],
    request: AssistantRequest | None = None,
) -> str:
    # Build suggested defaults from the project context
    suggested_project = "my_project"
    suggested_app = "core_app"
    if request is not None:
        suggested_project = _extract_project_name_from_context(request)
        suggested_app = _extract_app_name_from_context(request)

    if generator_type == "django":
        return (
            "To generate your **Django** project, I need a few details:\n\n"
            f"- **Project name** — the top-level Django project (suggested: `{suggested_project}`)\n"
            f"- **App name** — the Django app inside it (suggested: `{suggested_app}`)\n"
            "- **Containerization** — include Docker setup? (`true` / `false`)\n\n"
            f"You can provide them like: `project_name={suggested_project} app_name={suggested_app} containerization=true`\n\n"
            "Or just say **use defaults** to accept the suggested values."
        )
    if generator_type == "sql":
        return f"Which **SQL dialect** should I target?\n\nOptions: {', '.join(f'`{d}`' for d in DIALECT_VALUES)}"
    if generator_type == "sqlalchemy":
        return (
            "Which **database management system** should the SQLAlchemy code target?\n\n"
            f"Options: {', '.join(f'`{d}`' for d in DIALECT_VALUES)}"
        )
    if generator_type == "jsonschema":
        return f"Which **JSON Schema mode** would you like?\n\nOptions: {', '.join(f'`{m}`' for m in MODE_VALUES)}"
    if generator_type == "backend":
        return "Which **backend framework** should I use?\n\nOptions: `fastapi`, `flask`, or `django`"
    if generator_type == "smartdata":
        return "Which **output format** for SmartData?\n\nOptions: `json` or `rdf`"
    if generator_type == "qiskit":
        return (
            "I need a couple of settings for the **Qiskit** generator:\n\n"
            f"- **Backend**: {', '.join(f'`{b}`' for b in QISKIT_BACKENDS)}\n"
            "- **Shots**: number of measurement repetitions (e.g. `1024`)\n\n"
            "Example: `backend=aer_simulator shots=1024`"
        )
    if generator_type == "export":
        return (
            "Which **format** would you like to export your project in?\n\n"
            "- `json` \u2014 full project snapshot as a JSON file\n"
            "- `buml` \u2014 B-UML textual notation\n\n"
            "Just type `json` or `buml`."
        )
    return f"I still need these settings: {', '.join(f'`{f}`' for f in missing_fields)}."


def _get_pending_state(session: Session) -> tuple[str | None, dict[str, Any]]:
    pending_generator = pending_dialogs.get(session, PENDING_GENERATOR_TYPE)
    pending_config = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) or {}
    return pending_generator, pending_config if isinstance(pending_config, dict) else {}


def _set_pending_state(session: Session, generator_type: str, config: dict[str, Any]) -> None:
    pending_dialogs.put(session, PENDING_GENERATOR_TYPE, generator_type)
    pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, config)


def _clear_pending_state(session: Session) -> None:
    """Clear pending generation state."""
    pending_dialogs.clear(session, PENDING_GENERATOR_TYPE, PENDING_GENERATOR_CONFIG)
