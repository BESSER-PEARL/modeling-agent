"""Routing scoreboard: labelled messages scored against the real classifier.

See README.md in this folder for the row format and how to read the report.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import pending_dialogs
from protocol.types import AssistantRequest, FileAttachment, WorkspaceContext
from routing import unified_classifier as uc

CASES_DIR = Path(__file__).parent / "cases"
SCORED_FIELDS = (
    "intent", "generation_route", "generator_type", "target_diagram_type",
    "model_disposition", "pending_flow_action", "pending_flow_answer",
    "target_tab", "target_kind", "needs_clarification", "start_over", "domain_mismatch",
    "trace_view", "about_last_run", "undo_last_change", "generator_options",
)
_MODELING_MODES = {
    "create_complete_system_intent": "complete_system",
    "modify_model_intent": "modify_model",
}


# ---------------------------------------------------------------------------
# Rows -> requests
# ---------------------------------------------------------------------------

def load_cases(only: Optional[str] = None) -> List[dict]:
    rows, seen = [], set()
    for path in sorted(CASES_DIR.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path.name}:{number}: {error}")
            if row["id"] in seen:
                raise SystemExit(f"{path.name}:{number}: duplicate id {row['id']}")
            unknown = (set(row.get("expect", {})) | set(row.get("forbid", {}))) - set(SCORED_FIELDS) - {"plan"}
            if unknown or not row.get("expect"):
                raise SystemExit(f"{path.name}:{number}: {row['id']}: bad expect/forbid keys {sorted(unknown)}")
            seen.add(row["id"])
            row["file"] = path.stem
            if only is None or only in row["id"] or only == path.stem:
                rows.append(row)
    return rows


def _elements(names: List[str], element_type: str) -> dict:
    return {
        "elements": {f"e{i}": {"id": f"e{i}", "name": name, "type": element_type} for i, name in enumerate(names)},
        "relationships": {},
    }


def build_request(row: dict) -> AssistantRequest:
    workspace = row.get("workspace") or {}
    diagrams: Dict[str, list] = {}
    if workspace.get("classes"):
        diagrams["ClassDiagram"] = [{"model": _elements(workspace["classes"], "Class")}]
    for diagram_type, names in (workspace.get("diagrams") or {}).items():
        diagrams[diagram_type] = [{"model": _elements(names, "Element")}]
    for diagram_type, tabs in (workspace.get("tabs") or {}).items():
        element_type = "Class" if diagram_type == "ClassDiagram" else "Element"
        diagrams[diagram_type] = [
            {"title": title, "model": _elements(names, element_type)} for title, names in tabs.items()
        ]
    if workspace.get("gui_pages"):
        diagrams["GUINoCodeDiagram"] = [{"model": {"pages": [
            {"name": f"Page {i + 1}", "frames": [{"component": {"components": [{"type": "text"}]}}]}
            for i in range(workspace["gui_pages"])
        ]}}]
    change_target = workspace.get("change_target")
    if change_target not in (None, "app", "model"):
        raise SystemExit(f"{row['id']}: change_target must be 'app' or 'model', not {change_target!r}")
    return AssistantRequest(
        message=row["message"],
        attachments=[FileAttachment(filename=name, content_b64="") for name in row.get("files") or []],
        recent_history=list(row.get("history") or []),
        context=WorkspaceContext(
            active_diagram_type=workspace.get("active", "ClassDiagram"),
            project_snapshot={"id": "eval-project", "name": "EvalProject", "diagrams": diagrams},
            github_repo={"full_name": "eval/app", "has_code": True} if workspace.get("github_has_code") else None,
            trace_digest={"counts": {"artifacts": 12, "outOfDateLinks": 1}} if workspace.get("trace") else None,
            change_target=change_target,
        ),
    )


class _Session:
    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}

    def get(self, key, default=None):
        return self._store.get(key, default)

    def set(self, key, value):
        self._store[key] = value


def pending_flow(kind: Optional[str]) -> Optional[dict]:
    """The PENDING QUESTION block the classifier is shown for *kind*, built by
    the agent's own ``_pending_flow_context`` from the same dialog slots."""
    if not kind:
        return None
    session = _Session()
    name, _, generator = kind.partition(":")
    put = lambda slot, value: pending_dialogs.put(session, slot, value)  # noqa: E731
    if name in ("gui_choice", "gui_choice_failed"):
        put(pending_dialogs.PENDING_GUI_CHOICE, {
            "asked": True, pending_dialogs.AI_DESIGN_FAILED: name == "gui_choice_failed"})
    elif name in ("replace_confirm", "replace_confirm_tab", "destructive_confirm"):
        put(pending_dialogs.PENDING_COMPLETE_SYSTEM, {
            "can_add_tab": name == "replace_confirm_tab",
            "destructive_modify": name == "destructive_confirm",
            "asked": True,
        })
    elif name == "smart_confirm":
        put(pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS, "Build the app from the model.")
    elif name == "generator_menu":
        put(pending_dialogs.PENDING_GENERATOR_TYPE, "_awaiting_selection")
    elif name in ("generator_config", "generate_confirm") and generator:
        put(pending_dialogs.PENDING_GENERATOR_TYPE, generator)
        if name == "generate_confirm":
            put(pending_dialogs.PENDING_GENERATOR_CONFIG, {pending_dialogs.PLAN_GENERATION_CONFIRM_FLAG: True})
    context = uc._pending_flow_context(session)
    if context is None:
        raise SystemExit(f"unknown pending kind: {kind}")
    return context


# ---------------------------------------------------------------------------
# One classification, raw and final
# ---------------------------------------------------------------------------

_raw = threading.local()
_post_validate = uc._post_validate


def _capturing_post_validate(result, *args, **kwargs):
    _raw.verdict = copy.deepcopy(result)
    return _post_validate(result, *args, **kwargs)


def plan_steps(verdict: Any, request: AssistantRequest, row: dict) -> List[str]:
    """The steps the agent would run for *verdict*, as README's ``plan`` strings."""
    from orchestrator import plan_assistant_operations, verdict_targets

    if verdict.intent == "generation_intent":
        return [f"generation:{verdict.generator_type or verdict.generation_route}"]
    if verdict.intent not in _MODELING_MODES:
        return []
    operations = plan_assistant_operations(
        request=request,
        default_mode=_MODELING_MODES[verdict.intent],
        targets=verdict_targets(verdict, request, _MODELING_MODES[verdict.intent]),
        then_generate=verdict.then_generate,
        app_target_kind=verdict.target_kind or (row.get("remembered_target") or {}).get("kind"),
    )
    steps = [
        f"model:{op['diagramType']}" + (":modify" if op["mode"] == "modify_model" else "")
        if op["type"] == "model" else f"generation:{op['generatorType']}"
        for op in operations
    ]
    # The app update is offered after the plan's steps (execution.planning).
    return steps + ["generation:smart"] if verdict.then_generate == "smart" else steps


def classify(row: dict, provider: Any) -> Dict[str, dict]:
    request = build_request(row)
    workspace = row.get("workspace") or {}
    _raw.verdict = None
    final = uc.classify_message(
        request, provider, row.get("history") or None,
        recent_smart_gen=bool(row.get("recent_smart_gen") or workspace.get("github_has_code")),
        pending_flow=pending_flow(row.get("pending")),
        remembered_target=row.get("remembered_target"),
        conversation_language=row.get("conversation_language"),
        built_from_request=row.get("built_from"),
    )
    out = {}
    wants_plan = "plan" in row.get("expect", {}) or "plan" in row.get("forbid", {})
    for name, verdict in (("raw", _raw.verdict or final), ("final", final)):
        fields = {field: getattr(verdict, field, None) for field in SCORED_FIELDS}
        fields["reason"] = verdict.reason
        if wants_plan:
            try:
                fields["plan"] = plan_steps(verdict, request, row)
            except Exception as error:  # a planner crash is a failed row, not a failed run
                fields["plan"] = [f"error:{type(error).__name__}"]
        out[name] = fields
    return out


def passes(row: dict, fields: dict) -> bool:
    for key, accepted in row["expect"].items():
        value = fields.get(key)
        if key == "plan":
            alternatives = accepted if accepted and isinstance(accepted[0], list) else [accepted]
            if value not in alternatives:
                return False
        elif value not in accepted:
            return False
    for key, banned in (row.get("forbid") or {}).items():
        value = fields.get(key)
        if key == "plan":
            if set(value or []) & set(banned):
                return False
        elif value in banned:
            return False
    return True


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

def _read_key_file(path: str) -> None:
    """NAME=value lines (or one bare key line) into this process's environment."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if sep:
            os.environ[name.strip()] = value.strip().strip('"')
        else:
            os.environ["ANTHROPIC_API_KEY" if line.startswith("sk-ant") else "OPENAI_API_KEY"] = line.strip('"')


def make_provider(model: Optional[str]):
    """``(provider, model name)``: the server path with an OpenAI key, the
    user-key path with an Anthropic one."""
    from llm.model_config import MODEL_CLASSIFIER
    from llm.provider import LLMProvider

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY") and Path("config.yaml").exists():
        import yaml  # the agent's own config file, as a local run has it

        key = ((yaml.safe_load(Path("config.yaml").read_text()) or {}).get("nlp") or {}).get("openai", {}).get("api_key")
        if key and key != "your-api-key":
            os.environ["OPENAI_API_KEY"] = key
    if os.environ.get("OPENAI_API_KEY"):
        import openai

        class _Shared:
            client = openai.OpenAI()
            name = model or MODEL_CLASSIFIER

        return LLMProvider(_Shared(), model_name=_Shared.name), _Shared.name
    if os.environ.get("ANTHROPIC_API_KEY"):
        from llm.byok_config import BYOKConfig, current_byok

        from llm import byok

        config = BYOKConfig("anthropic", os.environ["ANTHROPIC_API_KEY"], model)
        current_byok.set(config)
        resolved = byok.resolve_model("anthropic", MODEL_CLASSIFIER, model)

        class _Unused:
            name = MODEL_CLASSIFIER

        provider = LLMProvider(_Unused(), model_name=MODEL_CLASSIFIER)
        provider.byok_config = config
        return provider, f"anthropic:{resolved}"
    raise SystemExit("Set OPENAI_API_KEY or ANTHROPIC_API_KEY (or pass --key-file).")


class OracleProvider:
    """Answers every row with its own label, so a failing row means the code
    after the classifier broke a correct verdict. No LLM call."""

    model_name = "oracle"

    def __init__(self) -> None:
        self.row = threading.local()

    def parse(self, **_kwargs):
        expect = self.row.value["expect"]
        forbid = self.row.value.get("forbid") or {}
        fields = {key: values[0] for key, values in expect.items() if key != "plan"}
        plan = expect.get("plan") or []
        plan = plan[0] if plan and isinstance(plan[0], list) else plan
        models = [step.split(":")[1] for step in plan if step.startswith("model:")]
        generators = [step.split(":")[1] for step in plan if step.startswith("generation:")]
        if models and "target_diagram_type" not in fields:  # what a correct verdict names
            if models == ["ClassDiagram", "GUINoCodeDiagram"] and "web_app" not in generators:
                # a GUI request: the planner adds the class diagram it needs
                fields["target_diagram_type"], fields["also_diagram_types"] = "GUINoCodeDiagram", []
            else:
                fields["target_diagram_type"] = models[0]
                fields["also_diagram_types"] = models[1:]
        if models and generators and generators[0] != "web_app":
            fields["then_generate"] = generators[0]
        if "web_app" in generators:
            fields.setdefault("target_kind", "web_app")
        if fields.get("intent") == "generation_intent" and generators and not models:
            fields.setdefault("generator_type", None if generators[0] == "smart" else generators[0])
        if fields.get("intent") == "generation_intent" and "generation_route" not in fields:
            routes = ["deterministic", "smart"] if fields.get("generator_type") else ["smart", "deterministic"]
            fields["generation_route"] = next(r for r in routes if r not in forbid.get("generation_route", []))
        if fields.get("generation_route") == "smart":
            fields.setdefault("generator_type", None)
            fields["refined_instructions"] = self.row.value["message"]
        return uc.UnifiedClassification(reason="oracle", **fields)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(rows: List[dict], results: Dict[str, List[dict]]) -> dict:
    score = {row["id"]: {
        side: sum(passes(row, run[side]) for run in results[row["id"]]) / len(results[row["id"]])
        for side in ("raw", "final")
    } for row in rows}

    def mean(selected: List[dict], side: str) -> float:
        return 100 * sum(score[r["id"]][side] for r in selected) / len(selected) if selected else 0.0

    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        groups[row["file"]].append(row)
    print(f"\n{'set':28} {'rows':>5} {'raw':>7} {'final':>7}")
    for name, selected in [("ALL", rows), *sorted(groups.items())]:
        print(f"{name:28} {len(selected):>5} {mean(selected, 'raw'):>6.1f}% {mean(selected, 'final'):>6.1f}%")
    for label, flag in (("seen in prompt", True), ("held out", False)):
        selected = [r for r in rows if bool(r.get("seen_in_prompt")) is flag]
        print(f"{label:28} {len(selected):>5} {mean(selected, 'raw'):>6.1f}% {mean(selected, 'final'):>6.1f}%")

    helped = [r for r in rows if score[r["id"]]["final"] > score[r["id"]]["raw"]]
    hurt = [r for r in rows if score[r["id"]]["final"] < score[r["id"]]["raw"]]
    for title, selected in (("guards FIXED the verdict", helped), ("guards BROKE the verdict", hurt)):
        print(f"\n{title}: {len(selected)}")
        for row in selected:
            print(f"  {row['id']}: {row['message'][:90]!r}")
    failing = [r for r in rows if score[r["id"]]["final"] < 1]
    print(f"\nrows not passing every repeat (final): {len(failing)}")
    for row in failing:
        got = results[row["id"]][-1]["final"]
        shown = {k: got.get(k) for k in {**row["expect"], **(row.get("forbid") or {})}}
        print(f"  {score[row['id']]['final']:.2f} {row['id']}: {row['message'][:70]!r}\n       got {shown} want {row['expect']}")
    return {"raw": mean(rows, "raw"), "final": mean(rows, "final"), "rows": score}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", help="a cases file name or a substring of row ids")
    parser.add_argument("--model", help="classifier model (default: the agent's classifier tier)")
    parser.add_argument("--key-file", help="file with OPENAI_API_KEY / ANTHROPIC_API_KEY lines")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", help="write every verdict to this JSON file")
    parser.add_argument("--dry-run", action="store_true", help="load and build every row, no LLM call")
    parser.add_argument("--oracle", action="store_true",
                        help="answer each row with its own label: what the code after the classifier breaks, no LLM call")
    parser.add_argument("--rescore", help="score the verdicts saved by --out against the current labels, no LLM call")
    args = parser.parse_args()

    rows = load_cases(args.only)
    for row in rows:
        build_request(row)
        pending_flow(row.get("pending"))
    print(f"{len(rows)} rows loaded from {CASES_DIR}")
    if args.dry_run:
        return
    if args.rescore:
        saved = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        rows = [row for row in rows if row["id"] in saved["results"]]
        print(f"rescoring {len(rows)} rows of {args.rescore} (model {saved['model']})")
        report(rows, saved["results"])
        return

    if args.oracle:
        rows = [row for row in rows if "intent" in row["expect"]]
        provider, model_name = OracleProvider(), "oracle"
    else:
        if args.key_file:
            _read_key_file(args.key_file)
        provider, model_name = make_provider(args.model)
    print(f"classifier model: {model_name}, repeats: {args.repeats}")
    uc._post_validate = _capturing_post_validate
    byok_config = getattr(provider, "byok_config", None)

    def run(row: dict) -> dict:
        if byok_config is not None:  # the context variable is per thread
            from llm.byok_config import current_byok
            current_byok.set(byok_config)
        if args.oracle:
            provider.row.value = row
        return classify(row, provider)

    results: Dict[str, List[dict]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in range(args.repeats):
            for row, verdicts in zip(rows, pool.map(run, rows)):
                results[row["id"]].append(verdicts)
    errors = sum(
        (run["final"]["reason"] or "").startswith("[classifier-error]")
        for runs in results.values() for run in runs
    )
    if errors:
        print(f"\nWARNING: {errors} classifier call(s) failed and were scored as fallback. Check the key and the log above.")
    summary = report(rows, results)
    summary["classifier_errors"] = errors
    if not args.oracle:
        summary["usage"] = provider.tracker.summary()
        print(f"\nLLM usage: {json.dumps(summary['usage'], default=str)}")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"model": model_name, "repeats": args.repeats, "summary": summary, "results": results},
            indent=1, default=str), encoding="utf-8")
        print(f"\nverdicts written to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
