"""NL-to-model scoreboard (E3): each spec's prose through the class-diagram
handler, the result scored against its hand model.

See README.md in this folder. Only ``--live`` calls a model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, List

from protocol.actions import Action
from tests.nl_model_eval import scorer

_PROBE = Path(__file__).resolve().parent.parent / "besser_contract_probe.py"


class BuildFailed(Exception):
    """The handler answered without a complete system."""


# ---------------------------------------------------------------------------
# One build
# ---------------------------------------------------------------------------

def build_with(llm, prose: str) -> dict:
    """The agent's ``systemSpec`` for *prose*, as a complete-system request
    builds it (no classifier, no history, no workspace)."""
    from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler

    result = ClassDiagramHandler(llm).generate_complete_system(prose, raw_request=prose)
    if result.get("action") != Action.INJECT_COMPLETE_SYSTEM:
        raise BuildFailed(f"{result.get('action')}: {result.get('message') or result.get('errorCode')}")
    return result["systemSpec"]


class _CannedLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def predict(self, prompt, **kwargs):
        return self.response


_COMPACT_KIND = {"Association": "assoc", "Composition": "comp", "Aggregation": "aggr", "Inheritance": "inher"}
_COMPACT_TYPE = {"String": "str", "Date": "date"}


def to_compact(model: dict) -> dict:
    """*model* written as the model answers when ``BESSER_AGENT_COMPACT_SPEC``
    is on (the default): the encoding ``COMPACT_ENCODING_RULES`` asks for."""
    def kind(cls):
        return "enum" if cls.get("isEnumeration") else "abstract" if cls.get("isAbstract") else ""

    return {
        "name": model["systemName"],
        "classes": [{"n": cls["className"], "m": [], "k": kind(cls), "a": [
            attr["name"] if cls.get("isEnumeration") else f"{attr['name']}: {_COMPACT_TYPE.get(attr['type'], attr['type'])}"
            for attr in cls["attributes"]]} for cls in model["classes"]],
        "rels": [{"f": rel["source"], "t": rel["target"], "k": _COMPACT_KIND[rel.get("type", "Association")],
                  "how_many_TARGET_for_one_SOURCE": rel.get("targetMultiplicity") or "",
                  "how_many_SOURCE_for_one_TARGET": rel.get("sourceMultiplicity") or "",
                  "l": rel.get("name") or "", "ls": rel.get("sourceRole") or "",
                  "ac": rel.get("associationClass") or ""} for rel in model["relationships"]],
        "ocl": [], "realizations": [],
    }


def replay_reference(spec: dict, compact: bool = True) -> dict:
    """The spec's hand model sent through the handler as if the model had
    answered with it: the live path minus the LLM. *compact* answers in the
    compact encoding the live path asks for by default (and expands it);
    False answers in the canonical shape (``BESSER_AGENT_COMPACT_SPEC=0``)."""
    import diagram_handlers.types.class_diagram_handler as module

    answer = to_compact(spec["reference"]) if compact else spec["reference"]
    saved = module.COMPACT_SPEC_ENABLED
    module.COMPACT_SPEC_ENABLED = compact
    try:
        return build_with(_CannedLLM(json.dumps(answer)), spec["prose"])
    finally:
        module.COMPACT_SPEC_ENABLED = saved


def make_live_llm():
    """The server path with ``OPENAI_API_KEY``, the user-key path with
    ``ANTHROPIC_API_KEY``. Model tiers come from ``llm.model_config``
    (``BESSER_AGENT_MODEL_*`` overrides them)."""
    from llm.model_config import MODEL_GENERATION_LARGE

    if os.environ.get("OPENAI_API_KEY"):
        import openai

        class _Shared:
            client = openai.OpenAI()
            name = MODEL_GENERATION_LARGE

        return _Shared(), f"openai:{MODEL_GENERATION_LARGE}"
    if os.environ.get("ANTHROPIC_API_KEY"):
        from llm.byok_config import BYOKConfig, current_byok

        current_byok.set(BYOKConfig("anthropic", os.environ["ANTHROPIC_API_KEY"], None))

        class _Unused:
            name = MODEL_GENERATION_LARGE

        return _Unused(), "anthropic"
    raise SystemExit("Set OPENAI_API_KEY or ANTHROPIC_API_KEY.")


# The probe's ``spec`` conversion leaves attributes out, so every enumeration
# reaches BESSER with no literals and an association class with no attribute
# looks isolated: these two checks cannot see the model through it.
_NOT_SEEN = ("Empty enumeration:", "Isolated class:")


def contract_report(model: dict, python: str, besser: str) -> dict:
    """BESSER's model-contract verdict on *model*, through
    ``tests/besser_contract_probe.py`` run by *python* with the checkout
    *besser* first on its path: errors, mandatory creation cycles, pairs
    connected twice, OCL. ``clean`` is None when that BESSER cannot answer;
    the warnings the conversion causes itself are listed under ``not_seen``."""
    proc = subprocess.run(
        [python, str(_PROBE), besser], input=json.dumps({"kind": "spec", "data": model}),
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    if proc.returncode != 0:
        return {"clean": False, "errors": [proc.stderr[-2000:]], "warnings": []}
    report = json.loads(proc.stdout)
    if "skip" in report:
        return {"clean": None, "errors": [report["skip"]], "warnings": []}
    validate = report["validate"]
    warnings = [w for w in validate["warnings"] if not w.startswith(_NOT_SEEN)] + report["ocl_warnings"]
    return {"clean": bool(validate["success"]) and not warnings, "errors": validate["errors"], "warnings": warnings,
            "not_seen": [w for w in validate["warnings"] if w.startswith(_NOT_SEEN)]}


# ---------------------------------------------------------------------------
# A round
# ---------------------------------------------------------------------------

def run_round(specs: List[dict], repeats: int, build: Callable[[str], dict],
              spent: Callable[[], float], max_usd: float,
              contract: Callable[[dict], dict] = None,
              on_row: Callable[[dict], None] = lambda row: None) -> List[dict]:
    """One row per (repeat, spec), planned before the first call. A call
    starts only while the spend so far plus the dearest build so far stays
    within *max_usd*; the rest are ``skipped_budget`` rows. Each row goes to
    *on_row* as soon as it is complete."""
    rows, dearest = [], 0.0
    for repeat in range(1, repeats + 1):
        for spec in specs:
            row = {"spec": spec["id"], "set": spec["set"], "held_out": spec["held_out"], "repeat": repeat}
            before = spent()
            if before + dearest > max_usd:
                rows.append({**row, "outcome": "skipped_budget", "cost_usd": 0.0})
                on_row(rows[-1])
                continue
            try:
                candidate = build(spec["prose"])
            except Exception as error:  # a failed build is a row, the round goes on
                row.update(outcome="error", error=f"{type(error).__name__}: {error}")
            else:
                row.update(outcome="scored", candidate=candidate,
                           **scorer.score(candidate, spec["reference"], spec.get("aliases")))
                if contract is not None:
                    try:
                        row["contract"] = contract(candidate)
                    except Exception as error:  # the build is paid for: keep it, the verdict is unknown
                        row["contract"] = {"clean": None, "errors": [f"{type(error).__name__}: {error}"],
                                           "warnings": []}
            row["cost_usd"] = spent() - before
            dearest = max(dearest, row["cost_usd"])
            rows.append(row)
            on_row(row)
    return rows


def rescore_rows(rows: List[dict], specs: Dict[str, dict]) -> List[dict]:
    """Saved rows scored again against the current hand models."""
    for row in rows:
        if row.get("candidate") is not None:
            spec = specs[row["spec"]]
            row.update(scorer.score(row["candidate"], spec["reference"], spec.get("aliases")))
    return rows


def summarize(rows: List[dict]) -> dict:
    """Means over the scored rows. The headline (mean score per set) and the
    held-out mean are withheld when any planned row was not scored."""
    scored = [row for row in rows if row["outcome"] == "scored"]
    summary = {
        "rows": len(rows), "scored": len(scored),
        "cost_usd": round(sum(row.get("cost_usd", 0.0) for row in rows), 4),
        "scored_mean_by_set": {s: round(mean(r["score"] for r in scored if r["set"] == s), 4)
                               for s in scorer.SETS if any(r["set"] == s for r in scored)},
        "components": {},
    }
    for name in scored[0]["components"] if scored else ():
        values = [r["components"][name] for r in scored if r["components"][name] is not None]
        if values:
            summary["components"][name] = round(mean(v.get("f1", v.get("accuracy")) for v in values), 4)
    checked = [r["contract"]["clean"] for r in scored if r.get("contract", {}).get("clean") is not None]
    if checked:
        summary["contract_clean_rate"] = f"{sum(checked)}/{len(checked)}"
    blocked = [f"{r['spec']} repeat {r['repeat']}: {r['outcome']}" for r in rows if r["outcome"] != "scored"]
    if blocked:
        summary.update(headline=None, held_out=None, withheld_because=blocked)
    else:
        held = [r["score"] for r in scored if r["held_out"]]
        summary.update(headline=summary["scored_mean_by_set"],
                       held_out=round(mean(held), 4) if held else None)
    return summary


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def calibrate(specs: List[dict], python: str = None, besser: str = None) -> int:
    """Reference, perturbations, equivalent rewrites, the replay through the
    handler and the second hand models, per spec. Returns the number of failures."""
    failures = 0
    for spec in specs:
        aliases = spec.get("aliases")
        problems = scorer.check_model(spec["reference"]) + scorer.check_aliases(spec["reference"], aliases)
        own = scorer.score(spec["reference"], spec["reference"], aliases)["score"]
        perturbed = {name: scorer.score(model, spec["reference"], aliases)["score"]
                     for name, perturb in scorer.PERTURBATIONS.items()
                     if (model := perturb(spec["reference"])) is not None}
        rewritten = [scorer.score(rewrite(spec["reference"]), spec["reference"], aliases)["score"]
                     for rewrite in scorer.EQUIVALENT_REWRITES.values()]
        replayed = min(scorer.score(replay_reference(spec, compact), spec["reference"], aliases)["score"]
                       for compact in (True, False))
        bad = problems or own != 1.0 or max(perturbed.values()) >= 1.0 or min(rewritten) != 1.0 or replayed != 1.0
        line = (f"{spec['id']:<26} {spec['set']} ref={own:.3f} replay={replayed:.3f} "
                f"perturbed={min(perturbed.values()):.3f}..{max(perturbed.values()):.3f} ({len(perturbed)})")
        if "alternate" in spec:
            line += f" ceiling={scorer.score(spec['alternate'], spec['reference'], aliases)['score']:.3f}"
        if python and besser:
            verdict = contract_report(spec["reference"], python, besser)
            line += f" contract={'clean' if verdict['clean'] else verdict}"
            bad = bad or not verdict["clean"]
        print(("FAIL " if bad else "ok   ") + line + (f" {problems}" if problems else ""))
        failures += bool(bad)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="a set (s45, s55) or a substring of spec ids")
    parser.add_argument("--dry-run", action="store_true", help="load and check every spec, no LLM call")
    parser.add_argument("--calibrate", action="store_true",
                        help="reference, perturbations, rewrites, replay and ceilings per spec, no LLM call")
    parser.add_argument("--besser-python", help="--calibrate/--live: a Python that has BESSER's dependencies")
    parser.add_argument("--besser", help="--calibrate/--live: the BESSER checkout for the model-contract check")
    parser.add_argument("--live", action="store_true", help="build every spec with the real model (paid calls)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-usd", type=float, default=10.0, help="--live: no call starts past this spend")
    parser.add_argument("--out", help="--live: write one JSON row per build to this file")
    parser.add_argument("--rescore", help="score the rows saved by --out against the current hand models")
    args = parser.parse_args()
    specs = scorer.load_specs(args.only)

    if args.rescore:
        rows = [json.loads(line) for line in Path(args.rescore).read_text(encoding="utf-8").splitlines() if line]
        print(json.dumps(summarize(rescore_rows(rows, {s["id"]: s for s in scorer.load_specs()})), indent=1))
        return 0
    if args.dry_run:
        bad = {spec["id"]: scorer.check_model(spec["reference"]) + scorer.check_aliases(
            spec["reference"], spec.get("aliases")) for spec in specs}
        bad = {key: value for key, value in bad.items() if value}
        print(f"{len(specs)} specs, {len(bad)} with problems" + (f": {json.dumps(bad, indent=1)}" if bad else ""))
        return 1 if bad else 0
    if args.calibrate:
        failures = calibrate(specs, args.besser_python, args.besser)
        print(f"\n{len(specs) - failures} of {len(specs)} specs calibrated")
        return 1 if failures else 0
    if not args.live:
        parser.error("choose --dry-run, --calibrate, --live or --rescore")

    from llm.tracking import get_tracker

    llm, model_name = make_live_llm()
    contract = None
    if args.besser_python and args.besser:
        contract = lambda model: contract_report(model, args.besser_python, args.besser)  # noqa: E731
    print(f"model: {model_name}, specs: {len(specs)}, repeats: {args.repeats}, cap: ${args.max_usd}")
    out = open(args.out, "w", encoding="utf-8") if args.out else None

    def write(row):
        if out is not None:
            out.write(json.dumps(row, default=str) + "\n")
            out.flush()

    try:
        rows = run_round(specs, args.repeats, lambda prose: build_with(llm, prose),
                         lambda: get_tracker().summary()["estimated_cost_usd"], args.max_usd, contract, write)
    finally:
        if out is not None:
            out.close()
            print(f"rows written to {args.out}")
    summary = summarize(rows)
    summary["usage"] = get_tracker().summary()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
