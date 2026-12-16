"""The NL-to-model corpus (E3) and its structural scorer, calibrated offline.

A score means something only when the scorer is calibrated: the reference
model of a specification scores 1.0, every seeded defect (a perturbation)
scores lower, and a rewrite that changes nothing in the model (order, case,
the direction an association is written in) keeps 1.0. The replay sends each
reference through ``ClassDiagramHandler.generate_complete_system`` with a
canned model, the live path minus the LLM, so a guard that damages a correct
model shows up here and not in a paid round. No test here calls a model.
"""

import os

import pytest

from tests.nl_model_eval import run, scorer

SPECS = scorer.load_specs()
_IDS = [spec["id"] for spec in SPECS]


# -- the corpus ---------------------------------------------------------------
def test_the_corpus_is_the_ten_spec_cut_and_twenty_more():
    assert len(SPECS) == 30
    assert len(set(_IDS)) == 30
    first = [spec for spec in SPECS if spec["set"] == "s45"]
    extension = [spec for spec in SPECS if spec["set"] == "s55"]
    assert len(first) == 10 and len(extension) == 20
    assert not any(spec["held_out"] for spec in first)
    assert sum(spec["held_out"] for spec in extension) == 19


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_every_hand_model_is_a_valid_class_diagram(spec):
    assert spec["prose"].strip()
    assert scorer.check_model(spec["reference"]) == []
    if "alternate" in spec:
        assert scorer.check_model(spec["alternate"]) == []


def test_check_model_names_what_is_wrong():
    model = {"systemName": "S", "classes": [
        {"className": "Book", "attributes": [{"name": "shelfRef", "type": "Shelf"}]},
        {"className": "Book", "attributes": []},
    ], "relationships": [
        {"type": "Association", "source": "Book", "target": "Ghost",
         "sourceMultiplicity": "0..*", "targetMultiplicity": "1", "name": "ghost", "sourceRole": "books"},
    ]}
    problems = scorer.check_model(model)
    assert any("Book" in p and "twice" in p for p in problems)
    assert any("Ghost" in p for p in problems)
    assert any("shelfRef" in p for p in problems)


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_every_alias_names_a_reference_element(spec):
    assert scorer.check_aliases(spec["reference"], spec.get("aliases")) == []


def test_check_aliases_refuses_a_stale_or_colliding_alias():
    """An alias with a stale key matches nothing, and one that names another
    reference element merges two elements into one on both sides, so the
    reference still scores 1.0 against itself and nothing else shows it."""
    reference = {"classes": [
        {"className": "Plan", "attributes": [{"name": "price", "type": "float"}, {"name": "fee", "type": "float"}]},
        {"className": "Membership", "attributes": []},
    ], "relationships": []}
    aliases = {"Plan": ["Membership"], "Plan.price": ["fee"], "Plan.cost": ["amount"], "Tier": ["Level"]}
    problems = scorer.check_aliases(reference, aliases)
    assert any("Membership" in p for p in problems)
    assert any("fee" in p for p in problems)
    assert any("Plan.cost" in p for p in problems)
    assert any("Tier" in p for p in problems)
    merged = scorer.score(reference, reference, {"Plan": ["Membership"]})
    assert merged["score"] == 1.0  # why the check is needed: the merge is invisible to the score


def test_the_corpus_exercises_every_kind_of_defect():
    """Each perturbation needs enough specs to apply to, or its row in the
    calibration proves little."""
    applied = {name: 0 for name in scorer.PERTURBATIONS}
    for spec in SPECS:
        for name, perturb in scorer.PERTURBATIONS.items():
            if perturb(spec["reference"]) is not None:
                applied[name] += 1
    assert min(applied.values()) >= 4, applied


# -- calibration --------------------------------------------------------------
@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_the_reference_scores_one(spec):
    result = scorer.score(spec["reference"], spec["reference"], spec.get("aliases"))
    assert result["score"] == 1.0, result


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_every_perturbation_scores_lower(spec):
    scored = 0
    for name, perturb in scorer.PERTURBATIONS.items():
        candidate = perturb(spec["reference"])
        if candidate is None:
            continue
        result = scorer.score(candidate, spec["reference"], spec.get("aliases"))
        assert result["score"] < 1.0, (name, result)
        scored += 1
    assert scored >= 7


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_an_equivalent_rewrite_keeps_one(spec):
    for name, rewrite in scorer.EQUIVALENT_REWRITES.items():
        result = scorer.score(rewrite(spec["reference"]), spec["reference"], spec.get("aliases"))
        assert result["score"] == 1.0, (name, result)


def test_aliases_and_a_contained_name_match():
    reference = {"classes": [
        {"className": "Customer", "attributes": [
            {"name": "email", "type": "String"}, {"name": "phone", "type": "String"}]},
    ], "relationships": []}
    candidate = {"classes": [
        {"className": "Client", "attributes": [
            {"name": "emailAddress", "type": "str"}, {"name": "phone_number", "type": "String"}]},
    ], "relationships": []}
    assert scorer.score(candidate, reference)["score"] < 1.0
    assert scorer.score(candidate, reference, {"Customer": ["Client"]})["score"] == 1.0


def test_an_ambiguous_contained_name_does_not_match():
    reference = {"classes": [{"className": "Person", "attributes": [
        {"name": "name", "type": "String"}]}], "relationships": []}
    candidate = {"classes": [{"className": "Person", "attributes": [
        {"name": "firstName", "type": "String"}, {"name": "lastName", "type": "String"}]}],
        "relationships": []}
    components = scorer.score(candidate, reference)["components"]
    assert components["attributes"]["recall"] == 0.0


def test_two_hand_models_bound_the_ceiling():
    """A second correct hand model scores below 1.0: the scorer rewards one
    reading of the prose. The calibration report prints these ceilings."""
    alternates = [spec for spec in SPECS if "alternate" in spec]
    assert len(alternates) >= 2
    for spec in alternates:
        result = scorer.score(spec["alternate"], spec["reference"], spec.get("aliases"))
        assert 0.0 < result["score"] < 1.0, (spec["id"], result)


# -- the live path minus the model ---------------------------------------------
@pytest.mark.parametrize("compact", [True, False], ids=["compact", "canonical"])
@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_the_reference_survives_the_agents_build_path(spec, compact):
    """Both encodings: the compact one is what the live path asks for by
    default, so a defect in its expansion shows only there."""
    candidate = run.replay_reference(spec, compact)
    result = scorer.score(candidate, spec["reference"], spec.get("aliases"))
    assert result["score"] == 1.0, result["diff"]


# -- the runner ---------------------------------------------------------------
def test_a_round_stops_at_its_spend_cap_and_withholds_the_headline():
    """A build starts only when the spend so far plus the dearest build so
    far fits the cap: 0 + 0, then 0.6 + 0.6 fit 1.3; 1.2 + 0.6 does not."""
    specs = SPECS[:3]
    spent = [0.0]

    def build(prose):
        spent[0] += 0.6
        return next(s for s in specs if s["prose"] == prose)["reference"]

    rows = run.run_round(specs, repeats=1, build=build, spent=lambda: spent[0], max_usd=1.3)
    assert [row["outcome"] for row in rows] == ["scored", "scored", "skipped_budget"]
    assert [round(row["cost_usd"], 2) for row in rows[:2]] == [0.6, 0.6]
    summary = run.summarize(rows)
    assert summary["headline"] is None
    assert "skipped_budget" in summary["withheld_because"][0]


def test_a_build_error_is_a_row_not_a_crash():
    specs = SPECS[:2]

    def build(prose):
        if prose == specs[0]["prose"]:
            raise run.BuildFailed("the handler answered with an error reply")
        return specs[1]["reference"]

    rows = run.run_round(specs, repeats=2, build=build, spent=lambda: 0.0, max_usd=10.0)
    assert [(row["spec"], row["repeat"], row["outcome"]) for row in rows] == [
        (specs[0]["id"], 1, "error"), (specs[1]["id"], 1, "scored"),
        (specs[0]["id"], 2, "error"), (specs[1]["id"], 2, "scored"),
    ]
    assert run.summarize(rows)["headline"] is None


def test_a_failed_contract_check_does_not_end_the_round():
    """The contract check runs after a paid build: a BESSER subprocess that
    times out or prints no JSON is recorded on the row, not raised."""
    specs = SPECS[:2]

    def contract(model):
        raise TimeoutError("the probe did not answer")

    rows = run.run_round(specs, repeats=1, build=lambda prose: next(
        s for s in specs if s["prose"] == prose)["reference"], spent=lambda: 0.0, max_usd=10.0,
        contract=contract)
    assert [row["outcome"] for row in rows] == ["scored", "scored"]
    assert rows[0]["contract"]["clean"] is None
    assert "TimeoutError" in rows[0]["contract"]["errors"][0]


def test_each_row_is_handed_on_before_the_next_build():
    """``--out`` writes rows as they come, so an interrupted round keeps the
    builds it already paid for."""
    specs = SPECS[:2]
    seen = []

    def build(prose):
        if prose == specs[1]["prose"]:
            raise KeyboardInterrupt
        return specs[0]["reference"]

    with pytest.raises(KeyboardInterrupt):
        run.run_round(specs, repeats=1, build=build, spent=lambda: 0.0, max_usd=10.0, on_row=seen.append)
    assert [(row["spec"], row["outcome"]) for row in seen] == [(specs[0]["id"], "scored")]


def test_a_complete_round_has_a_headline_per_set():
    specs = [next(s for s in SPECS if s["set"] == "s45"), next(s for s in SPECS if s["held_out"])]
    rows = run.run_round(specs, repeats=1, build=lambda prose: next(
        s for s in specs if s["prose"] == prose)["reference"], spent=lambda: 0.0, max_usd=10.0)
    summary = run.summarize(rows)
    assert summary["headline"] == {"s45": 1.0, "s55": 1.0}
    assert summary["held_out"] == 1.0


def test_rescoring_reads_the_saved_candidate():
    spec = SPECS[0]
    row = {"spec": spec["id"], "repeat": 1, "outcome": "scored", "candidate": scorer.PERTURBATIONS["drop_class"](
        spec["reference"])}
    rescored = run.rescore_rows([row], {spec["id"]: spec})
    assert rescored[0]["score"] < 1.0


_BESSER = pytest.mark.skipif(
    not (os.environ.get("NL_EVAL_BESSER_PYTHON") and os.environ.get("NL_EVAL_BESSER")),
    reason="set NL_EVAL_BESSER_PYTHON and NL_EVAL_BESSER to check against a BESSER checkout")


@_BESSER
@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_every_reference_passes_the_besser_model_contract(spec):
    report = run.contract_report(spec["reference"], os.environ["NL_EVAL_BESSER_PYTHON"],
                                 os.environ["NL_EVAL_BESSER"])
    assert report["clean"], report


@_BESSER
def test_the_contract_check_sees_a_mandatory_cycle():
    """The check that calls the hand models clean refuses a seeded defect:
    a shelf that needs a book while every book needs its shelf."""
    spec = next(s for s in SPECS if s["id"] == "library-catalogue")
    model = scorer.PERTURBATIONS["drop_enumeration"](spec["reference"])
    rel = next(r for r in model["relationships"] if r["target"] == "Shelf")
    rel["sourceMultiplicity"] = "1..*"
    report = run.contract_report(model, os.environ["NL_EVAL_BESSER_PYTHON"], os.environ["NL_EVAL_BESSER"])
    assert report["clean"] is False
    assert any("Mandatory creation cycle" in w for w in report["warnings"]), report
