# NL-to-model scoreboard (E3)

Thirty written descriptions of an application, each with a hand model of the
class diagram it states, and a scorer that compares the agent's diagram with
that model. It answers one question before an end-to-end failure is blamed on
code generation: was the model the agent built from the words right?

`run.py` calls `ClassDiagramHandler.generate_complete_system(prose,
raw_request=prose)` directly: no classifier, no WebSocket, no history, no
workspace. Every guard the handler runs after the model answers is included.

## Run

```bash
python -m tests.nl_model_eval.run --dry-run      # every hand model is a valid class diagram, no LLM call
python -m tests.nl_model_eval.run --calibrate    # per spec: reference, perturbations, rewrites, replay, ceiling; no LLM call
python -m tests.nl_model_eval.run --calibrate \
  --besser-python <python with BESSER's dependencies> --besser <BESSER checkout>   # plus BESSER's model-contract check per hand model
```

The live round (paid calls; the model tiers are the agent's own,
`BESSER_AGENT_MODEL_*` overrides them):

```bash
OPENAI_API_KEY=... python -m tests.nl_model_eval.run --live --repeats 1 --max-usd 10 --out nl-round-1.jsonl
```

`ANTHROPIC_API_KEY` instead takes the user-key path. Add `--besser-python`
and `--besser` to record BESSER's contract verdict on each built diagram, and
`--only s45` (or `s55`, or an id substring) for a subset.
`--rescore nl-round-1.jsonl` scores saved rows again after a hand model or
the scorer changes, without a call.

`pytest tests/test_nl_model_eval.py` runs the calibration. Set
`NL_EVAL_BESSER_PYTHON` and `NL_EVAL_BESSER` to add the contract checks.

## A spec

One JSON file per spec in `specs/`, named by its id:

| Field | Meaning |
|---|---|
| `id` | Kebab-case, the file name. |
| `set` | `s45`: the first cut of 10. `s55`: the 20 added to it. |
| `held_out` | `true`: never used to tune a prompt or a guard. 19 of the 20 `s55` specs; `hotel-booking` is the exception (its prose is `tests/live/hotel_prompt.txt`, already used in tuning). |
| `source` | Where the prose and the hand model come from. |
| `prose` | Exactly what a user would type. |
| `reference` | The hand model, as the agent's `SystemClassSpec` (`systemSpec` of `inject_complete_system`). |
| `aliases` | Other names the prose allows: `"Customer": ["Client"]` for a class or enumeration, `"Customer.email": ["emailAddress"]` for an attribute. |
| `alternate` | Optional: a second correct hand model, to show the ceiling. |

A hand model states what the prose states and nothing more. It names both
ends of every association, connects a pair of classes at most once, has no
mandatory creation cycle, and names identifiers as the prose does (the
handler strips a surrogate `id`). `scorer.check_model` checks the shape;
BESSER's contract check (`--besser`) checks the rest. `scorer.check_aliases`
checks that each alias key names a reference class or attribute and that no
alternative is another reference element (that would merge the two, and the
reference would still score 1.0).

## The score

Names are compared lower-case with everything but letters and digits removed
(`orderDate`, `order_date` and `ORDERDATE` are one name), then through the
spec's aliases. An attribute the reference names may also match a candidate
name that contains it, or that it contains, when exactly one name on each side
reads that way (`phone` and `phoneNumber`; `name` does not match `firstName`
beside `lastName`).

| Component | Items |
|---|---|
| `classes` | F1 over class names (not enumerations). |
| `attributes` | F1 over (class, attribute) of the classes both have. |
| `attribute_types` | Share of matched attributes with the same type family (`String`/`str`, `int`/`integer`, `float`/`double`, `bool`/`boolean`, `Date`, `datetime`, or the enumeration). |
| `associations` | F1 over the pairs of classes associations connect (composition and aggregation included). |
| `association_ends` | Per matched association, the share of its two end multiplicities and its kind that agree (kind: association or aggregation, composition with the same whole, the same association class). |
| `generalizations` | F1 over (subclass, superclass). |
| `enumerations` | F1 over enumeration names and (enumeration, literal). |

The score is the mean of the components that apply: an F1 when either side
has items, an accuracy when items matched. A candidate that adds what the
prose does not state loses precision. Methods, OCL constraints, role names,
abstractness and visibility are not scored.

## Calibration

- The hand model scores 1.0 against itself.
- Each perturbation that applies scores lower (`scorer.PERTURBATIONS`: drop,
  rename or add a class; drop or retype an attribute; drop an association or
  change a multiplicity; invert a generalization; drop an enumeration or a
  literal; turn a composition into an association; detach an association
  class). Each applies to at least 4 specs, and at least 7 apply to each spec.
- Rewrites that change nothing in the model keep 1.0
  (`scorer.EQUIVALENT_REWRITES`: order, snake case, type spellings,
  associations written in the other direction).
- The replay: each hand model sent through the handler as if the model had
  answered with it still scores 1.0, once in the compact encoding the live
  path asks for by default (`run.to_compact`, expanded by the handler) and
  once in the canonical shape (`BESSER_AGENT_COMPACT_SPEC=0`). A guard or an
  expansion step that damages a correct model fails here, not in a paid round.
- The ceiling: `clinic-appointments` and `university-enrollment` carry a
  second correct hand model (a `Person` superclass; enrollment as a class with
  two associations instead of an association class). They score 0.808 and
  0.900: a correct diagram that reads the prose another way does not score
  1.0, so a live mean is read against these, not against 1.0.

At the time of writing every perturbation scores between 0.510 and 0.997,
and all 30 hand models pass BESSER's contract check (errors, mandatory
creation cycles, pairs connected twice, OCL). The probe's `spec` conversion
leaves attributes out, so its "Empty enumeration" and "Isolated class"
warnings are listed as `not_seen` and do not count.

## A live round

One row per (repeat, spec) is planned before the first call. A call starts
only while the spend so far plus the dearest build so far stays within
`--max-usd`; the rest are `skipped_budget` rows. A build that fails is an
`error` row and the round goes on. The headline (mean score per set) and the
held-out mean are withheld when any planned row was not scored. A contract
check that fails (a timeout, no JSON) leaves `contract.clean` unknown on the
row. `--out` gets each row as soon as it is complete, so an interrupted round
keeps the builds it paid for. Each row keeps
the built `candidate`, its score, components and diff (`missing`, `extra`),
and its cost from the agent's token tracker.

Not covered here: whether the built model boots as a generated application
(the plan's "downstream boot").
