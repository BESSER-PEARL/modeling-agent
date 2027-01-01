---
name: verify
description: Verify a modeling-agent change end to end before calling it done - targeted tests, the CI gates, the free routing checks, and a real WebSocket turn against a running agent, with one case that should be refused. Use after any code change and before opening a PR.
---

# Verify a change

The unit tests stub the LLM, so they pass while the agent does not start, or while a real reply never reaches the
editor. For each change: run the checks below, send the agent a real message, try one that should be refused, and
show the output.

**Paid steps are marked. Ask before running them;** everything else is free.

## 1. Environment

```bash
python -m venv venv && source venv/bin/activate          # 3.11 (CI) or 3.12
pip install -r requirements-dev.txt
pip install --no-deps governancedsl==0.1.1
pip install --no-deps -e .
```

## 2. Static gates (what CI runs, seconds)

```bash
ruff check src patches modeling_agent.py
lint-imports
```

## 3. Tests, narrowest first

```bash
python -m pytest tests/<file for the changed module> -q
python -m pytest tests -q --tb=short --ignore=tests/live          # whole suite, about 2 minutes
```

The contract tests compare the agent with BESSER and the editor. They **skip** without those checkouts, and CI fails
on a skip, so after a change to diagrams, specs, prices or follow-up headings run them with both. Use an up-to-date
`development` and `develop`; the editor checkout needs its `node_modules`.

```bash
export BESSER_CHECKOUT=<BESSER checkout> EDITOR_CHECKOUT=<editor checkout> PYTHONPATH=<BESSER checkout>
python -m pytest tests/test_followup_contract.py tests/test_token_tracker.py tests/test_editor_contract.py \
  tests/test_dual_editor_compat.py tests/test_component_backend_contract.py tests/test_hotel_model_contract.py -q -rs
```

## 4. Routing changes

```bash
python tests/routing_eval/run.py --dry-run       # every row loads
python tests/routing_eval/run.py --oracle        # the code after the classifier, given the right verdict
```
Neither calls a model, so neither shows whether the classifier got better. **Paid:** `--repeats 3 --out run.json`
does; compare its totals with a run on `develop`.

## 5. Talk to a running agent

Start it **on its own port**, with no reachable model so that nothing can be billed. When the port is taken the
process logs `Address already in use` and stays up, and your messages go to the other agent.

```bash
sed 's/port: 8765/port: 8799/' config_example.yaml > config.yaml            # gitignored
OPENAI_API_KEY=not-a-key OPENAI_BASE_URL=http://127.0.0.1:9/v1 python modeling_agent.py    # in the background
```

```bash
export AGENT_WS_URL=ws://localhost:8799
python .claude/skills/verify/send.py --event generator_result          # "Your database schema is generated ..."
python .claude/skills/verify/send.py "create a class diagram for a library"
AGENT_WS_ORIGIN=https://evil.example python .claude/skills/verify/send.py "hi"        # must be refused: HTTP 403
```
Without a model the second one must answer "The AI service is temporarily unavailable" within seconds, not hang.
`send.py` exits 0 on any reply, that one included: read the text. The agent's log has the tracebacks.

**Paid:** with a real key in `config.yaml` and no `OPENAI_BASE_URL`, the same commands show what the user gets, and
`python tests/live/probe_smoke.py` checks the critical behaviours. The first start with a real key also embeds the
UML specification. Needed for a change to a prompt, a schema or a model: nothing above can see those.

Stop the agent and remove `config.yaml` when done.

## Report

State which commands ran and their result lines, what you sent and what came back, and anything you skipped (and
why), above all the paid steps. Name any step that was slow or flaky so it can be fixed here.
