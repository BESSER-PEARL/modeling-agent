"""llmUsage: the totals of a turn's LLM calls on its terminal replies.

The editor records the assistant's turn as an LLM tool call; without these
totals it named a hardcoded model. Every LLM call records through
TokenTracker.record, every reply leaves through session_helpers._send_to_session:
the turn is summed at the first and stamped at the second.
"""
import contextvars
import json
import threading

import pytest

from app import state_bodies
from conversation import session_helpers
from llm import byok_config, tracking
from llm.byok_config import BYOKConfig
from llm.provider import LLMProvider
from llm.tracking import get_tracker
from llm.tracking.turn_usage import TurnUsage
from protocol.actions import Action, assistant_message, show_trace
from tests.conftest import FakeLLM, FakeSession


def _session(turn_id=None) -> FakeSession:
    payload = {"action": "user_message", "protocolVersion": "2.0", "message": "describe my model",
               "context": {"activeDiagramType": "ClassDiagram"}, "sessionId": "s-usage"}
    if turn_id:
        payload["turnId"] = turn_id
    return FakeSession(payload)


def _frames(session):
    return [json.loads(r) for r in session.replies]


def _base(usage):
    """The four fields llmUsage has always had."""
    return {key: usage[key] for key in ("model", "provider", "inputTokens", "outputTokens")}


# --- TurnUsage ---------------------------------------------------------------------

def test_no_call_no_usage():
    assert TurnUsage("t").snapshot() is None


def test_totals_are_named_after_the_model_that_used_most():
    usage = TurnUsage("t")
    usage.add(900, 40, model="gpt-6-luna", provider="openai")        # the classifier
    usage.add(3000, 1200, model="gpt-6-sol", provider="openai")      # the answer
    usage.add(200, 60, model="gpt-6-luna", provider="openai")        # a translation
    assert _base(usage.snapshot()) == {"model": "gpt-6-sol", "provider": "openai",
                                "inputTokens": 4100, "outputTokens": 1300}


def test_a_tie_keeps_the_first_model():
    usage = TurnUsage("t")
    usage.add(10, 0, model="a", provider="openai")
    usage.add(0, 10, model="b", provider="openai")
    assert usage.snapshot()["model"] == "a"


def test_the_same_event_keeps_its_turn_and_a_new_one_starts_fresh():
    first = tracking.begin_turn(1)
    assert tracking.begin_turn(1) is first
    second = tracking.begin_turn(2)
    assert second is not first and tracking.current_turn() is second


# --- Recording ---------------------------------------------------------------------

def test_every_recorded_call_counts_in_the_open_turn():
    tracking.begin_turn("evt")
    get_tracker().record(prompt_tokens=120, completion_tokens=30, model="gpt-6-luna")
    get_tracker().record_from_usage(type("U", (), {"prompt_tokens": 80, "completion_tokens": 20})(),
                                    model="gpt-6-luna")
    assert _base(tracking.current_turn().snapshot()) == {"model": "gpt-6-luna", "provider": "openai",
                                                  "inputTokens": 200, "outputTokens": 50}


def test_without_an_open_turn_nothing_is_kept():
    get_tracker().record(prompt_tokens=120, completion_tokens=30, model="gpt-6-luna")
    assert tracking.current_turn() is None


def test_a_users_key_reports_its_provider():
    tracking.begin_turn("evt")
    token = byok_config.current_byok.set(BYOKConfig(provider="anthropic", api_key="sk-x"))
    try:
        get_tracker().record(prompt_tokens=10, completion_tokens=5, model="claude-sonnet-5-5")
    finally:
        byok_config.current_byok.reset(token)
    assert tracking.current_turn().snapshot()["provider"] == "anthropic"


def test_a_call_through_the_provider_is_counted():
    tracking.begin_turn("evt")
    LLMProvider(FakeLLM("an answer of some length"), "gpt-6-luna").complete("a prompt " * 10)
    snapshot = tracking.current_turn().snapshot()
    assert snapshot["model"] == "gpt-6-luna" and snapshot["inputTokens"] > 0


def test_a_pool_thread_with_the_turns_context_counts_in_it():
    # A parallel plan runs its groups in pool threads that copy the request's context.
    tracking.begin_turn("evt")
    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(
        get_tracker().record,), kwargs={"prompt_tokens": 7, "completion_tokens": 3, "model": "m"})
    worker.start()
    worker.join()
    assert tracking.current_turn().snapshot()["inputTokens"] == 7


# --- Stamping at the reply choke point ---------------------------------------------

def _with_usage(session):
    session_helpers.begin_turn_usage(session)
    get_tracker().record(prompt_tokens=1000, completion_tokens=250, model="gpt-6-luna")


USAGE = {"model": "gpt-6-luna", "provider": "openai", "inputTokens": 1000, "outputTokens": 250}


def test_a_terminal_reply_carries_the_turns_usage():
    session = _session()
    _with_usage(session)
    session_helpers.reply_message(session, "Your model has one class, Book.")
    sent = _frames(session)[0]
    assert sent["message"] == "Your model has one class, Book." and _base(sent["llmUsage"]) == USAGE


def test_a_stream_stamps_its_done_frame_only():
    session = _session()
    _with_usage(session)
    stream_id = session_helpers.reply_stream_start(session)
    session_helpers.reply_stream_chunk(session, "Hello.", stream_id)
    session_helpers.reply_progress(session, "working")
    session_helpers.reply_stream_done(session, stream_id, "Hello.")
    frames = _frames(session)
    assert [f["action"] for f in frames] == ["stream_start", "stream_chunk", "progress", "stream_done"]
    assert [("llmUsage" in f) for f in frames] == [False, False, False, True]


@pytest.mark.parametrize("payload", [
    show_trace("lineage", "Open", "a1"),
    {"action": Action.INJECT_COMPLETE_SYSTEM, "systemSpec": {}, "diagramType": "ClassDiagram", "message": "Built"},
    {"action": Action.AGENT_ERROR, "code": "x", "message": "failed"},
    {"action": Action.TRIGGER_GENERATOR, "generatorType": "sql", "message": "Generating"},
])
def test_every_terminal_action_is_stamped(payload):
    session = _session()
    _with_usage(session)
    session_helpers.reply_payload(session, payload)
    assert _base(_frames(session)[0]["llmUsage"]) == USAGE


def test_a_later_reply_carries_the_totals_so_far():
    session = _session()
    _with_usage(session)
    session_helpers.reply_message(session, "Building it now.")
    get_tracker().record(prompt_tokens=500, completion_tokens=50, model="gpt-6-sol")
    session_helpers.reply_payload(session, assistant_message("Done."))
    first, last = (f["llmUsage"] for f in _frames(session))
    assert first["inputTokens"] == 1000
    assert _base(last) == {"model": "gpt-6-luna", "provider": "openai", "inputTokens": 1500, "outputTokens": 300}


def test_no_llm_call_no_field():
    session = _session()
    session_helpers.begin_turn_usage(session)
    session_helpers.reply_message(session, "Hi!")
    assert "llmUsage" not in _frames(session)[0]


def test_no_open_turn_no_field():
    session = _session()
    get_tracker().record(prompt_tokens=10, completion_tokens=5, model="m")
    session_helpers.reply_message(session, "Hi!")
    assert _frames(session)[0] == {"action": "assistant_message", "message": "Hi!"}


def test_the_field_rides_along_with_the_turn_stamps_and_replays_as_sent():
    session = _session(turn_id="t-9")
    _with_usage(session)
    session_helpers.reply_message(session, "Your model has one class.")
    sent = _frames(session)[0]
    assert sent["turnId"] == "t-9" and _base(sent["llmUsage"]) == USAGE
    replay = FakeSession({**session.event.json, "action": "replay_last_response", "appliedSeqs": []})
    session_helpers.replay_last_reply(replay, state_bodies.parse_assistant_request(replay))
    assert json.loads(replay.replies[0]) == sent


def test_the_transition_hook_opens_the_turn_before_the_classifier(monkeypatch):
    session = _session()

    def classify(s, request, provider, answer_verdict=None):
        get_tracker().record(prompt_tokens=900, completion_tokens=40, model="gpt-6-luna")
        return type("V", (), {"intent": "describe_model_intent", "generation_route": None,
                              "generator_type": None, "reason": "r"})()

    monkeypatch.setattr(state_bodies, "get_or_classify", classify)
    assert state_bodies._ensure_unified_classification(session) is False
    # The state body of the same event keeps the turn the hook opened.
    session_helpers.begin_turn_usage(session)
    get_tracker().record(prompt_tokens=100, completion_tokens=200, model="gpt-6-sol")
    session_helpers.reply_message(session, "Book has a title.")
    assert _base(_frames(session)[0]["llmUsage"]) == {"model": "gpt-6-luna", "provider": "openai",
                                                "inputTokens": 1000, "outputTokens": 240}


def test_the_next_event_starts_from_zero():
    session = _session()
    _with_usage(session)
    session.event = _session().event
    session_helpers.begin_turn_usage(session)
    session_helpers.reply_message(session, "Hi again!")
    assert "llmUsage" not in _frames(session)[0]


# --- Turn identity: never id() ------------------------------------------------------

class _Event:
    """A stand-in for BAF's event objects (they take weak references)."""


def test_a_new_event_at_a_freed_events_address_starts_from_zero():
    # CPython reuses the id of a freed object: keyed on id(event), the next
    # event would inherit the finished turn's totals. Probe until it happens.
    import gc
    from types import SimpleNamespace
    session = SimpleNamespace(event=None)
    reused = 0
    seen = set()
    for _ in range(2_000):
        session.event = _Event()
        reused += id(session.event) in seen
        seen.add(id(session.event))
        session_helpers.begin_turn_usage(session)               # the transition hook
        assert tracking.current_turn().snapshot() is None      # nothing inherited
        get_tracker().record(prompt_tokens=10, completion_tokens=1, model="m")
        session_helpers.begin_turn_usage(session)               # the state body: same event, same turn
        assert tracking.current_turn().snapshot()["inputTokens"] == 10
        session.event = None
        gc.collect(0)
    assert reused > 0      # the probe did exercise id reuse


def test_a_turn_does_not_keep_its_event_alive():
    import gc
    import weakref
    event = _Event()
    tracking.begin_turn(event)
    ref = weakref.ref(event)
    del event
    gc.collect()
    assert ref() is None


def test_two_sessions_interleaving_on_their_own_threads_keep_their_totals():
    # BAF runs each session on its own thread and event loop; events arrive
    # interleaved and are freed as soon as they are handled, so ids recur.
    import random
    results = {"A": [], "B": []}
    errors = []

    def session_loop(name, tokens_base):
        rng = random.Random(name)

        def run():
            from types import SimpleNamespace
            session = SimpleNamespace(event=None)
            last = None
            for i in range(300):
                session.event = _Event()
                session_helpers.begin_turn_usage(session)        # the transition hook
                get_tracker().record(prompt_tokens=tokens_base + i, completion_tokens=0, model=f"m-{name}")
                if rng.random() < 0.5:
                    threading.Event().wait(0.0001)
                session_helpers.begin_turn_usage(session)        # the state body
                get_tracker().record(prompt_tokens=tokens_base + i, completion_tokens=1, model=f"m-{name}")
                results[name].append((tokens_base + i, tracking.current_turn().snapshot()))
                if rng.random() < 0.3:
                    last = session.event                         # BAF's fallback path restores one
                session.event = None
            del last
        try:
            contextvars.copy_context().run(run)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=session_loop, args=("A", 10)),
               threading.Thread(target=session_loop, args=("B", 10_000))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for name, rows in results.items():
        assert len(rows) == 300
        for tokens, snapshot in rows:
            assert _base(snapshot) == {"model": f"m-{name}", "provider": "openai",
                                "inputTokens": 2 * tokens, "outputTokens": 1}


# --- Calls outside LLMProvider ------------------------------------------------------

def test_a_rag_answer_is_counted_as_an_estimate_on_the_server_key(monkeypatch):
    # BAF's RAG engine calls its LLM itself and reports no usage: the turn
    # counts an estimate of it (four characters per token), on the server's
    # provider even while the request carries a user's key.
    from types import SimpleNamespace
    from baf.nlp.rag.rag import RAG, RAGMessage
    from conversation import agent_context as ctx

    rag = RAG.__new__(RAG)
    rag.llm_prompt = "Answer from the UML specification." * 10
    docs = [SimpleNamespace(page_content="An association class is " * 40)]
    answer = "An association class is an association that is also a class. " * 5
    session = _session()
    session.run_rag = lambda message: RAGMessage(llm_name="gpt-6-luna", question=message, answer=answer, docs=docs)
    monkeypatch.setattr(ctx, "uml_rag", rag)
    monkeypatch.setattr(state_bodies, "_common_preamble",
                        lambda s: SimpleNamespace(message="what is an association class?"))
    session_helpers.begin_turn_usage(session)
    token = byok_config.current_byok.set(BYOKConfig(provider="anthropic", api_key="sk-x"))
    try:
        state_bodies.uml_rag_body(session)
    finally:
        byok_config.current_byok.reset(token)
    prompt = rag.create_prompt(history=[], docs=docs, question="what is an association class?")
    usage = _frames(session)[0]["llmUsage"]
    assert _base(usage) == {"model": "gpt-6-luna", "provider": "openai",
                     "inputTokens": len(prompt) // 4, "outputTokens": len(answer) // 4}


def test_an_estimate_failure_never_breaks_the_answer(monkeypatch):
    from types import SimpleNamespace
    from baf.nlp.rag.rag import RAGMessage
    from conversation import agent_context as ctx

    session = _session()
    session.run_rag = lambda message: RAGMessage(llm_name="m", question=message, answer="The answer.", docs=None)
    monkeypatch.setattr(ctx, "uml_rag", object())            # no create_prompt
    monkeypatch.setattr(state_bodies, "_common_preamble", lambda s: SimpleNamespace(message="q?"))
    state_bodies.uml_rag_body(session)
    assert _frames(session)[0]["message"] == "The answer."


# --- Cached tokens, cost and the split per model (G13) -------------------------------
# Live evidence: quizapplication@caedc43 and three other pushed repos record 50
# assistant turns each; their llmUsage had no cost and no cached tokens.

def test_a_turn_reports_its_cached_tokens_and_cost():
    """gpt-6-luna lists 0.1 / 0.01 (cached) / 0.5 USD per 1M tokens."""
    tracking.begin_turn("evt")
    details = type("D", (), {"cached_tokens": 1000})()
    get_tracker().record_from_usage(
        type("U", (), {"prompt_tokens": 2000, "completion_tokens": 1000, "prompt_tokens_details": details})(),
        model="gpt-6-luna")
    snapshot = tracking.current_turn().snapshot()
    assert snapshot["cachedTokens"] == 1000
    assert snapshot["costUsd"] == pytest.approx((1000 * 0.1 + 1000 * 0.01 + 1000 * 0.5) / 1e6)


def test_an_anthropic_cache_read_counts_as_cached_tokens():
    from llm.byok import BYOKClient
    tracking.begin_turn("evt")
    usage = type("U", (), {"input_tokens": 100, "output_tokens": 50,
                           "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 0})()
    BYOKClient._track_anthropic(usage, "claude-sonnet-5-5")
    snapshot = tracking.current_turn().snapshot()
    assert snapshot["inputTokens"] == 4100 and snapshot["cachedTokens"] == 4000
    assert snapshot["costUsd"] == pytest.approx((100 * 2.0 + 4000 * 0.1 + 50 * 10.0) / 1e6)


def test_an_unpriced_model_sends_its_tokens_and_no_cost():
    tracking.begin_turn("evt")
    get_tracker().record(prompt_tokens=300, completion_tokens=20, model="acme-unlisted-1")
    snapshot = tracking.current_turn().snapshot()
    assert snapshot["inputTokens"] == 300 and snapshot["cachedTokens"] == 0
    assert "costUsd" not in snapshot


def test_one_unpriced_call_drops_the_turns_cost_rather_than_understate_it():
    tracking.begin_turn("evt")
    get_tracker().record(prompt_tokens=300, completion_tokens=20, model="gpt-6-luna")
    assert tracking.current_turn().snapshot()["costUsd"] > 0
    get_tracker().record(prompt_tokens=300, completion_tokens=20, model="acme-unlisted-1")
    snapshot = tracking.current_turn().snapshot()
    assert "costUsd" not in snapshot and "costUsd" not in snapshot["models"][1]
    assert snapshot["models"][0]["costUsd"] > 0


def test_a_turn_served_by_several_models_lists_each():
    tracking.begin_turn("evt")
    get_tracker().record(prompt_tokens=900, completion_tokens=40, model="gpt-6-luna")
    get_tracker().record(prompt_tokens=3000, completion_tokens=1200, model="gpt-6-sol",
                         cached_prompt_tokens=2000)
    snapshot = tracking.current_turn().snapshot()
    luna = (900 * 0.1 + 40 * 0.5) / 1e6
    sol = (1000 * 2.0 + 2000 * 0.2 + 1200 * 10.0) / 1e6
    assert snapshot["model"] == "gpt-6-sol" and snapshot["inputTokens"] == 3900
    assert snapshot["cachedTokens"] == 2000 and snapshot["costUsd"] == pytest.approx(luna + sol)
    assert snapshot["models"] == [
        {"model": "gpt-6-luna", "provider": "openai", "inputTokens": 900, "outputTokens": 40,
         "cachedTokens": 0, "costUsd": pytest.approx(luna)},
        {"model": "gpt-6-sol", "provider": "openai", "inputTokens": 3000, "outputTokens": 1200,
         "cachedTokens": 2000, "costUsd": pytest.approx(sol)},
    ]


def test_a_terminal_reply_carries_the_turns_cost():
    session = _session()
    _with_usage(session)
    session_helpers.reply_message(session, "Done.")
    sent = _frames(session)[0]["llmUsage"]
    assert sent["cachedTokens"] == 0
    assert sent["costUsd"] == pytest.approx((1000 * 0.1 + 250 * 0.5) / 1e6)
    assert "models" not in sent
