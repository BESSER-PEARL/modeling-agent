"""The chat's spend on the server key is capped per connection and per address.

Nothing bounded the editor chat on the server's API key: one socket, or one
address opening many sockets, could call the model without limit (step-up plan
F7 / P10). The platform now asks ``llm.tracking.usage_caps`` before a message
starts a turn; past a cap the sender gets a typed ``agent_error``
(``usage_cap``) and the turn never runs, so no provider call is made.

These drive the real ``message_handler`` with fake sockets; each fake turn
records its provider calls through the token tracker, as the LLM layer does.
"""
import contextvars
import json
import types

import pytest
import websockets.datastructures

wp = pytest.importorskip("patches.websocket_platform")

from baf.platforms.payload import PayloadAction  # noqa: E402
from llm.byok_config import BYOKConfig, current_byok  # noqa: E402
from llm.tracking import get_tracker, usage_caps  # noqa: E402
from tests.conftest import FakeSession  # noqa: E402

CAP_VARIABLES = (
    "BESSER_AGENT_CHAT_CAP_WINDOW_SECONDS",
    "BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION",
    "BESSER_AGENT_CHAT_CAP_USD_PER_CONNECTION",
    "BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS",
    "BESSER_AGENT_CHAT_CAP_USD_PER_ADDRESS",
    "BESSER_TRUSTED_PROXIES",
)


def _message(text="add a class", **v2):
    return {"action": PayloadAction.USER_MESSAGE.value,
            "message": json.dumps({"protocolVersion": 2, "message": text, **v2})}


VOICE = {"action": PayloadAction.USER_VOICE.value, "message": "aGVsbG8="}


class _Agent:
    """Each turn makes ``calls`` provider calls of ``model``, recorded as the LLM layer records them."""

    def __init__(self, calls=1, model="gpt-6-luna", completion_tokens=1000):
        self.calls, self.model, self.completion_tokens = calls, model, completion_tokens
        self.turns = 0
        self.transcribed = 0
        self.sessions = {}
        agent = self

        class _NLP:
            def speech2text(self, session, audio):
                agent.transcribed += 1
                return "add a class"

        self.nlp_engine = _NLP()

    def get_or_create_session(self, session_id, platform, username=None, session_name=None):
        if session_id not in self.sessions:
            session = FakeSession()
            session.id = session_id
            self.sessions[session_id] = session
        return self.sessions[session_id]

    def receive_event(self, event):
        self.turns += 1
        for _ in range(self.calls):
            get_tracker().record(prompt_tokens=1000, completion_tokens=self.completion_tokens, model=self.model)


class _Conn:
    def __init__(self, messages, user_id="browser-1", peer=("198.51.100.9", 50000), headers=None):
        self.id = object()
        self.request = types.SimpleNamespace(path=f"/?user_id={user_id}", headers=headers or {})
        self.remote_address = peer
        self._messages = [json.dumps(message) for message in messages]
        self.sent = []

    def send(self, data):
        self.sent.append(data)

    def __iter__(self):
        return iter(self._messages)

    def errors(self):
        """The ``agent_error`` frames this socket received, unwrapped."""
        frames = [json.loads(data) for data in self.sent]
        replies = [json.loads(f["message"]) for f in frames if f["action"] == PayloadAction.AGENT_REPLY_STR.value]
        return [reply for reply in replies if reply.get("action") == "agent_error"]


@pytest.fixture
def clock(monkeypatch):
    for name in CAP_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(usage_caps, "_LEDGER", usage_caps._Ledger())
    now = [1000.0]
    monkeypatch.setattr(usage_caps, "_now", lambda: now[0])
    return now


def _platform(agent):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wp.ReceiveMessageEvent, "create_event_from", lambda **_: object())
    p = wp.WebSocketPlatform(agent, use_ui=False)
    p.running = True
    return p, monkeypatch


def _run(agent, conn):
    platform, monkeypatch = _platform(agent)
    try:
        platform._message_handler(conn)
    finally:
        monkeypatch.undo()
    return conn


def test_a_message_past_the_connection_call_cap_is_refused_with_no_provider_call(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "4")
    agent = _Agent(calls=2)

    conn = _run(agent, _Conn([_message(), _message(), _message(turnId="t-3")]))

    assert agent.turns == 2  # the third turn never ran, so it called no model
    [refusal] = conn.errors()
    assert refusal["errorCode"] == "usage_cap"
    assert refusal["retryable"] is True
    assert refusal["retryAfterSeconds"] == 3600
    assert "suggestedRecovery" not in refusal  # a "Try again" chip would only be refused again
    assert (refusal["turnId"], refusal["replySeq"]) == ("t-3", 1)
    assert "Nothing was sent to the AI model" in refusal["message"]


def test_the_cap_holds_across_reconnects_of_one_connection(clock, monkeypatch):
    """The connection is the platform's session key (the editor's stable ``?user_id=``), not the socket."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    _run(agent, _Conn([_message()]))
    again = _run(agent, _Conn([_message()]))
    other = _run(agent, _Conn([_message()], user_id="browser-2"))

    assert agent.turns == 2
    assert len(again.errors()) == 1 and other.errors() == []


def test_a_message_past_the_connection_spend_cap_is_refused(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_USD_PER_CONNECTION", "1.5")
    agent = _Agent(calls=1, model="gpt-6-sol", completion_tokens=100_000)  # about $1.00 a call

    conn = _run(agent, _Conn([_message(), _message(), _message()]))

    assert agent.turns == 2
    assert [e["errorCode"] for e in conn.errors()] == ["usage_cap"]


def test_the_window_rolls(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "2")
    agent = _Agent(calls=1)
    _run(agent, _Conn([_message()]))
    clock[0] += 1800
    _run(agent, _Conn([_message()]))
    clock[0] += 600

    refused = _run(agent, _Conn([_message()]))
    # Under the cap again once the first call leaves the hour: 1000 + 3600 - 3400 = 1200 s.
    assert refused.errors()[0]["retryAfterSeconds"] == 1200
    clock[0] += 1200
    admitted = _run(agent, _Conn([_message()]))

    assert agent.turns == 3 and admitted.errors() == []


def test_a_voice_message_past_the_cap_is_not_transcribed(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    conn = _run(agent, _Conn([VOICE, VOICE]))

    assert (agent.transcribed, agent.turns) == (1, 1)
    assert len(conn.errors()) == 1


def test_a_replay_request_past_the_cap_still_gets_its_reply(clock, monkeypatch):
    """A replay re-sends a finished reply and calls no model."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    conn = _run(agent, _Conn([_message(), _message(action="replay_last_response", turnId="t-1")]))

    assert agent.turns == 2 and conn.errors() == []


def test_calls_on_the_users_own_key_are_not_counted(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=3)
    receive = agent.receive_event

    def on_user_key(event):
        token = current_byok.set(BYOKConfig(provider="openai", api_key="sk-test-not-a-real-key"))
        try:
            receive(event)
        finally:
            current_byok.reset(token)

    agent.receive_event = on_user_key
    conn = _run(agent, _Conn([_message(), _message(), _message()]))

    assert agent.turns == 3 and conn.errors() == []


def _proxied(agent, client, user_id, proxy=("10.0.0.2", 40000)):
    return _run(agent, _Conn([_message()], user_id=user_id, peer=proxy,
                             headers={"X-Forwarded-For": client}))


def test_the_address_cap_counts_every_connection_of_a_forwarded_address(clock, monkeypatch):
    monkeypatch.setenv("BESSER_TRUSTED_PROXIES", "10.0.0.0/24")
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS", "2")
    agent = _Agent(calls=1)

    _proxied(agent, "203.0.113.7", "a")
    _proxied(agent, "203.0.113.7", "b")
    refused = _proxied(agent, "203.0.113.7", "c")
    other = _proxied(agent, "192.0.2.1", "d")

    assert agent.turns == 3
    assert refused.errors()[0]["errorCode"] == "usage_cap"
    assert "network" in refused.errors()[0]["message"]
    assert other.errors() == []


def test_a_forwarded_header_from_an_untrusted_peer_is_ignored(clock, monkeypatch):
    """Rotating a forged X-Forwarded-For does not open a fresh count."""
    monkeypatch.setenv("BESSER_TRUSTED_PROXIES", "10.0.0.0/24")
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS", "1")
    agent = _Agent(calls=1)

    _proxied(agent, "203.0.113.1", "a", proxy=("198.51.100.9", 1))
    refused = _proxied(agent, "203.0.113.2", "b", proxy=("198.51.100.9", 2))

    assert agent.turns == 1 and len(refused.errors()) == 1


def test_without_trusted_proxies_the_address_cap_is_off(clock, monkeypatch):
    """Behind the deployment's proxy every user shares its address."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS", "1")
    agent = _Agent(calls=1)

    conns = [_proxied(agent, "203.0.113.7", user) for user in ("a", "b", "c")]

    assert agent.turns == 3 and all(conn.errors() == [] for conn in conns)


def test_the_defaults_do_not_refuse_heavy_interactive_use(clock):
    """An hour of one message a minute, each a large multi-diagram turn of 10
    classifier-tier calls, and a GUI generation (16k output tokens on the GUI
    tier) every fifth turn: about 612 calls and $2.30 (docs/source/configuration.rst,
    "Calls per turn")."""
    agent = _Agent(calls=10)
    gui = _Agent(calls=1, model="gpt-6-sol", completion_tokens=16_000)
    receive = agent.receive_event

    def heavy_turn(event):
        receive(event)
        if agent.turns % 5 == 0:
            gui.receive_event(event)

    agent.receive_event = heavy_turn
    for _ in range(60):
        conn = _run(agent, _Conn([_message()]))
        assert conn.errors() == []
        clock[0] += 60

    assert agent.turns == 60


class _QueuedAgent(_Agent):
    """BAF's ``receive_event`` only queues the turn: the session's own thread
    runs it later, in the context the platform set (``call_soon_threadsafe``
    copies it). Each queued turn starts the way every turn starts, at the
    cap check of ``usage_caps.turn_refusal``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.queued = []
        self.refused = []

    def receive_event(self, event):
        self.queued.append(contextvars.copy_context())

    def run_queued_turns(self):
        def turn():
            envelope = usage_caps.turn_refusal()
            if envelope is not None:
                self.refused.append(envelope)
            else:
                _Agent.receive_event(self, None)

        for context in self.queued:
            context.run(turn)


def test_messages_queued_behind_running_turns_are_refused_when_their_turn_starts(clock, monkeypatch):
    """Turns run after the socket admitted the messages: a burst sent before the
    first turn charged anything passed the arrival check in full."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "4")
    agent = _QueuedAgent(calls=2)

    conn = _run(agent, _Conn([_message() for _ in range(6)]))
    agent.run_queued_turns()

    assert conn.errors() == []  # nothing was charged yet when they arrived
    assert agent.turns == 2  # 4 calls: the other four turns never called a model
    assert [e["errorCode"] for e in agent.refused] == ["usage_cap"] * 4
    assert all("turnId" not in e for e in agent.refused)  # the reply helpers stamp the turn


def _over_the_cap_in_this_context(monkeypatch):
    """This context's turn is charged to a connection already at its cap of 1 call."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    usage_caps.charge_to(("connection:browser-1",))
    usage_caps.charge(0.01)


def test_a_turn_that_starts_past_the_cap_is_not_classified(clock, monkeypatch):
    from app import state_bodies as sb
    from tests.conftest import make_session

    def run_hook():
        classified = []
        monkeypatch.setattr(sb, "get_or_classify", lambda *args: classified.append(args) or None)
        entered_preamble = sb._ensure_unified_classification(make_session("add a class"))
        return entered_preamble, len(classified)

    def turn():
        assert run_hook() == (False, 1)  # under the cap: classified as usual
        _over_the_cap_in_this_context(monkeypatch)
        assert run_hook() == (True, 0)  # past it: straight to the preamble's refusal

    contextvars.copy_context().run(turn)


def test_the_preamble_refuses_a_turn_that_starts_past_the_cap(clock, monkeypatch):
    from app import state_bodies as sb
    from tests.conftest import make_session

    resumed = []
    monkeypatch.setattr(sb, "resume_pending", lambda session: resumed.append(session) or True)
    session = make_session("add a class")

    def turn():
        _over_the_cap_in_this_context(monkeypatch)
        return sb._common_preamble(session)

    assert contextvars.copy_context().run(turn) is None
    assert resumed == []  # no pending dialog consumed, no body run
    reply = session.last_reply_json()
    assert (reply["action"], reply["errorCode"]) == ("agent_error", "usage_cap")


def test_a_repeated_forwarded_header_does_not_uncap_the_socket(clock, monkeypatch):
    """Two X-Forwarded-For headers made the header lookup raise, and the socket
    went uncapped altogether."""
    monkeypatch.setenv("BESSER_TRUSTED_PROXIES", "10.0.0.0/24")
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS", "2")
    agent = _Agent(calls=1)
    repeated = websockets.datastructures.Headers(
        [("X-Forwarded-For", "6.6.6.6"), ("X-Forwarded-For", "203.0.113.7")])

    first = _run(agent, _Conn([_message()] * 3, user_id="a", peer=("10.0.0.2", 1), headers=repeated))
    second = _run(agent, _Conn([_message()], user_id="b", peer=("10.0.0.2", 2),
                               headers={"X-Forwarded-For": "203.0.113.7"}))

    # The headers read as one list, whose rightmost untrusted hop is the client.
    assert agent.turns == 2
    assert len(first.errors()) == 1 and len(second.errors()) == 1


def test_with_the_caps_off_no_call_is_kept(clock, monkeypatch):
    """No check reads the ledger while the window is 0, so nothing ever expired
    what the turns added to it: it grew with every call for the process's life."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_WINDOW_SECONDS", "0")
    agent = _Agent(calls=3)

    conn = _run(agent, _Conn([_message(), _message()]))

    assert agent.turns == 2 and conn.errors() == []
    assert usage_caps._LEDGER._calls == {}


def test_client_address_derivation():
    trusted = usage_caps._trusted_networks("10.0.0.0/8, 192.168.1.1")
    client = usage_caps.client_address

    assert client("203.0.113.5", "1.2.3.4", ()) == "203.0.113.5"  # no proxy trusted: the peer
    assert client("10.0.0.2", "1.2.3.4", ()) == "10.0.0.2"
    assert client("10.0.0.2", "6.6.6.6, 203.0.113.5", trusted) == "203.0.113.5"  # forged left entries skipped
    assert client("10.0.0.2", "203.0.113.5, 192.168.1.1", trusted) == "203.0.113.5"  # trusted hops walked
    assert client("10.0.0.2", "", trusted) == "10.0.0.2"
    assert client("::ffff:203.0.113.5", None, ()) == "203.0.113.5"
    assert client("2001:db8::1", None, ()) == "2001:db8::/64"
    assert client(None, "1.2.3.4", trusted) is None  # a Unix socket has no address
    assert usage_caps._trusted_networks("10.0.0.0/8, not-an-address") == ()


# --- A turn on the user's own key is not refused by the server-key caps -------------------

ARM_KEY = {"action": PayloadAction.USER_SET_VARIABLE.value,
           "message": {"user_api_provider": "openai", "user_api_key": "sk-test-not-a-real-key"}}
DISARM_KEY = {"action": PayloadAction.USER_SET_VARIABLE.value, "message": {"user_api_key": ""}}


def _connection_over_its_cap(monkeypatch, account="connection:browser-1"):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    usage_caps._LEDGER.charge((account,), 0.01, usage_caps._now())


def test_a_user_on_their_own_key_is_served_past_the_server_key_cap(clock, monkeypatch):
    """Their turns spend nothing on the server key, so its cap is not theirs."""
    _connection_over_its_cap(monkeypatch)
    agent = _Agent(calls=3)

    conn = _run(agent, _Conn([ARM_KEY, _message(), _message()]))

    assert agent.turns == 2 and conn.errors() == []


def test_a_refused_user_who_arms_a_key_is_served_on_the_next_turn(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    conn = _run(agent, _Conn([_message(), _message(), ARM_KEY, _message(), DISARM_KEY, _message()]))

    # Served, refused (server key, past the cap), served on their key, refused again without it.
    assert agent.turns == 2
    assert [e["errorCode"] for e in conn.errors()] == ["usage_cap", "usage_cap"]


def test_a_voice_message_on_the_users_own_key_is_served_past_the_cap(clock, monkeypatch):
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    conn = _run(agent, _Conn([VOICE, VOICE, ARM_KEY, VOICE]))

    assert (agent.transcribed, agent.turns) == (2, 2)
    assert len(conn.errors()) == 1  # the second one, still on the server key


def test_a_queued_turn_on_the_users_own_key_runs_past_the_cap(clock, monkeypatch):
    _connection_over_its_cap(monkeypatch)
    agent = _QueuedAgent(calls=2)

    conn = _run(agent, _Conn([_message(), ARM_KEY, _message()]))
    agent.run_queued_turns()

    assert [e["errorCode"] for e in conn.errors()] == ["usage_cap"]  # the first, on the server key
    assert agent.turns == 1 and agent.refused == []


def _on_user_key(turn, provider="openai"):
    def run():
        token = current_byok.set(BYOKConfig(provider=provider, api_key="sk-test-not-a-real-key"))
        try:
            return turn()
        finally:
            current_byok.reset(token)
    return contextvars.copy_context().run(run)


def test_a_turn_on_the_users_own_key_that_starts_past_the_cap_is_classified_and_run(clock, monkeypatch):
    from app import state_bodies as sb
    from tests.conftest import make_session

    classified, resumed = [], []
    monkeypatch.setattr(sb, "get_or_classify", lambda *args: classified.append(args) or None)
    monkeypatch.setattr(sb, "resume_pending", lambda session: resumed.append(session) or True)
    session = make_session("add a class")

    def turn():
        _over_the_cap_in_this_context(monkeypatch)
        assert usage_caps.turn_refusal() is None
        assert sb._ensure_unified_classification(session) is False
        sb._common_preamble(session)

    _on_user_key(turn)

    assert len(classified) == 1 and resumed == [session]  # the preamble went on to the body
    assert session.last_reply_json() is None or session.last_reply_json().get("errorCode") != "usage_cap"


# A BYOK turn still spends on the server key for an image its provider cannot
# read and for the RAG answer; both are charged, so both stay under the cap.

def _image_fallback_llm():
    from unittest.mock import MagicMock
    completion = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="{}", refusal=None),
                                       finish_reason="stop")],
        usage=types.SimpleNamespace(prompt_tokens=1000, completion_tokens=50, total_tokens=1050,
                                    prompt_tokens_details=None),
    )
    client = MagicMock()
    client.chat.completions.create.return_value = completion
    return types.SimpleNamespace(client=client, name="gpt-4o-mini", predict=MagicMock())


def test_the_server_key_image_fallback_of_a_byok_turn_stays_under_the_cap(clock, monkeypatch):
    from common.errors import ErrorCode, classify_error, ran_on_server_key
    from llm.provider import LLMProvider

    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    llm = _image_fallback_llm()
    image = "data:image/png;base64,iVBORw0KGgo="

    def turn():
        usage_caps.charge_to(("connection:browser-1",))
        LLMProvider(llm).complete("Read this mockup", model="gpt-4o-mini", images=[image])  # charged
        assert usage_caps.turn_refusal() is None  # the turn itself runs on the user's key
        with pytest.raises(Exception) as info:
            LLMProvider(llm).complete("Read this mockup", model="gpt-4o-mini", images=[image])
        return info.value

    error = _on_user_key(turn, provider="nebius")  # Nebius reads no images

    assert llm.client.chat.completions.create.call_count == 1  # the second never reached the server key
    # Reported like any server-side limit on the image fallback, not as the user's key.
    assert ran_on_server_key(error) and classify_error(error) is ErrorCode.RATE_LIMIT


def test_the_rag_answer_of_a_byok_turn_past_the_cap_runs_on_the_users_key(clock, monkeypatch):
    from unittest.mock import MagicMock

    from app import state_bodies as sb
    from conversation import agent_context as ctx

    session = FakeSession()
    session.run_rag = MagicMock(return_value=types.SimpleNamespace(answer="from the spec", docs=[], llm_name="gpt-6-luna"))
    answered = []
    monkeypatch.setattr(ctx, "uml_rag", MagicMock())
    monkeypatch.setattr(sb, "_common_preamble", lambda s: types.SimpleNamespace(message="what is a stereotype?"))
    monkeypatch.setattr(sb, "reply_message", lambda s, text: None)
    monkeypatch.setattr(sb, "_uml_llm_reply", lambda s, prompt, **kw: answered.append(prompt))

    def turn():
        sb.uml_rag_body(session)  # under the cap: the RAG engine answers on the server key
        assert (session.run_rag.call_count, answered) == (1, [])
        _over_the_cap_in_this_context(monkeypatch)
        sb.uml_rag_body(session)

    _on_user_key(turn)

    assert session.run_rag.call_count == 1 and len(answered) == 1


def test_a_refused_image_fallback_is_not_retried_and_reads_as_a_server_key_rate_limit(clock, monkeypatch):
    """Through a handler's retry loop, as a real request reaches it: a server-key
    429 is not retried there and is handed on as it is (``non_recoverable_cause``),
    so ``model_operations`` gives its "shared AI service unavailable" reply."""
    from common.errors import ErrorCode, classify_error, non_recoverable_cause, ran_on_server_key
    from diagram_handlers.core import base_handler
    from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler

    waits = []
    monkeypatch.setattr(base_handler.time, "sleep", waits.append)
    llm = _image_fallback_llm()

    def turn():
        _over_the_cap_in_this_context(monkeypatch)
        with pytest.raises(Exception) as info:
            ClassDiagramHandler(llm).predict_with_retry(
                "Read this mockup", max_retries=2, images=["data:image/png;base64,iVBORw0KGgo="])
        return info.value

    error = _on_user_key(turn, provider="nebius")

    assert waits == [] and llm.client.chat.completions.create.call_count == 0
    cause = non_recoverable_cause(error)
    assert cause is not None and ran_on_server_key(cause)
    assert classify_error(cause) is ErrorCode.RATE_LIMIT


def _uml_question(monkeypatch, answered):
    """A UML question whose RAG engine answers; ``answered`` gets the answers from the model alone."""
    from unittest.mock import MagicMock

    from app import state_bodies as sb
    from conversation import agent_context as ctx

    session = FakeSession()
    session.run_rag = MagicMock(
        return_value=types.SimpleNamespace(answer="from the spec", docs=[], llm_name="gpt-6-luna"))
    rag = MagicMock()
    rag.create_prompt.return_value = "the engine's prompt"
    monkeypatch.setattr(ctx, "uml_rag", rag)
    monkeypatch.setattr(sb, "_common_preamble", lambda s: types.SimpleNamespace(message="what is a stereotype?"))
    monkeypatch.setattr(sb, "reply_message", lambda s, text: None)
    monkeypatch.setattr(sb, "_uml_llm_reply", lambda s, prompt, **kw: answered.append(prompt))
    return sb, session


def test_the_rag_answers_of_a_byok_turn_count_toward_the_cap_that_stops_them(clock, monkeypatch):
    """Nothing but the RAG answers themselves, each on the server key, takes the accounts to the cap."""
    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "2")
    answered = []
    sb, session = _uml_question(monkeypatch, answered)

    def turn():
        usage_caps.charge_to(("connection:browser-1",))
        for _ in range(4):
            sb.uml_rag_body(session)

    _on_user_key(turn)

    assert session.run_rag.call_count == 2 and len(answered) == 2


def test_a_server_key_turn_that_passes_the_cap_midway_keeps_its_rag_answer(clock, monkeypatch):
    """It was checked when it started and may finish; only a turn on the user's key asks again."""
    answered = []
    sb, session = _uml_question(monkeypatch, answered)

    def turn():
        _over_the_cap_in_this_context(monkeypatch)  # its classification took it to the cap
        sb.uml_rag_body(session)

    contextvars.copy_context().run(turn)

    assert session.run_rag.call_count == 1 and answered == []


def test_a_frontend_event_callback_past_the_cap_is_still_delivered(clock, monkeypatch):
    """Generator completion callbacks (frontend_event) call no model and must not be dropped."""
    from app import state_bodies as sb
    from tests.conftest import FakeSession, make_v2_payload

    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    agent = _Agent(calls=1)

    conn = _run(agent, _Conn([
        _message(),
        _message(action="frontend_event", message="generator_result", turnId="t-2"),
    ]))

    assert agent.turns == 2 and conn.errors() == []

    # Also verify the in-turn checks in _ensure_unified_classification and _common_preamble.
    resumed = []
    monkeypatch.setattr(sb, "resume_pending", lambda session: resumed.append(session) or True)
    session = FakeSession(make_v2_payload("generator_result", action="frontend_event"))

    def turn():
        _over_the_cap_in_this_context(monkeypatch)
        assert sb._ensure_unified_classification(session) is False
        assert sb._common_preamble(session) is None

    contextvars.copy_context().run(turn)
    assert resumed == [session]
    assert session.last_reply_json() is None


def test_byok_vision_fallback_cap_surfaces_rate_limit_message_in_file_conversion(clock, monkeypatch):
    """A usage_caps.RateLimitError during BYOK vision fallback surfaces the cap/rate-limit message."""
    import base64
    import sys
    from ingestion.file_conversion_handler import _convert_image, _convert_pdf
    from llm.provider import LLMProvider

    monkeypatch.setenv("BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION", "1")
    llm = _image_fallback_llm()
    img_b64 = base64.b64encode(b"fake-png").decode("ascii")

    def turn():
        _over_the_cap_in_this_context(monkeypatch)

        def vision_fn(prompt, images, timeout=60):
            return LLMProvider(llm).vision(prompt, images, timeout=timeout)

        return _convert_image(img_b64, "diagram.png", vision_fn, None, "")

    img_result = _on_user_key(turn, provider="nebius")
    assert img_result["action"] == "agent_error"
    assert img_result["errorCode"] == "usage_cap"
    assert "usage limit" in img_result["message"].lower()
    assert "Failed to process the image" not in img_result["message"]

    # Also verify _convert_pdf's image fallback branch surfaces the same message.
    def failing_vision(*_args, **_kwargs):
        raise usage_caps.RateLimitError(
            "This chat has reached the usage limit of the shared AI service for now."
        )

    class _FakeDoc:
        def __len__(self):
            return 1

        def __getitem__(self, _idx):
            return types.SimpleNamespace(close=lambda: None)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "pypdfium2", types.SimpleNamespace(PdfDocument=lambda _b: _FakeDoc()))
    monkeypatch.setattr("ingestion.file_conversion_handler.page_text", lambda _p: "")
    monkeypatch.setattr("ingestion.file_conversion_handler._page_png", lambda _doc, _i: b"png")

    pdf_result = _convert_pdf(b"%PDF-1.4", "diagram.pdf", lambda _p: "", failing_vision, None, "")
    assert pdf_result["action"] == "agent_error"
    assert pdf_result["errorCode"] == "usage_cap"
    assert "usage limit" in pdf_result["message"].lower()
    assert "Failed to process the diagram images" not in pdf_result["message"]
