# Intelligent UML Modeling Assistant – slim entrypoint
# ---------------------------------------------------
# All business logic lives under ``src/``, installed with ``pip install -e .``.
# This file only:
#   1. Creates the BESSER Agent and WebSocket platform
#   2. Initialises LLMs / RAG / DiagramHandlerFactory via ``agent_setup``
#   3. Populates the shared ``agent_context`` module
#   4. Declares states
#   5. Wires state bodies and transitions via ``state_bodies.register_all``
#   6. Runs the agent

import logging
import os
import threading

# Vendored BAF WebSocket fix (BYOK key redaction + use, reply outbox, slot
# reclaim). The Docker image bakes it in; this makes non-Docker runs match.
from app import baf_patch

baf_patch.install()

from baf import nlp
from baf.core.agent import Agent
from baf.exceptions.logger import logger

baf_patch.verify()

from app import desktop_key, healthcheck, session_loops
from app.agent_setup import (
    init_diagram_factory,
    init_llm,
    init_rag,
    init_stt,
)
from app.state_bodies import register_all
from common.agent_config import GRACE_PERIOD_SECONDS
from common.session_store import sessions
from conversation import agent_context as ctx
from llm.model_catalog import load_model_catalog

# ── Logging ──────────────────────────────────────────────────────────────
logger.setLevel(logging.INFO)
logger.propagate = False
# Configure root logger so our src/ modules' info/debug output appears.
if not logging.root.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
else:
    logging.root.setLevel(logging.INFO)
healthcheck.quiet_probe_log()

# ── Disable Chroma telemetry ─────────────────────────────────────────────
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "False")

# ── Agent ────────────────────────────────────────────────────────────────
# Close each session's event loop when the session ends (BAF 4.5.3 leaves it
# open: one epoll descriptor and two sockets per session until a full GC).
session_loops.install()
agent = Agent("uml_modeling_agent")
agent.load_properties("config.yaml")
logger.info(f"Agent properties loaded from config.yaml (name={agent.name})")
# The desktop app's key (BESSER_DESKTOP_LLM_KEY), if any; a no-op elsewhere.
desktop_key.install(agent)

websocket_platform = agent.use_websocket_platform(use_ui=False)

# ── LLMs / RAG / Handlers ───────────────────────────────────────────────
# A broken BESSER_MODEL_CATALOG stops startup here, not on a user's first call.
load_model_catalog()
gpt, gpt_text, gpt_predict_json = init_llm(agent)
init_stt(agent)
uml_rag = init_rag(agent)
diagram_factory = init_diagram_factory(gpt)

# ── Populate shared context ──────────────────────────────────────────────
ctx.gpt = gpt
ctx.gpt_text = gpt_text
ctx.gpt_predict_json = gpt_predict_json
ctx.uml_rag = uml_rag
ctx.diagram_factory = diagram_factory
ctx.openai_api_key = agent.get_property(nlp.OPENAI_API_KEY)

# ── States ───────────────────────────────────────────────────────────────
# No state has a BAF intent: the unified classifier's verdict routes every message
# (``json_intent_matches``), so BAF trains no classifier at startup.
greetings_state = agent.new_state("greetings_state", initial=True)
create_complete_system_state = agent.new_state("create_complete_system_state")
modify_model_state = agent.new_state("modify_model_state")
modeling_help_state = agent.new_state("modeling_help_state")
describe_model_state = agent.new_state("describe_model_state")
uml_rag_state = agent.new_state("uml_rag_state")
generation_state = agent.new_state("generation_state")
decline_state = agent.new_state("decline_state")
out_of_scope_state = agent.new_state("out_of_scope_state")
meta_question_state = agent.new_state("meta_question_state")
trace_question_state = agent.new_state("trace_question_state")

# ── Wire state bodies & transitions ─────────────────────────────────────
register_all(
    agent=agent,
    states={
        "greetings": greetings_state,
        "create_complete_system": create_complete_system_state,
        "modify_model": modify_model_state,
        "modeling_help": modeling_help_state,
        "describe_model": describe_model_state,
        "uml_rag": uml_rag_state,
        "generation": generation_state,
        "decline": decline_state,
        "out_of_scope": out_of_scope_state,
        "meta_question": meta_question_state,
        "trace_question": trace_question_state,
    },
)


# ── Session & thread cleanup ─────────────────────────────────────────────
def _start_cleanup_timer():
    """Periodically reap disconnected sessions and stale conversation memories.

    The BESSER framework keeps sessions (and their event-loop threads) alive
    after WebSocket disconnect to allow reconnects.  Over days of uptime,
    orphaned threads accumulate and eventually hit the OS thread limit
    (``RuntimeError: can't start new thread``).

    This reaper runs every 10 minutes and closes any session whose WebSocket
    connection is no longer tracked by the platform, provided it has been
    disconnected for at least 5 minutes (grace period for brief reconnects).
    """
    import time as _time

    # Track when we first notice a session has no active connection
    _disconnected_since: dict[str, float] = {}
    _GRACE_PERIOD = GRACE_PERIOD_SECONDS  # Grace period before reaping a disconnected session

    def _cleanup_loop():
        while True:
            _time.sleep(600)  # Every 10 minutes
            try:
                # Snapshot dict keys to avoid RuntimeError from concurrent modification.
                # These are O(n) copies but sessions are few (tens, not thousands).
                try:
                    active_conn_ids = set(list(websocket_platform._connections.keys()))
                    all_session_ids = list(agent._sessions.keys())
                except RuntimeError:
                    # Dict changed during iteration — skip this cycle
                    continue
                now = _time.time()

                for sid in all_session_ids:
                    if sid in active_conn_ids:
                        _disconnected_since.pop(sid, None)
                        continue

                    if sid not in _disconnected_since:
                        _disconnected_since[sid] = now
                        continue

                    if now - _disconnected_since[sid] < _GRACE_PERIOD:
                        continue

                    # Grace period expired — verify session still exists before closing
                    if sid not in agent._sessions:
                        _disconnected_since.pop(sid, None)
                        continue

                    try:
                        agent.close_session(sid)
                        # logger.info(f"[Reaper] Closed orphaned session {sid}")
                    except (KeyError, RuntimeError):
                        pass  # Session was already removed by another thread
                    except Exception as exc:
                        logger.warning(f"[Reaper] Failed to close session {sid}: {exc}")
                    _disconnected_since.pop(sid, None)

                # Clean up tracker for sessions that no longer exist
                for sid in list(_disconnected_since):
                    if sid not in agent._sessions:
                        _disconnected_since.pop(sid, None)
                websocket_platform.discard_orphan_outboxes(agent._sessions)

            except Exception as exc:
                logger.warning(f"[Reaper] Session cleanup error: {exc}")

            # Expire per-session stores (conversation memories idle for an
            # hour: no message and no heartbeat from a connected tab); each
            # store's failure is logged at warning inside expire().
            sessions.expire(3600)

    t = threading.Thread(target=_cleanup_loop, daemon=True, name="session-reaper")
    t.start()


_start_cleanup_timer()


# ── Run ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent.run()
