"""A chat request on a quantum circuit keeps the circuit, or asks before it is replaced.

A circuit holds gates and no ``elements``, so it counted as empty: an edit
built a new circuit over it, and a create replaced it without a question.
"""
import copy

import pytest

import execution.model_operations as mo
from app import confirmation
from common import pending_dialogs
from common.pending_dialogs import PENDING_COMPLETE_SYSTEM
from common.session_keys import UNIFIED_CLASSIFICATION
from diagram_handlers.registry.factory import DiagramHandlerFactory
from diagram_handlers.types.quantum_circuit_diagram_handler import QuantumCircuitDiagramHandler
from protocol.adapters import parse_assistant_request
from routing.unified_classifier import UnifiedClassification, _pending_flow_context
from tests.conftest import FakeLLM, make_session
from utilities.model_context import detailed_model_summary
from utilities.model_utils import keeps_circuit, model_has_elements

QUANTUM = "QuantumCircuitDiagram"
BELL = {"qubitCount": 2, "operations": [
    {"gate": "H", "row": 0, "column": 0}, {"gate": "CNOT", "controlRow": 0, "targetRow": 1, "column": 1}]}
EMPTY = {"cols": [], "gates": [], "gateMetadata": {}, "classicalBitCount": 0, "version": "1.0.0", "qubitCount": 5}
CIRCUIT = {
    "cols": [["H", 1, 1], ["__FUNC__Oracle", 1, 1], [1, "•", "X"]], "gates": [],
    "gateMetadata": {"1_0": {"label": "Oracle", "type": "FUNCTION", "isFunctionGate": True, "height": 2,
                             "nestedCircuit": {"cols": [["X", "Z"]], "qubitCount": 2}}},
    "classicalBitCount": 0, "version": "1.0.0", "qubitCount": 3, "initialStates": ["|0⟩", "|1⟩", "|+⟩"],
}


@pytest.fixture
def chat(monkeypatch):
    """``chat(model)`` is a session on a project with that circuit; ``chat.say`` runs one operation on it."""
    sent = []
    monkeypatch.setattr(mo.ctx, "diagram_factory", DiagramHandlerFactory(FakeLLM()))
    monkeypatch.setattr(mo, "reply_progress", lambda *a, **k: None)
    for module in (mo, confirmation):
        monkeypatch.setattr(module, "reply_payload", lambda _s, payload: sent.append(payload))
        monkeypatch.setattr(module, "reply_message", lambda _s, text: sent.append(
            {"action": "assistant_message", "message": text}))

    class Chat:
        def open(self, model, message="x"):
            return make_session(message, QUANTUM, project_snapshot={
                "id": "p1", "currentDiagramIndices": {QUANTUM: 0},
                "diagrams": {QUANTUM: [{"id": "d1", "title": "T", "model": copy.deepcopy(model)}]}})

        def say(self, model, message, mode, answer):
            monkeypatch.setattr(QuantumCircuitDiagramHandler, "predict_structured",
                                lambda _self, _prompt, schema, **_k: schema.model_validate(answer))
            session = self.open(model, message)
            mo.execute_model_operation(session, parse_assistant_request(session), {
                "diagramType": QUANTUM, "mode": mode, "request": message}, mode)
            return session, sent[-1]

        def answer(self, session, model, word):
            """The user's answer to the open question."""
            follow_up = self.open(model, word)
            follow_up.set(pending_dialogs.PENDING_DIALOGS, session.get(pending_dialogs.PENDING_DIALOGS))
            follow_up.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
                intent="modify_model_intent", reason="r", pending_flow_action="answer", pending_flow_answer=word))
            before = len(sent)
            assert confirmation.resume_pending(follow_up)
            assert not pending_dialogs.get(follow_up, PENDING_COMPLETE_SYSTEM)
            return sent[before:]
    return Chat()


def test_an_edit_keeps_everything_that_is_there(chat):
    _, reply = chat.say(CIRCUIT, "add an H on qubit 1", "modify_model",
                        {"mode": "append", "operations": [{"gate": "H", "row": 1}]})
    model = reply["model"]
    assert model["cols"] == CIRCUIT["cols"] + [[1, "H", 1]]
    assert model["gateMetadata"] == CIRCUIT["gateMetadata"]
    assert model["initialStates"] == CIRCUIT["initialStates"]


def test_an_edit_that_needs_another_qubit_adds_it_in_the_zero_state(chat):
    _, reply = chat.say(CIRCUIT, "add an X on qubit 3", "modify_model",
                        {"mode": "append", "operations": [{"gate": "X", "row": 3}]})
    assert reply["model"]["qubitCount"] == 4
    assert reply["model"]["initialStates"] == CIRCUIT["initialStates"] + ["|0⟩"]


def test_a_circuit_wider_than_the_assistant_builds_is_not_cut(chat):
    wide = {**EMPTY, "cols": [[1] * 14 + ["H"]], "qubitCount": 15}
    _, reply = chat.say(wide, "add an X on qubit 0", "modify_model",
                        {"mode": "append", "operations": [{"gate": "X", "row": 0}]})
    assert reply["model"]["qubitCount"] == 15
    assert reply["model"]["cols"][0] == wide["cols"][0]


STAYS = [{"gate": "H", "row": 0, "column": 0}, {"gate": "FUNCTION", "label": "Oracle", "row": 0, "column": 1},
         {"gate": "CNOT", "controlRow": 1, "targetRow": 2, "column": 2}]


def _rewritten(*operations, **gate):
    """The circuit written again from the start: an answer has no way to say what is inside the function gate."""
    stays = [{**op, **(gate if op["gate"] == "FUNCTION" else {})} for op in STAYS]
    return {"mode": "replace", "operations": stays + list(operations)}


@pytest.mark.parametrize("gate", [{}, {"height": 2}, {"gate": "ORACLE"}])
def test_a_gate_put_into_a_column_keeps_what_is_inside_the_others(chat, gate):
    _, reply = chat.say(CIRCUIT, "put an X on qubit 1 in the first column", "modify_model",
                        _rewritten({"gate": "X", "row": 1, "column": 0}, **gate))
    assert reply["model"]["cols"] == [["H", "X", 1]] + CIRCUIT["cols"][1:]
    assert reply["model"]["gateMetadata"] == CIRCUIT["gateMetadata"]


def test_a_gate_that_stays_beside_a_removed_one_keeps_its_inside(chat):
    answer = {"mode": "replace", "qubitCount": 3, "operations": STAYS[:2]}
    session, reply = chat.say(CIRCUIT, "remove the CNOT", "modify_model", answer)
    assert "model" not in reply
    applied = next(r["model"] for r in chat.answer(session, CIRCUIT, "confirm") if "model" in r)
    assert applied["gateMetadata"] == CIRCUIT["gateMetadata"]


def test_another_height_of_a_gate_is_applied_after_a_question(chat):
    session, reply = chat.say(CIRCUIT, "the oracle spans three qubits", "modify_model", _rewritten(height=3))
    assert "model" not in reply and "**Confirm**" in reply["message"]
    applied = next(r["model"] for r in chat.answer(session, CIRCUIT, "confirm") if "model" in r)
    assert applied["gateMetadata"]["1_0"] == {**CIRCUIT["gateMetadata"]["1_0"], "height": 3}


def _applied(chat, model, *operations, **answer):
    """The circuit after the edit, once the question about it is confirmed."""
    session, reply = chat.say(model, "change it", "modify_model", {"mode": "replace", "operations": list(operations), **answer})
    replies = [reply] if "model" in reply else chat.answer(session, model, "confirm")
    return next(r for r in replies if "model" in r)


@pytest.mark.parametrize("qubits", [4, 15])
def test_a_rewritten_circuit_keeps_its_qubits(chat, qubits):
    empty = [1] * (qubits - 1)
    model = {**EMPTY, "cols": [["H"] + empty, ["X"] + empty], "qubitCount": qubits}
    gates = [{"gate": "H", "row": 0, "column": 0}, {"gate": "Z", "row": 0, "column": 1}]
    assert _applied(chat, model, *gates)["model"]["qubitCount"] == qubits
    assert _applied(chat, model, *gates, qubitCount=2)["model"]["qubitCount"] == 2


def test_another_height_of_a_named_gate_is_applied(chat):
    """The reply said the circuit was replaced and the QFT still spanned two qubits."""
    model = {**EMPTY, "cols": [["QFT", 1, 1]], "gateMetadata": {"0_0": {"type": "QFT", "height": 2}}, "qubitCount": 3}
    qft = {"gate": "QFT", "row": 0, "column": 0}
    assert _applied(chat, model, {**qft, "height": 3})["model"]["gateMetadata"] == {"0_0": {"type": "QFT", "height": 3}}
    assert _applied(chat, model, qft)["model"]["gateMetadata"] == model["gateMetadata"]
    assert _applied(chat, model, {**qft, "height": 4})["model"]["qubitCount"] == 4


def test_a_new_gate_has_the_height_that_was_asked_for(chat):
    _, reply = chat.say(CIRCUIT, "add a QFT on all three", "modify_model",
                        {"mode": "append", "operations": [{"gate": "QFT", "row": 0, "height": 3}, {"gate": "H", "row": 0, "height": 1}]})
    assert reply["model"]["gateMetadata"] == {**CIRCUIT["gateMetadata"], "3_0": {"type": "QFT", "height": 3}}


ORACLE = CIRCUIT["gateMetadata"]["1_0"]
OTHER = {**ORACLE, "nestedCircuit": {"cols": [["Y"]], "qubitCount": 1}}


def _oracles(*places):
    return [{"gate": "FUNCTION", "label": "Oracle", "row": row, "column": column, "height": 2} for column, row in places]


def test_a_moved_gate_takes_its_inside_along(chat):
    reply = _applied(chat, CIRCUIT, *_oracles((0, 0)), {"gate": "H", "row": 0, "column": 1}, STAYS[2])
    assert reply["model"]["gateMetadata"] == {"0_0": ORACLE}
    assert "check what is inside" not in reply["message"]


@pytest.mark.parametrize("places, expected, says", [
    ([(1, 0), (2, 0)], {"1_0": ORACLE, "2_0": OTHER}, True),  # a column put in front of both
    ([(0, 0), (1, 1)], {"0_0": ORACLE, "1_1": OTHER}, True),
    ([(1, 0)], {"1_0": OTHER}, False),  # the first one removed
], ids=["both a column later", "the second a qubit lower", "one left where it was"])
def test_gates_of_one_name_keep_their_own_inside(chat, places, expected, says):
    model = {**CIRCUIT, "cols": [["__FUNC__Oracle", 1, 1], ["__FUNC__Oracle", 1, 1]],
             "gateMetadata": {"0_0": ORACLE, "1_0": OTHER}}
    reply = _applied(chat, model, {"gate": "X", "row": 2, "column": 0}, *_oracles(*places))
    assert reply["model"]["gateMetadata"] == expected
    assert ("Several gates are called **Oracle**" in reply["message"]) == says


@pytest.mark.parametrize("target, asks", [(2, False), (1, True)])
def test_a_swap_keeps_the_qubits_it_reaches(chat, target, asks):
    """The editor saves a swap as one cell with a height, the assistant writes it as two cells."""
    swap = {**EMPTY, "qubitCount": 3, "cols": [["Swap", 1, 1]], "gateMetadata": {"0_0": {"type": "SWAP", "height": 3}}}
    _, reply = chat.say(swap, "add an X", "modify_model", {"mode": "replace", "operations": [
        {"gate": "SWAP", "row": 0, "targetRow": target, "column": 0}, {"gate": "X", "row": 0, "column": 1}]})
    assert ("model" not in reply) == asks
    assert asks or reply["model"]["cols"][0] == ["Swap", 1, "Swap"] and not reply["model"]["gateMetadata"]


def test_the_model_the_assistant_reads_shows_how_many_qubits_a_gate_spans():
    assert "- Col 1: q0: FUNC(Oracle) on 2 qubits\n" in detailed_model_summary(CIRCUIT, QUANTUM)


def test_an_edit_that_would_rebuild_the_circuit_asks_first(chat):
    session, reply = chat.say(CIRCUIT, "make it a Bell state", "modify_model",
                              {"mode": "replace", "operations": BELL["operations"], "qubitCount": 2})
    assert "model" not in reply
    assert reply["message"] == ("That change would build a new circuit in place of yours, without **1 × Oracle (function)**. "
                                "**Confirm** to go ahead, or **cancel** to keep your model as is.")
    assert all("model" not in r for r in chat.answer(session, CIRCUIT, "cancel"))
    session, _ = chat.say(CIRCUIT, "make it a Bell state", "modify_model",
                          {"mode": "replace", "operations": BELL["operations"], "qubitCount": 2})
    applied = chat.answer(session, CIRCUIT, "confirm")
    assert keeps_circuit({"cols": [["H"], ["•", "X"]]}, next(r["model"] for r in applied if "model" in r))


def test_a_new_circuit_over_one_asks_without_offering_to_add_alongside(chat):
    """The editor shows one circuit per tab: it cannot put a second beside the first."""
    session, reply = chat.say(CIRCUIT, "create a Bell state", "complete_system", BELL)
    assert "model" not in reply
    assert "**replace** it" in reply["message"] and "alongside" not in reply["message"]
    assert [a["prompt"] for a in reply["suggestedActions"]] == ["replace", "cancel", "new tab"]
    assert _pending_flow_context(session)["valid_answers"] == ["replace", "new_tab", "cancel"]


def test_replace_builds_the_new_circuit(chat):
    session, _ = chat.say(CIRCUIT, "create a Bell state", "complete_system", BELL)
    replies = chat.answer(session, CIRCUIT, "replace")
    assert keeps_circuit({"cols": [["H"], ["•", "X"]]}, next(r["model"] for r in replies if "model" in r))


def test_cancel_leaves_the_circuit(chat):
    session, _ = chat.say(CIRCUIT, "create a Bell state", "complete_system", BELL)
    assert all("model" not in r for r in chat.answer(session, CIRCUIT, "cancel"))


def test_keep_typed_without_the_classifier_leaves_the_circuit(chat):
    session, _ = chat.say(CIRCUIT, "create a Bell state", "complete_system", BELL)
    session._store.pop(UNIFIED_CLASSIFICATION, None)
    follow_up = chat.open(CIRCUIT, "keep")
    follow_up.set(pending_dialogs.PENDING_DIALOGS, session.get(pending_dialogs.PENDING_DIALOGS))
    assert confirmation.resume_pending(follow_up)
    assert not pending_dialogs.get(follow_up, PENDING_COMPLETE_SYSTEM)


def test_an_empty_circuit_is_built_without_a_question(chat):
    _, reply = chat.say(EMPTY, "create a Bell state", "complete_system", BELL)
    assert keeps_circuit({"cols": [["H"], ["•", "X"]]}, reply["model"])


def test_what_counts_as_the_same_circuit():
    assert not model_has_elements(EMPTY) and not model_has_elements({**EMPTY, "cols": [[1, 1]]})
    assert model_has_elements(CIRCUIT)
    assert keeps_circuit(CIRCUIT, {**CIRCUIT, "cols": [col[:2] if col[2] == 1 else col for col in CIRCUIT["cols"]]})
    assert not keeps_circuit(CIRCUIT, {**CIRCUIT, "gateMetadata": {}})
    assert not keeps_circuit(CIRCUIT, {"cols": [[1, 1, 1]] + CIRCUIT["cols"]})
    assert not keeps_circuit(CIRCUIT, {"cols": CIRCUIT["cols"][:2]})
