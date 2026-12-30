"""Quantum circuit placement: where appended and freshly built gates land."""

import re

from diagram_handlers.types.quantum_circuit_diagram_handler import QuantumCircuitDiagramHandler
from schemas.quantum_circuit import QuantumModificationSpec, SystemQuantumCircuitSpec
from utilities.model_context import lost_gates

BELL = {
    "cols": [["H", 1], ["•", "X"], ["Measure", "Measure"]],
    "gates": [],
    "gateMetadata": {},
    "classicalBitCount": 2,
    "version": "1.0.0",
    "qubitCount": 2,
}


def _modify(monkeypatch, spec: dict) -> list:
    parsed = QuantumModificationSpec.model_validate(spec)
    monkeypatch.setattr(QuantumCircuitDiagramHandler, "predict_structured", lambda self, *a, **k: parsed)
    reply = QuantumCircuitDiagramHandler(None).generate_modification("add gates", current_model=BELL)
    return reply["model"]["cols"]


def test_append_without_column_adds_a_column_at_the_end(monkeypatch):
    """'Add an X on qubit 0' to a Bell circuit replaced the Hadamard in column 0
    instead of adding a column, so the circuit no longer made a Bell state."""
    cols = _modify(monkeypatch, {"mode": "append", "operations": [{"gate": "X", "row": 0}]})

    assert cols == BELL["cols"] + [["X", 1]]


def test_append_with_columns_counted_from_zero_lands_after_the_circuit(monkeypatch):
    """A model answering with columns 0 and 1 in append mode wrote over the existing gates."""
    cols = _modify(monkeypatch, {"mode": "append", "operations": [
        {"gate": "X", "row": 0, "column": 0},
        {"gate": "Z", "row": 1, "column": 1},
    ]})

    assert cols == BELL["cols"] + [["X", 1], [1, "Z"]]


def test_append_with_absolute_columns_lands_after_the_circuit(monkeypatch):
    cols = _modify(monkeypatch, {"mode": "append", "operations": [
        {"gate": "X", "row": 0, "column": 3},
        {"gate": "Z", "row": 1, "column": 4},
    ]})

    assert cols == BELL["cols"] + [["X", 1], [1, "Z"]]


def test_column_less_operations_of_a_new_circuit_each_get_their_own_column(monkeypatch):
    """Without columns (JSON fallback providers), every gate of a new circuit was
    stacked in column 0 and the CNOT overwrote the Hadamard."""
    parsed = SystemQuantumCircuitSpec.model_validate({
        "qubitCount": 2,
        "operations": [{"gate": "H", "row": 0}, {"gate": "CNOT", "controlRow": 0, "targetRow": 1}],
    })
    monkeypatch.setattr(QuantumCircuitDiagramHandler, "predict_structured", lambda self, *a, **k: parsed)

    reply = QuantumCircuitDiagramHandler(None).generate_complete_system("Create a Bell state")

    assert reply["model"]["cols"] == [["H", 1], ["•", "X"]]


# ---------------------------------------------------------------------------
# Removing one gate rewrites the whole circuit
# ---------------------------------------------------------------------------

LONG = {**BELL, "cols": [["H" if at % 2 else "X", 1] for at in range(40)], "classicalBitCount": 0}


def _remove_from_long_circuit(monkeypatch, dropped: set) -> tuple:
    """The reply when the model gives back every column its prompt shows, except *dropped*."""
    shown = []

    def answer(self, prompt, *args, **kwargs):
        shown.extend(re.findall(r"^- Col (\d+): q(\d+): (\w)", prompt, re.M))
        return QuantumModificationSpec(mode="replace", operations=[
            {"gate": gate, "row": int(row), "column": int(at)} for at, row, gate in shown if int(at) not in dropped])

    monkeypatch.setattr(QuantumCircuitDiagramHandler, "predict_structured", answer)
    reply = QuantumCircuitDiagramHandler(None).generate_modification("remove the gate in column 3", current_model=LONG)
    return shown, reply


def test_removing_a_gate_from_a_long_circuit_keeps_every_other_one(monkeypatch):
    """The model was shown 30 columns, so its rewrite lost all the ones after them."""
    shown, reply = _remove_from_long_circuit(monkeypatch, {3})
    assert len(shown) == 40
    assert reply["model"]["cols"] == [[1, 1] if at == 3 else col for at, col in enumerate(LONG["cols"])]
    assert "It no longer has: **1 × H (Hadamard)**." in reply["message"]


def test_a_rewrite_that_loses_more_gates_names_them(monkeypatch):
    _, reply = _remove_from_long_circuit(monkeypatch, {3, 5, 38})
    assert "It no longer has: **2 × H (Hadamard)**, **1 × X (Pauli-X/NOT)**." in reply["message"]


def test_a_gate_that_moved_or_is_written_another_way_is_not_lost():
    before = {"cols": [["Z^1/2", 1], ["Swap", 1]]}  # an old symbol, and a swap saved as one cell
    assert lost_gates(before, {"cols": [[1, 1], ["Swap", "Swap"], [1, "S"]]}) == []
    assert lost_gates(before, {"cols": [["S", 1]]}) == ["1 × SWAP"]
    assert lost_gates(None, before) == []
