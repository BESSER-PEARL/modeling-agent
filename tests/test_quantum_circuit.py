"""Quantum circuit placement: where appended and freshly built gates land."""

from diagram_handlers.types.quantum_circuit_diagram_handler import QuantumCircuitDiagramHandler
from schemas.quantum_circuit import QuantumModificationSpec, SystemQuantumCircuitSpec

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
