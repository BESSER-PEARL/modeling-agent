"""
Quantum Circuit Diagram Handler
Handles generation of QuantumCircuitDiagram models.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from ..core.base_handler import BaseDiagramHandler
from llm.model_config import MODEL_GENERATION_LARGE, MODEL_GENERATION_SMALL
from prompts import quantum_circuit as quantum_prompts
from schemas import SystemQuantumCircuitSpec, QuantumModificationSpec
from utilities.model_context import detailed_model_summary, lost_gates
from protocol.actions import Action, model_reply

DEFAULT_QUBITS = 5
MAX_QUBITS = 12

# ---------------------------------------------------------------------------
# Gate type → serialized col symbol mapping.
# These MUST match the frontend's mapGateToQuirkSymbol / typeMap exactly so
# that the circuit editor can deserialize whatever the handler produces.
# ---------------------------------------------------------------------------
GATE_SYMBOLS = {
    # ---- Probes ----
    "MEASURE": "Measure",
    "MEASURE_X": "Measure X",
    "MEASURE_Y": "Measure Y",
    # CONTROL → "•" and ANTI_CONTROL → "◦" handled in _operation_to_placements

    # ---- Half Turns ----
    "H": "H",
    "X": "X",
    "Y": "Y",
    "Z": "Z",
    "SWAP": "Swap",

    # ---- Quarter Turns ----
    "S": "S",                   # SGate type='Z^½', serialised via label fallback
    "S_DAG": "Z^-½",
    "V": "V",                   # VGate type='X^½', serialised via label fallback
    "V_DAG": "X^-½",
    "SQRT_Y": "Y^½",
    "SQRT_Y_DAG": "Y^-½",

    # ---- Eighth Turns ----
    "T": "Z^¼",
    "T_DAG": "Z^-¼",
    "SQRT_SQRT_X": "X^¼",
    "SQRT_SQRT_X_DAG": "X^-¼",
    "SQRT_SQRT_Y": "Y^¼",
    "SQRT_SQRT_Y_DAG": "Y^-¼",

    # ---- Spinning (time-dependent) ----
    "Z_POW_T": "Z^t",
    "Z_POW_NEG_T": "Z^-t",
    "Y_POW_T": "Y^t",
    "Y_POW_NEG_T": "Y^-t",
    "X_POW_T": "X^t",
    "X_POW_NEG_T": "X^-t",

    # ---- Parametrized Rotations ----
    "X_POW": "X^t",
    "Y_POW": "Y^t",
    "Z_POW": "Z^t",
    "EXP_X": "Exp(-iXt)",
    "EXP_Y": "Exp(-iYt)",
    "EXP_Z": "Exp(-iZt)",

    # ---- Frequency ----
    "QFT": "QFT",
    "QFT_DAG": "QFT†",
    "PHASE_GRADIENT": "Grad",
    "PHASE_GRADIENT_DAG": "Grad†",
    "PHASE_GRADIENT_INV": "Grad⁻¹",
    "PHASE_GRADIENT_INV_DAG": "Grad⁻¹†",

    # ---- Arithmetic ----
    "INC": "+=1",
    "DEC": "-=1",
    "ADD": "+=A",
    "SUB": "-=A",
    "MUL": "*=A",
    "ADD_AB": "+AB",
    "SUB_AB": "-AB",
    "MUL_INV": "×A⁻¹",

    # ---- Modular Arithmetic ----
    "MOD_ADD": "+A mod R",
    "MOD_SUB": "-A mod R",
    "MOD_MUL": "*A mod R",
    "MOD_INV_MUL": "/A mod R",
    "MOD_INC": "+1 mod R",
    "MOD_DEC": "-1 mod R",
    "MOD_MUL_B": "*B mod R",
    "MOD_MUL_B_INV": "*B A⁻¹ mod R",

    # ---- Compare / Logic ----
    "COMPARE": "A < B",
    "GREATER_THAN": "A > B",
    "LESS_EQUAL": "A ≤ B",
    "GREATER_EQUAL": "A ≥ B",
    "EQUAL": "A = B",
    "NOT_EQUAL": "A ≠ B",
    "COMPARE_A_LT": "Input < A",
    "COMPARE_A_GT": "Input > A",
    "COMPARE_A_EQ": "Input = A",
    "COUNT_1S": "Count 1s",
    "CYCLE_BITS": "Cycle",
    "XOR": "⊕",

    # ---- Order ----
    "REVERSE_BITS": "Reverse",
    "ROTATE_BITS_LEFT": "<<",
    "ROTATE_BITS_RIGHT": ">>",
    # INTERLEAVE / DEINTERLEAVE → "<<N" handled in _operation_to_placements

    # ---- Scalar ----
    "ONE": "1",              # string "1", distinct from integer 1 (empty)
    "MINUS_ONE": "-1",
    "PHASE_I": "i",
    "PHASE_MINUS_I": "-i",
    "PHASE_SQRT_I": "√i",
    "PHASE_SQRT_MINUS_I": "√-i",

    # ---- Displays ----
    "PROB": "Chance",
    "AMPLITUDE": "Amps",
    "BLOCH": "Bloch",
    "DENSITY": "Density",
}

# Default heights for multi-qubit gates (height > 1).
MULTI_QUBIT_HEIGHTS: Dict[str, int] = {
    "SWAP": 2,
    "QFT": 2, "QFT_DAG": 2,
    "PHASE_GRADIENT": 2, "PHASE_GRADIENT_DAG": 2,
    "PHASE_GRADIENT_INV": 2, "PHASE_GRADIENT_INV_DAG": 2,
    "ADD": 2, "SUB": 2, "MUL": 2, "MUL_INV": 2,
    "ADD_AB": 3, "SUB_AB": 3,
    "MOD_ADD": 2, "MOD_SUB": 2, "MOD_MUL": 2, "MOD_INV_MUL": 2,
    "MOD_INC": 2, "MOD_DEC": 2,
    "MOD_MUL_B": 3, "MOD_MUL_B_INV": 3,
    "COMPARE": 2, "GREATER_THAN": 2, "LESS_EQUAL": 2, "GREATER_EQUAL": 2,
    "EQUAL": 2, "NOT_EQUAL": 2,
    "COUNT_1S": 2, "CYCLE_BITS": 2, "XOR": 2,
    "REVERSE_BITS": 2, "ROTATE_BITS_LEFT": 2, "ROTATE_BITS_RIGHT": 2,
    "INTERLEAVE": 6, "DEINTERLEAVE": 6,
    "FUNCTION": 2, "ORACLE": 2, "UNITARY": 2,
}

# Gate types that use the __FUNC__ serialization prefix.
FUNCTION_GATE_TYPES = {"FUNCTION", "ORACLE", "UNITARY"}


def _to_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except Exception:
        return fallback


def _normalize_qubit_count(value: Any, fallback: int = DEFAULT_QUBITS) -> int:
    parsed = _to_int(value, fallback)
    if parsed < 1:
        return fallback
    return min(parsed, MAX_QUBITS)


def _default_quantum_model(qubit_count: int = DEFAULT_QUBITS) -> Dict[str, Any]:
    return {
        "cols": [],
        "gates": [],
        "gateMetadata": {},
        "classicalBitCount": 0,
        "version": "1.0.0",
        "qubitCount": qubit_count,
    }


def _normalize_quantum_model(candidate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(candidate, dict):
        return _default_quantum_model()

    model = copy.deepcopy(candidate)
    cols = model.get("cols")
    if not isinstance(cols, list):
        cols = []
    model["cols"] = cols
    model["gates"] = model.get("gates") if isinstance(model.get("gates"), list) else []
    model["gateMetadata"] = model.get("gateMetadata") if isinstance(model.get("gateMetadata"), dict) else {}
    model["classicalBitCount"] = _to_int(model.get("classicalBitCount"), 0)
    model["version"] = model.get("version") if isinstance(model.get("version"), str) else "1.0.0"

    inferred_qubits = 0
    for col in cols:
        if isinstance(col, list):
            inferred_qubits = max(inferred_qubits, len(col))
    # MAX_QUBITS limits what the assistant builds, never a circuit that is there.
    stated_qubits = _to_int(model.get("qubitCount"), 0)
    model["qubitCount"] = max(stated_qubits, inferred_qubits) if stated_qubits > 0 else max(inferred_qubits, DEFAULT_QUBITS)

    for index, col in enumerate(cols):
        if not isinstance(col, list):
            cols[index] = [1] * model["qubitCount"]
            continue
        if len(col) < model["qubitCount"]:
            cols[index] = col + [1] * (model["qubitCount"] - len(col))

    return model


_GATE_ALIASES: Dict[str, str] = {
    # Controlled gates
    "CX": "CNOT", "CNOT": "CNOT",
    "CZ": "CZ", "CONTROLLED_Z": "CZ",
    "CY": "CY", "CONTROLLED_Y": "CY",
    "SWAP_PAIR": "SWAP_PAIR", "SWAP2": "SWAP_PAIR",
    "TOFFOLI": "TOFFOLI", "CCX": "TOFFOLI", "CCNOT": "TOFFOLI",
    # Common readable aliases → canonical names
    "HADAMARD": "H",
    "NOT": "X", "PAULI_X": "X", "BIT_FLIP": "X",
    "PAULI_Y": "Y",
    "PAULI_Z": "Z", "PHASE_FLIP": "Z",
    "S_GATE": "S", "PHASE_90": "S", "SQRT_Z": "S",
    "S_DAGGER": "S_DAG", "SDG": "S_DAG",
    "SQRT_X": "V", "V_GATE": "V",
    "V_DAGGER": "V_DAG", "VDG": "V_DAG",
    "SQRT_Y_DAGGER": "SQRT_Y_DAG",
    "T_GATE": "T", "PHASE_45": "T",
    "T_DAGGER": "T_DAG", "TDG": "T_DAG",
    "RX": "X_POW", "RY": "Y_POW", "RZ": "Z_POW",
    "QUANTUM_FOURIER_TRANSFORM": "QFT",
    "QFT_DAGGER": "QFT_DAG", "INVERSE_QFT": "QFT_DAG", "IQFT": "QFT_DAG",
    "GRAD": "PHASE_GRADIENT",
    "INCREMENT": "INC", "DECREMENT": "DEC",
    "ADDITION": "ADD", "SUBTRACT": "SUB", "SUBTRACTION": "SUB",
    "MULTIPLY": "MUL", "MULTIPLICATION": "MUL",
    "LESS_THAN": "COMPARE",
    "REVERSE": "REVERSE_BITS",
    "ROL": "ROTATE_BITS_LEFT", "ROR": "ROTATE_BITS_RIGHT",
    "IDENTITY_SCALAR": "ONE",
    "CHANCE": "PROB", "AMPS": "AMPLITUDE",
    "MEAS": "MEASURE", "MEASUREMENT": "MEASURE",
    "CTRL": "CONTROL", "ANTI_CTRL": "ANTI_CONTROL",
    "FUNC": "FUNCTION",
}


def _normalize_gate_name(value: Any) -> str:
    if not isinstance(value, str):
        return "H"

    normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
    return _GATE_ALIASES.get(normalized, normalized)


def _ensure_column(cols: List[List[Any]], index: int, qubit_count: int) -> None:
    while len(cols) <= index:
        cols.append([1] * qubit_count)


def _place_symbol(col: List[Any], row: int, symbol: Any) -> None:
    if row < 0 or row >= len(col):
        return
    col[row] = symbol


def _operation_to_placements(operation: Dict[str, Any]) -> Tuple[Optional[int], List[Tuple[int, Any]], Optional[Dict[str, Any]]]:
    """Convert a high-level operation dict into concrete (row, symbol) placements.

    Returns ``(column_or_None, placements, gate_metadata_or_None)`` where
    *gate_metadata* is only set for a gate that needs an entry in
    ``model["gateMetadata"]``: a function-style gate, or one whose stated height
    its symbol does not say.
    """
    gate_name = _normalize_gate_name(operation.get("gate"))
    explicit_column = operation.get("column")
    column = _to_int(explicit_column, -1) if explicit_column is not None else None

    # --- Controlled two-qubit gates (CNOT, CZ, CY) --------------------------
    if gate_name in {"CNOT", "CZ", "CY"}:
        control_row = _to_int(operation.get("controlRow"), 0)
        target_row = _to_int(operation.get("targetRow"), max(control_row + 1, 1))
        # control and target must be different qubits, else the control dot and
        # the gate symbol land in the same cell and one overwrites the other.
        if target_row == control_row:
            target_row = control_row + 1
        target_symbol = "X" if gate_name == "CNOT" else "Z" if gate_name == "CZ" else "Y"
        return column, [(control_row, "\u2022"), (target_row, target_symbol)], None

    # --- Toffoli (CCX): two controls + X target ------------------------------
    if gate_name == "TOFFOLI":
        ctrl1 = _to_int(operation.get("controlRow"), 0)
        ctrl2 = _to_int(operation.get("controlRow2"), max(ctrl1 + 1, 1))
        if ctrl2 == ctrl1:
            ctrl2 = ctrl1 + 1
        target_row = _to_int(operation.get("targetRow"), max(ctrl2 + 1, 2))
        if target_row in (ctrl1, ctrl2):  # all three qubits must be distinct
            target_row = max(ctrl1, ctrl2) + 1
        return column, [(ctrl1, "\u2022"), (ctrl2, "\u2022"), (target_row, "X")], None

    # --- SWAP (plain "SWAP" and legacy "SWAP_PAIR") --------------------------
    # The prompts tell the model to use "SWAP"; falling through to the
    # single-symbol default would drop targetRow, so handle both identically.
    if gate_name in {"SWAP", "SWAP_PAIR"}:
        row = _to_int(operation.get("row", operation.get("controlRow")), 0)
        target_row = _to_int(operation.get("targetRow"), row + 1)
        if target_row == row:
            target_row = row + 1
        return column, [(row, "Swap"), (target_row, "Swap")], None

    # --- Standalone CONTROL / ANTI_CONTROL -----------------------------------
    if gate_name == "CONTROL":
        row = _to_int(operation.get("row"), 0)
        return column, [(row, "\u2022")], None
    if gate_name == "ANTI_CONTROL":
        row = _to_int(operation.get("row"), 0)
        return column, [(row, "\u25E6")], None

    # --- Interleave / Deinterleave → "<<N" -----------------------------------
    if gate_name in {"INTERLEAVE", "DEINTERLEAVE"}:
        row = _to_int(operation.get("row"), 0)
        height = _to_int(operation.get("height"), MULTI_QUBIT_HEIGHTS.get(gate_name, 6))
        symbol = f"<<{height}"
        return column, [(row, symbol)], None

    # --- Function gates → "__FUNC__<label>" + gateMetadata -------------------
    if gate_name in FUNCTION_GATE_TYPES:
        row = _to_int(operation.get("row"), 0)
        label = str(operation.get("label", gate_name[0] if gate_name == "FUNCTION" else gate_name.capitalize()))
        height = _to_int(operation.get("height"), MULTI_QUBIT_HEIGHTS.get(gate_name, 2))
        symbol = f"__FUNC__{label}"
        metadata = {
            "label": label,
            "type": gate_name,
            "isFunctionGate": True,
            "height": height,
        }
        return column, [(row, symbol)], metadata

    # --- Default: look up from GATE_SYMBOLS ----------------------------------
    row = _to_int(operation.get("row"), 0)
    symbol = GATE_SYMBOLS.get(gate_name, gate_name if gate_name else "H")
    height = _to_int(operation.get("height"), 0)
    if gate_name in MULTI_QUBIT_HEIGHTS and height >= 1:
        return column, [(row, symbol)], {"type": gate_name, "height": height}
    return column, [(row, symbol)], None


Cell = Tuple[int, int]  # (column, row)


def _cells_by_symbol(cols: List[List[Any]]) -> Dict[Any, List[Cell]]:
    """Where each gate symbol stands, by column. A swap written as a pair of cells is left out:
    the pair says how far it reaches."""
    cells: Dict[Any, List[Cell]] = {}
    for column, col in enumerate(cols):
        for row, symbol in enumerate(col):
            if symbol not in (1, None) and not (symbol == "Swap" and col.count("Swap") > 1):
                cells.setdefault(symbol, []).append((column, row))
    return cells


def _follow_gates(before: List[Cell], after: List[Cell]) -> List[Tuple[Cell, Cell]]:
    """Which of the same-named gates *before* is which *after*: one that is still in its place, else the
    next one of its qubit (a column put in front moves them all), else the next one of the circuit."""
    stayed = [cell for cell in after if cell in before]
    if len(stayed) in (len(before), len(after)):
        return [(cell, cell) for cell in stayed]
    pairs: List[Tuple[Cell, Cell]] = []
    for row in sorted({row for _, row in before}):
        old, new = ([cell for cell in cells if cell[1] == row] for cells in (before, after))
        if len(old) == len(new):
            pairs.extend(zip(old, new))
        else:
            pairs.extend((cell, cell) for cell in old if cell in new)
    old_rest = [cell for cell in before if cell not in {old for old, _ in pairs}]
    new_rest = [cell for cell in after if cell not in {new for _, new in pairs}]
    return pairs + list(zip(old_rest, new_rest))


def _carry_gate_data(
    before: Dict[str, Any], cols: List[List[Any]], metadata: Dict[str, Any], stated_heights: Dict[str, int],
) -> List[str]:
    """Give the gates of the rewritten circuit *cols* what the circuit *before* stores about them.

    An answer names a gate but cannot tell what is inside it, so a gate that is still there keeps it, moved or
    not; a height the answer states wins. Mutates *metadata*. Returns the names of the function gates
    of which several moved, so that which one holds which circuit is a guess.
    """
    stored = before["gateMetadata"]
    now = _cells_by_symbol(cols)
    unsure = []
    for symbol, old_cells in _cells_by_symbol(before["cols"]).items():
        data = [stored.get(f"{column}_{row}") for column, row in old_cells]
        new_cells = now.get(symbol, [])
        if not new_cells or not any(isinstance(d, dict) for d in data):
            continue
        pairs = _follow_gates(old_cells, new_cells)
        for (old_column, old_row), (column, row) in pairs:
            kept, key = stored.get(f"{old_column}_{old_row}"), f"{column}_{row}"
            if not isinstance(kept, dict):
                continue
            metadata[key] = {**metadata.get(key, {}), **copy.deepcopy(kept)}
            if key in stated_heights:
                metadata[key]["height"] = stated_heights[key]
        moved = any(old != new for old, new in pairs)
        alike = all(d == data[0] for d in data) and len(new_cells) <= len(old_cells)
        if moved and not alike and any(isinstance(d, dict) and d.get("nestedCircuit") for d in data):
            unsure.append(str(symbol).removeprefix("__FUNC__"))
    return unsure


class QuantumCircuitDiagramHandler(BaseDiagramHandler):
    """Handler for Quantum circuit diagram generation."""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that quantum circuit. Please try again or rephrase your request."
    _MODIFY_FAILURE_MESSAGE = "I couldn't process that circuit modification. Please try again or rephrase your request."

    def get_diagram_type(self) -> str:
        return "QuantumCircuitDiagram"

    def get_system_prompt(self) -> str:
        return quantum_prompts.SYSTEM_PROMPT

    def _apply_operations(
        self,
        model: Dict[str, Any],
        operations: List[Dict[str, Any]],
        append: bool,
        qubit_count_hint: Optional[int] = None,
        unsure: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """The circuit *model* with *operations* added, or rewritten as them. *unsure* collects the names
        ``_carry_gate_data`` returns."""
        normalized = _normalize_quantum_model(model)
        existing_cols = normalized.get("cols", []) if append else []

        # Seed from the existing register ONLY when appending; a fresh
        # generation sizes to the actual operations instead of flooring at
        # DEFAULT_QUBITS (a 2-qubit Bell state must not be padded to 5 qubits).
        max_row = (normalized.get("qubitCount", DEFAULT_QUBITS) - 1) if append else -1
        for op in operations:
            _, placements, metadata = _operation_to_placements(op)
            # A stated height needs its qubits: the backend refuses a gate that reaches below the last one.
            reach = metadata["height"] if metadata and op.get("height") is not None else 1
            for row, _ in placements:
                max_row = max(max_row, row + max(reach, 1) - 1)

        qubit_count = _normalize_qubit_count(qubit_count_hint, fallback=max(max_row + 1, 1))
        # MAX_QUBITS limits what the assistant builds, never a circuit that is there.
        there = min(_to_int(qubit_count_hint, 0), normalized["qubitCount"])
        qubit_count = max(qubit_count, max_row + 1, there, 1)

        cols: List[List[Any]] = []
        for col in existing_cols:
            if isinstance(col, list):
                normalized_col = col[:qubit_count] + ([1] * max(0, qubit_count - len(col)))
                cols.append(normalized_col)

        # Appended operations always land after the existing columns: explicit
        # columns keep their spacing, counted from the first one the model gave.
        explicit = [c for c in (_operation_to_placements(op)[0] for op in operations) if c is not None and c >= 0]
        offset = len(cols) - min(explicit) if append and explicit else 0
        next_free_column = max([len(cols)] + [c + offset + 1 for c in explicit])
        gate_metadata: Dict[str, Any] = normalized.get("gateMetadata", {}) if append else {}

        stated_heights: Dict[str, int] = {}
        measured_rows: set[int] = set()
        for op in operations:
            column, placements, metadata = _operation_to_placements(op)
            target_column = next_free_column if column is None or column < 0 else column + offset
            _ensure_column(cols, target_column, qubit_count)
            column_values = cols[target_column]
            for row, symbol in placements:
                _place_symbol(column_values, row, symbol)
                if isinstance(symbol, str) and symbol.upper().startswith("MEASURE"):
                    measured_rows.add(row)
            # Store what the symbol does not say, so the frontend can restore it
            if metadata is not None and placements:
                first_row = placements[0][0]
                gate_metadata[f"{target_column}_{first_row}"] = metadata
                if op.get("height") is not None:
                    stated_heights[f"{target_column}_{first_row}"] = metadata["height"]
            if column is None or column < 0:
                next_free_column += 1

        if not append:
            guessed = _carry_gate_data(normalized, cols, gate_metadata, stated_heights)
            if unsure is not None:
                unsure.extend(guessed)

        normalized["cols"] = cols
        normalized["qubitCount"] = qubit_count
        states = normalized.get("initialStates")
        if append and isinstance(states, list) and len(states) < qubit_count:
            normalized["initialStates"] = states + ["|0⟩"] * (qubit_count - len(states))
        # Allocate one classical bit per measured qubit so measurement results
        # have somewhere to go.
        existing_cbits = _to_int(normalized.get("classicalBitCount"), 0)
        normalized["classicalBitCount"] = max(existing_cbits, len(measured_rows))
        normalized["gateMetadata"] = gate_metadata
        return normalized

    _ALGORITHM_KEYWORDS = {
        "bell": ["bell state", "bell pair", "entangle two", "entangled pair"],
        "ghz": ["ghz", "greenberger"],
        "grover": ["grover", "search algorithm", "amplitude amplification"],
        "qft": ["qft", "fourier transform", "quantum fourier"],
        "deutsch": ["deutsch", "jozsa", "deutsch-jozsa"],
        "teleportation": ["teleport"],
        "bernstein": ["bernstein", "vazirani"],
        "superdense": ["superdense", "dense coding"],
        "phase": ["phase estimation"],
    }

    def _select_algorithm_templates(self, user_request: str) -> str:
        """Select only algorithm templates relevant to the user request.

        Returns the template text to inject into the prompt. For unknown
        requests, includes only Bell State and Grover's as compact examples.
        """
        request_lower = user_request.lower()
        matched = []
        for algo_key, keywords in self._ALGORITHM_KEYWORDS.items():
            if any(kw in request_lower for kw in keywords):
                matched.append(algo_key)

        if not matched:
            # Provide 2 compact examples for generic "create a quantum circuit" requests
            matched = ["bell", "grover"]

        templates = []
        for key in matched:
            if key in quantum_prompts.ALGORITHM_TEMPLATES:
                templates.append(quantum_prompts.ALGORITHM_TEMPLATES[key])

        header = quantum_prompts.ALGORITHM_TEMPLATES_HEADER
        return header + "\n\n".join(templates)

    def _prepare_system(self, user_request: str, existing_model: Dict[str, Any] = None, **kwargs) -> Tuple[str, str]:
        algorithm_section = self._select_algorithm_templates(user_request)
        return quantum_prompts.complete_system_prompt(algorithm_section), f"User Request: {user_request}"

    def _build_system(
        self, user_request: str, existing_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        system_prompt, user_prompt = prepared

        # Complete-system generation → LARGE tier (see model_config).
        parsed = self.predict_structured(
            user_prompt, SystemQuantumCircuitSpec, system_prompt=system_prompt,
            model=MODEL_GENERATION_LARGE,
        )
        spec = parsed.model_dump()

        operations = spec.get("operations") if isinstance(spec.get("operations"), list) else []
        typed_operations = [op for op in operations if isinstance(op, dict)]
        if not typed_operations:
            raise ValueError("No operations generated")

        algorithm_name = spec.get("algorithmName", "")

        model = self._apply_operations(
            _default_quantum_model(),
            typed_operations,
            append=False,
            qubit_count_hint=spec.get("qubitCount"),
        )

        step_count = len(model.get('cols', []))
        qubit_count = model.get('qubitCount', '?')
        algo_label = f" ({algorithm_name})" if algorithm_name else ""
        return model_reply(
            Action.INJECT_COMPLETE_SYSTEM,
            self.get_diagram_type(),
            model,
            (
                f"Built a quantum circuit{algo_label} with "
                f"**{step_count} column(s)** across **{qubit_count} qubit(s)**. "
                f"You can ask me to modify it, add more gates, or explain how it works!"
            ),
        )

    def _prepare_modification(self, user_request: str, current_model: Dict[str, Any] = None, **kwargs) -> Tuple[Dict[str, Any], str, str]:
        """``(base_model, context_block, system_prompt)``."""
        base_model = _normalize_quantum_model(current_model)

        # Build context from current circuit using centralized helper
        context_block = ''
        if current_model and isinstance(current_model, dict):
            # A rewrite holds only the gates the model was shown.
            summary = detailed_model_summary(current_model, 'QuantumCircuitDiagram', every_column=True)
            if summary:
                context_block = f"\n\n{summary}"

        return base_model, context_block, quantum_prompts.MODIFY_SYSTEM_PROMPT

    def _build_modification(
        self, user_request: str, current_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        base_model, context_block, prompt = prepared
        user_prompt = f"User Request: {user_request}{context_block}"
        # Modification → SMALL generation tier (latency-sensitive).
        parsed = self.predict_structured(
            user_prompt, QuantumModificationSpec, system_prompt=prompt,
            model=MODEL_GENERATION_SMALL,
        )
        spec = parsed.model_dump()

        operations = spec.get("operations") if isinstance(spec.get("operations"), list) else []
        typed_operations = [op for op in operations if isinstance(op, dict)]
        if not typed_operations:
            raise ValueError("No operations for modification")

        mode = str(spec.get("mode", "append")).strip().lower()
        append = mode != "replace"
        unsure: List[str] = []
        model = self._apply_operations(
            base_model,
            typed_operations,
            append=append,
            # A circuit rewritten without a number of qubits keeps those it has.
            qubit_count_hint=spec.get("qubitCount") or base_model["qubitCount"],
            unsure=unsure,
        )
        action_label = "updated" if append else "replaced"
        check = "".join(
            f" Several gates are called **{name}** and moved: please check what is inside each." for name in unsure)
        lost = lost_gates(base_model, model)
        gone = f" It no longer has: {', '.join(f'**{gate}**' for gate in lost)}." if lost else ""
        return model_reply(
            Action.MODIFY_MODEL,
            self.get_diagram_type(),
            model,
            f"Quantum circuit **{action_label}** with {len(typed_operations)} operation(s).{gone}{check} You can add more gates or change the circuit layout!",
        )

    def _modification_crash_reply(self, exc, user_request, current_model, *, prepared=None, **kwargs) -> Dict[str, Any]:
        # Every reply carries the circuit being edited (here: unchanged).
        return model_reply(
            Action.MODIFY_MODEL,
            self.get_diagram_type(),
            prepared[0],
            "I couldn't parse the requested modification, so the current circuit is unchanged. Try rephrasing, e.g. *'Add an X gate to qubit 1'*.",
        )
