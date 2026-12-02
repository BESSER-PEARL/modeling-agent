"""The chips offered after a generation."""
import pytest

from conversation.suggestions import get_suggested_actions


@pytest.mark.parametrize("generator,label,prompt", [
    ("qiskit", "Add more gates", "add more quantum gates"),
    ("agent", "Add more intents", "add a new intent"),
])
def test_a_chip_that_edits_the_model_is_not_labelled_as_a_generation(generator, label, prompt):
    """After a Qiskit export, 'Generate another format' added quantum gates to
    the circuit instead of generating anything."""
    actions = get_suggested_actions("", "generation", generator_type=generator)
    assert actions[0] == {"label": label, "prompt": prompt}
