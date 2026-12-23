"""The class modify prompt carries the model once.

The modeling prompt already ends with the workspace block, which holds the
detailed summary of the open class diagram. The handler appended the same
summary again plus a relationship "impact" map: on a 20-class model about 59%
of the user prompt was repeated content, on every modify call.
"""
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from prompts import class_diagram as class_prompts
from prompts.fragments import DELETE_CLASS_CASCADE_RULE
from utilities.model_context import detailed_model_summary

_MODEL = {
    "elements": {
        "c-a": {"id": "c-a", "name": "Author", "type": "Class", "owner": None},
        "c-b": {"id": "c-b", "name": "Book", "type": "Class", "owner": None},
    },
    "relationships": {
        "r-1": {"id": "r-1", "type": "ClassBidirectional", "name": "writes",
                "source": {"element": "c-a", "role": "author", "multiplicity": "1"},
                "target": {"element": "c-b", "role": "books", "multiplicity": "*"}},
    },
}


def _user_prompt(user_request):
    _dup, _system, user_prompt = ClassDiagramHandler(None)._prepare_modification(
        user_request, _MODEL, raw_request="delete Book")
    return user_prompt


def test_summary_already_in_the_workspace_block_is_not_repeated():
    summary = detailed_model_summary(_MODEL, "ClassDiagram")
    prompt = _user_prompt(f"delete Book\n\nTarget diagram type: ClassDiagram\n{summary}")
    assert prompt.count(summary) == 1
    assert "Relationship dependencies" not in prompt


def test_summary_is_added_when_the_request_lacks_it():
    """A class modify from another tab gets no class summary in its workspace block."""
    prompt = _user_prompt("delete Book\n\nTarget diagram type: ClassDiagram")
    assert detailed_model_summary(_MODEL, "ClassDiagram") in prompt


def test_delete_needs_only_the_class_removal():
    """The editor removes every relationship touching a removed class, so the
    prompt no longer asks for one remove_element per relationship."""
    prompt = class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
    assert "relationshipName" not in DELETE_CLASS_CASCADE_RULE
    assert "remove_element for EVERY relationship" not in prompt
