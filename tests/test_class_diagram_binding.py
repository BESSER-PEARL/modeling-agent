"""Which class diagram grounds a GUI, object or state-machine step.

The editor binds a diagram to a class diagram by id (``references.ClassDiagram``,
``getReferencedDiagram`` in the editor) and falls back to the active class tab.
"""

from protocol.types import AssistantRequest, WorkspaceContext
from utilities.model_resolution import resolve_class_diagram, resolve_object_reference_diagram
from utilities.workspace_context import build_workspace_context_block


def _class_model(*names):
    return {
        "type": "ClassDiagram",
        "elements": {
            f"c-{name}": {"id": f"c-{name}", "type": "Class", "name": name, "attributes": [], "methods": []}
            for name in names
        },
        "relationships": {},
    }


LIBRARY = _class_model("Book", "Member")
SHOP = _class_model("Product", "Order")


def _two_class_tabs(active_type, bound_tab, references=None, class_index=0):
    tab = {"id": f"{active_type}-1", "title": active_type, "model": bound_tab}
    if references is not None:
        tab["references"] = references
    return AssistantRequest(
        diagram_type=active_type,
        current_model=bound_tab,
        context=WorkspaceContext(
            active_diagram_type=active_type,
            active_model=bound_tab,
            current_diagram_indices={"ClassDiagram": class_index},
            project_snapshot={
                "diagrams": {
                    "ClassDiagram": [
                        {"id": "cd-lib", "title": "Library", "model": LIBRARY},
                        {"id": "cd-shop", "title": "Shop", "model": SHOP},
                    ],
                    active_type: [tab],
                }
            },
        ),
    )


GUI_MODEL = {"pages": [{"id": "p1", "name": "Home"}]}
OBJECT_MODEL = {"type": "ObjectDiagram", "elements": {}, "relationships": {}}


def test_gui_steps_use_the_class_diagram_the_gui_tab_is_linked_to():
    """A GUI linked to the second class tab was built against the first (the active
    class tab), so its pages bound to classes the editor did not resolve."""
    request = _two_class_tabs("GUINoCodeDiagram", GUI_MODEL, {"ClassDiagram": "cd-shop"})

    assert resolve_class_diagram(request) is SHOP


def test_object_diagram_uses_the_class_diagram_it_is_linked_to():
    """Objects were instantiated from the active class tab, not the linked one."""
    request = _two_class_tabs("ObjectDiagram", OBJECT_MODEL, {"ClassDiagram": "cd-shop"})

    assert resolve_object_reference_diagram(request, None) is SHOP


def test_workspace_block_references_the_linked_class_diagram():
    """The prompt's 'Reference ClassDiagram' listed the active class tab's classes."""
    request = _two_class_tabs("GUINoCodeDiagram", GUI_MODEL, {"ClassDiagram": "cd-shop"})

    block = build_workspace_context_block(request, "GUINoCodeDiagram")
    reference = block.split("Reference ClassDiagram", 1)[1].split("Other diagrams in project", 1)[0]

    assert "Product" in reference
    assert "Book" not in reference


def test_without_a_live_reference_the_active_class_tab_is_used():
    deleted = _two_class_tabs("GUINoCodeDiagram", GUI_MODEL, {"ClassDiagram": "cd-gone"}, class_index=1)
    unlinked = _two_class_tabs("GUINoCodeDiagram", GUI_MODEL, None, class_index=1)

    assert resolve_class_diagram(deleted) is SHOP
    assert resolve_class_diagram(unlinked) is SHOP
