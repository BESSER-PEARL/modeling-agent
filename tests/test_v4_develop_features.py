"""Develop's 8.2.0 handler features on models the React Flow editor sends.

Develop wrote these features and their tests against v3 (Apollon) models. The
React Flow editor sends v4 ``{nodes, edges}``; the agent converts them to v3 at
the protocol boundary (``protocol.v4_to_v3``), so each feature must give the
same result on the converted model. Each test here builds the v4 shape of a
model one of develop's tests uses and checks the same outcome.
"""

from diagram_handlers.types.agent_diagram_handler import AgentDiagramHandler
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from protocol.v4_to_v3 import convert_v4_model_to_v3
from utilities.class_metadata import extract_class_metadata
from utilities.model_context import detailed_model_summary


def _class(cid, name, attributes=(), stereotype=None, x=0):
    data = {"name": name, "attributes": list(attributes), "methods": []}
    if stereotype:
        data["stereotype"] = stereotype
    return {"id": cid, "type": "class", "position": {"x": x, "y": 0}, "width": 200, "height": 80, "data": data}


def _attr(aid, name, attribute_type="str", **extra):
    return {"id": aid, "name": name, "attributeType": attribute_type, "visibility": "public", **extra}


def _edge(eid, etype, source, target, **data):
    return {"id": eid, "type": etype, "source": source, "target": target, "data": {"points": [], **data}}


def _v4(diagram_type, nodes, edges=()):
    return {"version": "4.0.0", "type": diagram_type, "nodes": list(nodes), "edges": list(edges)}


# --- class diagram: add_class of a class the diagram has (test_class_modification_missing_target) ---


def _library_v4():
    return convert_v4_model_to_v3(
        _v4(
            "ClassDiagram",
            [
                _class("c-pub", "Publication", [_attr("a-title", "title")], stereotype="Abstract"),
                _class("c-author", "Author", x=300),
                _class("c-book", "Book", [_attr("a-isbn", "isbn")], x=600),
            ],
            [
                _edge("r1", "ClassBidirectional", "c-pub", "c-author"),
                _edge("r2", "ClassInheritance", "c-book", "c-pub"),
            ],
        )
    )


def _modify(ops, model, request="update the diagram"):
    from schemas import ClassModificationResponse

    handler = ClassDiagramHandler(llm=None)
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def test_add_class_of_an_existing_v4_class_adds_only_its_new_members():
    result = _modify(
        [
            {
                "action": "add_class",
                "target": {},
                "changes": {
                    "className": "Publication",
                    "attributes": [{"name": "title", "type": "str"}, {"name": "doi", "type": "str"}],
                },
            }
        ],
        _library_v4(),
    )
    mods = result.get("modifications") or [result.get("modification")]
    assert [m["action"] for m in mods] == ["add_attribute"]
    assert mods[0]["target"] == {"className": "Publication"}
    assert mods[0]["changes"]["name"] == "doi"


def test_a_v4_subclass_does_not_redeclare_an_inherited_attribute():
    result = _modify(
        [
            {
                "action": "add_class",
                "target": {},
                "changes": {"className": "Book", "attributes": [{"name": "title"}, {"name": "pages", "type": "int"}]},
            }
        ],
        _library_v4(),
        request="add pages to books",
    )
    mods = result.get("modifications") or [result.get("modification")]
    assert [m["changes"]["name"] for m in mods] == ["pages"]


def test_the_summary_of_a_v4_model_names_every_class_kind():
    model = convert_v4_model_to_v3(
        _v4(
            "ClassDiagram",
            [
                _class("c-pub", "Publication", [_attr("a-title", "title")], stereotype="Abstract"),
                _class("c-lend", "Lendable", stereotype="Interface"),
                _class("c-genre", "Genre", [_attr("l-1", "FICTION", ""), _attr("l-2", "POETRY", "")], "Enumeration"),
            ],
            [_edge("r1", "ClassBidirectional", "c-lend", "c-genre")],
        )
    )
    summary = detailed_model_summary(model, "ClassDiagram")
    assert "Classes (2): Publication, Lendable" in summary
    assert "  - Lendable (interface)" in summary
    assert "Enumerations (1): Genre {FICTION, POETRY}" in summary
    assert "Lendable -> Genre" in summary


# --- GUI: an enumeration attribute becomes a select (test_gui_crud_forms) ---


def test_v4_enumeration_literals_reach_the_gui_class_metadata():
    from tests.test_gui_crud_forms import SALE_STATES, SHOP_META

    v4 = _v4(
        "ClassDiagram",
        [
            _class(
                "c-sale",
                "Sale",
                [
                    _attr("a-ref", "reference"),
                    _attr("a-state", "state", "SaleState"),
                    _attr("a-memo", "memo", isOptional=True),
                    _attr("a-paid", "paid", "bool"),
                    _attr("a-channel", "channel", "Channel", isOptional=True),
                ],
            ),
            _class("e-channel", "Channel", [_attr("l-online", "Online", ""), _attr("l-store", "Store", "")], "Enumeration"),
            _class("e-state", "SaleState", [_attr(f"l-{i}", s, "") for i, s in enumerate(SALE_STATES)], "Enumeration"),
        ],
    )
    meta = extract_class_metadata(convert_v4_model_to_v3(v4))

    def _shape(metadata):
        return {
            c["name"]: [(a["name"], a.get("type"), bool(a.get("isOptional"))) for a in c.get("attributes", [])]
            for c in metadata
        }

    assert _shape(meta) == _shape(SHOP_META)


def test_v4_gui_form_offers_enumeration_literals_as_a_select():
    from tests.test_gui_crud_forms import _assert_enum_select, _controls, _forms, _generate, _nodes

    v4 = _v4(
        "ClassDiagram",
        [
            _class("c-sale", "Sale", [_attr("a-ref", "reference"), _attr("a-state", "state", "SaleState")]),
            _class(
                "e-state",
                "SaleState",
                [_attr(f"l-{i}", s, "") for i, s in enumerate(["Placed", "Shipped", "Delivered", "Cancelled"])],
                "Enumeration",
            ),
        ],
    )
    meta = extract_class_metadata(convert_v4_model_to_v3(v4))
    (form,) = _forms(
        _nodes(
            _generate(
                [
                    {
                        "name": "New sale",
                        "sections": [{"bind": {"kind": "form", "className": "Sale", "columns": ["reference", "state"]}}],
                    }
                ],
                meta,
            ),
            "New sale",
        )
    )
    _assert_enum_select(_controls(form)["state"])


# --- agent diagram: an add_transition with no usable trigger (test_agent_modification_safety) ---


def _agent_v4(with_transition):
    nodes = [
        {"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "data": {"name": "ask", "bodies": []}},
        {"id": "s2", "type": "AgentState", "position": {"x": 300, "y": 0}, "data": {"name": "wrong", "bodies": []}},
        {"id": "s3", "type": "AgentState", "position": {"x": 600, "y": 0}, "data": {"name": "right", "bodies": []}},
        {"id": "i1", "type": "AgentIntent", "position": {"x": 0, "y": 300}, "data": {"name": "Yes"}},
    ]
    edges = []
    if with_transition:
        edges.append(
            _edge(
                "t1",
                "AgentStateTransition",
                "s1",
                "s3",
                transitionType="predefined",
                predefined={"predefinedType": "when_intent_matched", "intentName": "Yes"},
            )
        )
    return convert_v4_model_to_v3(_v4("AgentDiagram", nodes, edges))


def _transition_mod(source, target, **changes):
    return {"action": "add_transition", "target": {"sourceStateName": source, "targetStateName": target}, "changes": changes}


def _kept(model, *mods):
    return AgentDiagramHandler(llm=None)._validate_modifications(list(mods), model)["kept"]


def test_next_to_a_v4_transition_an_untriggered_one_means_anything_else():
    (mod,) = _kept(_agent_v4(True), _transition_mod("ask", "wrong", condition="when_intent_matched"))
    assert mod["changes"]["condition"] == "when_no_intent_matched"


def test_alone_on_its_v4_state_an_untriggered_transition_continues():
    (mod,) = _kept(_agent_v4(False), _transition_mod("ask", "right"))
    assert mod["changes"]["condition"] == "auto"


def test_the_v4_initial_flag_is_not_counted_as_a_transition():
    model = _agent_v4(False)
    initial = {"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "data": {"name": "ask", "initial": True}}
    model = convert_v4_model_to_v3(_v4("AgentDiagram", [initial]))
    assert AgentDiagramHandler._existing_transition_counts(model) == {}


def test_v4_button_reply_fields_survive_the_conversion():
    body = {
        "id": "b1",
        "name": "",
        "replyType": "ws_options",
        "ws_options": "Yes\nNo",
        "ws_options_label": "Choisissez une option",
    }
    state = {"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "data": {"name": "ask", "bodies": [body]}}
    els = convert_v4_model_to_v3(_v4("AgentDiagram", [state]))["elements"]
    assert els["b1"]["replyType"] == "ws_options"
    assert els["b1"]["ws_options"] == "Yes\nNo"
    assert els["b1"]["ws_options_label"] == "Choisissez une option"
