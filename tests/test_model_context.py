"""The model summary an edit prompt carries lists every relationship of a mid-size model."""

from utilities.model_context import detailed_model_summary


def _rel(rid, rel_type, src, tgt, **extra):
    return rid, {"id": rid, "type": rel_type, "source": {"element": src}, "target": {"element": tgt}, **extra}


def test_every_flow_of_a_sixteen_task_process_is_listed():
    """After the agent built a 16-task process, 12 of its 18 flows were cut
    ('…and 12 more BPMN item(s)'), so an edit between two tasks found no flow."""
    elements = {
        "lane_a": {"id": "lane_a", "type": "BPMNSwimlane", "name": "Sales"},
        "lane_b": {"id": "lane_b", "type": "BPMNSwimlane", "name": "Warehouse"},
    }
    for i in range(16):
        tid = f"t{i}"
        elements[tid] = {"id": tid, "type": "BPMNTask", "name": f"Task {i}", "owner": "lane_a" if i < 8 else "lane_b"}
    flows = [(f"t{i}", f"t{i + 1}") for i in range(15)] + [("t0", "t5"), ("t3", "t9"), ("t7", "t15")]
    relationships = dict(_rel(f"f{n}", "BPMNFlow", s, t) for n, (s, t) in enumerate(flows))

    summary = detailed_model_summary({"elements": elements, "relationships": relationships}, "BPMN")

    for s, t in flows:
        assert f"Flow: [{s}] {elements[s]['name']} -> [{t}] {elements[t]['name']}" in summary
    assert "more BPMN item" not in summary
    assert "Flows (18)" in summary


def test_every_transition_of_an_order_lifecycle_is_listed():
    """An order lifecycle with 10 states and 14 transitions showed 8 of them, so
    'add a guard to the Shipped -> Delivered transition' had nothing to edit."""
    names = ["Created", "Paid", "Packed", "Shipped", "Delivered", "Returned",
             "Refunded", "Cancelled", "OnHold", "Closed"]
    elements = {f"s{i}": {"id": f"s{i}", "type": "State", "name": n} for i, n in enumerate(names)}
    pairs = [(i, i + 1) for i in range(9)] + [(0, 7), (1, 7), (3, 8), (8, 3), (4, 9)]
    relationships = dict(
        _rel(f"r{n}", "StateTransition", f"s{a}", f"s{b}", name=f"e{n}") for n, (a, b) in enumerate(pairs)
    )

    summary = detailed_model_summary({"elements": elements, "relationships": relationships}, "StateMachineDiagram")

    for n, (a, b) in enumerate(pairs):
        assert f"Transition: {names[a]} -> {names[b]} e{n}" in summary
    assert "Transitions (14)" in summary


def test_every_dependency_of_a_component_diagram_is_listed():
    """A component diagram with 14 dependencies showed 7, so 'remove the
    dependency from Billing to Ledger' could not be matched."""
    elements = {f"c{i}": {"id": f"c{i}", "type": "Component", "name": f"Comp{i}"} for i in range(12)}
    pairs = [(i, (i + 1) % 12) for i in range(12)] + [(0, 5), (2, 7)]
    relationships = dict(
        _rel(f"d{n}", "ComponentDependency", f"c{a}", f"c{b}") for n, (a, b) in enumerate(pairs)
    )

    summary = detailed_model_summary({"elements": elements, "relationships": relationships}, "ComponentDiagram")

    for a, b in pairs:
        assert f"Dependency: [c{a}] Comp{a} --uses--> [c{b}] Comp{b}" in summary
    assert "Dependencies (14)" in summary


def test_every_dependency_of_a_deployment_diagram_is_listed():
    """The deployment summary cut its dependencies at the same shared 25-line cap."""
    elements = {f"n{i}": {"id": f"n{i}", "type": "DeploymentNode", "name": f"Node{i}"} for i in range(12)}
    pairs = [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (3, 9)]
    relationships = dict(
        _rel(f"d{n}", "DeploymentDependency", f"n{a}", f"n{b}") for n, (a, b) in enumerate(pairs)
    )

    summary = detailed_model_summary({"elements": elements, "relationships": relationships}, "DeploymentDiagram")

    for a, b in pairs:
        assert f"Dependency: [n{a}] Node{a} ---> [n{b}] Node{b}" in summary
    assert "Dependencies (14)" in summary


def test_the_class_summary_shows_what_an_attribute_an_end_and_a_method_carry():
    """The edit call reads this summary: what it does not show, the model cannot change back.
    Flags, default, visibility, end roles and the association class were missing, and a
    method was cut at its first colon ("cancel(reason")."""
    from utilities.model_context import detailed_model_summary

    def attr(aid, owner, name, type_, **more):
        return {"id": aid, "name": f"+ {name}: {type_}", "type": "ClassAttribute", "owner": owner,
                "attributeType": type_, **more}

    model = {"elements": {
        "c1": {"id": "c1", "name": "Student", "type": "Class"},
        "c2": {"id": "c2", "name": "Course", "type": "Class"},
        "c3": {"id": "c3", "name": "Enrollment", "type": "Class"},
        "a1": attr("a1", "c1", "number", "str", isExternalId=True, maxLength=10),
        "a2": attr("a2", "c1", "nick", "str", isOptional=True, visibility="private", defaultValue="none"),
        "a3": attr("a3", "c1", "average", "float", isDerived=True, minValue=0, maxValue=20),
        "a4": attr("a4", "c2", "code", "int", isId=True),
        "a5": attr("a5", "c2", "title", "str"),
        "m1": {"id": "m1", "name": "+ cancel(reason: str): bool", "type": "ClassMethod", "owner": "c2"},
    }, "relationships": {
        "r1": {"id": "r1", "type": "ClassBidirectional", "name": "enrolls",
               "source": {"element": "c1", "multiplicity": "0..*", "role": "students"},
               "target": {"element": "c2", "multiplicity": "0..*", "role": "courses"}},
        "r2": {"id": "r2", "type": "ClassLinkRel", "source": {"element": "r1"}, "target": {"element": "c3"}},
    }}
    summary = detailed_model_summary(model, "ClassDiagram", every_class=True)

    assert "Student | attributes: number: str(10)!, - nick: str? = none, /average: float [0..20]" in summary
    assert "Course | attributes: code: int {id}, title: str | methods: cancel(reason: str): bool" in summary
    assert ('Student -> Course (association) [Student 0..* role students, Course 0..* role courses] '
            '"enrolls" with association class Enrollment') in summary


def test_the_values_of_an_enumeration_are_shown_as_stored():
    """+1 and -1 were both shown as 1, so the model could not name the one the user meant."""
    names = ["+1", "-1", "16:9", "C#", "LOW", "+ HIGH: str"]
    elements = {"e": {"type": "Enumeration", "name": "Vote", "owner": None}}
    elements.update({f"v{i}": {"type": "ClassAttribute", "name": n, "owner": "e"} for i, n in enumerate(names)})
    summary = detailed_model_summary({"elements": elements, "relationships": {}}, "ClassDiagram")
    assert "+1, -1, 16:9, C#, LOW, HIGH" in summary
