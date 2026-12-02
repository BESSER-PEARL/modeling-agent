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
