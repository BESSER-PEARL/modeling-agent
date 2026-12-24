"""BESSER side of ``test_object_filler_values.py``: how the backend reads the agent's objects.

Reads ``{"attributes": {name: type}, "literals": [...], "objects": [...]}`` on stdin and prints, per
object, the Python type each attribute value converts to, or ``{"skip": reason}``.
"""
import json
import logging
import sys

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])


def main():
    logging.disable(logging.CRITICAL)
    data = json.load(sys.stdin)
    try:
        from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml import (
            process_class_diagram, process_object_diagram,
        )
    except ImportError as exc:
        return {"skip": f"BESSER is not importable: {exc}"}

    def node(nid, ntype, node_data):
        return {"id": nid, "type": ntype, "position": {"x": 0, "y": 0}, "width": 160, "height": 100, "data": node_data}

    rows = [{"id": f"a-{n}", "name": n, "attributeType": t, "visibility": "public"}
            for n, t in data["attributes"].items()]
    classes = {"title": "Library", "model": {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [
        node("book", "class", {"name": "Book", "attributes": rows, "methods": []}),
        node("status", "class", {"name": "Status", "stereotype": "enumeration", "methods": [],
                                 "attributes": [{"id": f"l-{n}", "name": n} for n in data["literals"]]}),
    ]}}
    objects = {"title": "Books", "model": {"version": "4.0.0", "type": "ObjectDiagram", "edges": [], "nodes": [
        node(f"o{i}", "objectName", {
            "name": obj["objectName"], "classId": obj["classId"], "className": obj["className"], "methods": [],
            "attributes": [{"id": f"o{i}-{a['name']}", "name": a["name"], "attributeId": a["attributeId"],
                            "attributeType": a["type"], "value": a["value"]} for a in obj["attributes"]],
        }) for i, obj in enumerate(data["objects"])
    ]}}
    model = process_object_diagram(objects, process_class_diagram(classes))
    by_name = {obj.name: obj for obj in model.objects}
    return {"objects": [
        {slot.attribute.name: type(slot.value.value).__name__ for slot in by_name[obj["objectName"]].slots}
        for obj in data["objects"]
    ]}


print(json.dumps(main()))
