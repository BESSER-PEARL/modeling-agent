"""Values the object-diagram handler fills in for attributes the LLM left out.

The filler tested name substrings before the type: ``id: int``, ``paid: bool``,
``width: float`` and ``validUntil: date`` all contain "id" and got "BOO001",
and ``country`` contains "count" and got "10". The backend then refused the
diagram ("attribute 'id' expects an integer, but received 'BOO001'").

The round trip runs in ``besser_object_probe.py`` with the checkout in
``BESSER_CHECKOUT`` (default: ``../BESSER``) and the interpreter in
``BESSER_PYTHON`` (default: this one), and skips when BESSER is not importable.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from diagram_handlers.types.object_diagram_handler import ObjectDiagramHandler
from schemas.object_diagram import SystemObjectSpec

_HERE = Path(__file__).resolve().parent
_CHECKOUT = Path(os.environ.get("BESSER_CHECKOUT") or _HERE.parent.parent / "BESSER")
_PYTHON = os.environ.get("BESSER_PYTHON") or sys.executable

_ATTRIBUTES = {
    "id": "int", "title": "str", "width": "float", "price": "float", "paid": "bool", "copyCount": "int",
    "validUntil": "date", "createdDate": "datetime", "updateTime": "time", "holidayLength": "timedelta",
    "country": "str", "book_id": "str", "authorName": "str", "status": "Status",
}
_REFERENCE = {
    "type": "ClassDiagram",
    "elements": {
        "book": {"id": "book", "type": "Class", "name": "Book", "attributes": [f"a-{n}" for n in _ATTRIBUTES]},
        **{f"a-{n}": {"id": f"a-{n}", "type": "ClassAttribute", "name": n, "attributeType": t, "owner": "book"}
           for n, t in _ATTRIBUTES.items()},
        "status": {"id": "status", "type": "Enumeration", "name": "Status", "attributes": ["l-new", "l-used"]},
        "l-new": {"id": "l-new", "type": "ClassAttribute", "name": "NEW", "owner": "status"},
        "l-used": {"id": "l-used", "type": "ClassAttribute", "name": "USED", "owner": "status"},
    },
    "relationships": {},
}


@pytest.fixture
def objects(monkeypatch):
    """The two books of a reply that gives only their titles."""
    spec = SystemObjectSpec.model_validate({
        "systemName": "Library",
        "objects": [{"objectName": name, "className": "Book", "attributes": [{"name": "title", "value": name}]}
                    for name in ("dune", "emma")],
        "links": [],
    })
    monkeypatch.setattr(ObjectDiagramHandler, "predict_structured", lambda self, *a, **k: spec)
    reply = ObjectDiagramHandler(None).generate_complete_system("two books", reference_diagram=_REFERENCE)
    return reply["systemSpec"]["objects"]


def test_a_filled_in_value_fits_the_type_of_its_attribute(objects):
    first, second = ({a["name"]: a["value"] for a in obj["attributes"]} for obj in objects)
    assert first == {
        "id": "1", "title": "dune", "width": "1.0", "price": "99.99", "paid": "true", "copyCount": "10",
        "validUntil": "2026-01-01", "createdDate": "2026-01-01T10:00:00", "updateTime": "10:00:00",
        "holidayLength": "1:00:00",
        "country": "sample_country_1", "book_id": "BOO001", "authorName": "Book1", "status": "USED",
    }
    assert (second["id"], second["book_id"]) == ("2", "BOO002")


def test_the_backend_reads_every_filled_in_value_as_its_type(objects):
    args = [_PYTHON, str(_HERE / "besser_object_probe.py")]
    if (_CHECKOUT / "besser").is_dir():
        args.append(str(_CHECKOUT))
    proc = subprocess.run(args, input=json.dumps({"attributes": _ATTRIBUTES, "literals": ["NEW", "USED"],
                                                  "objects": objects}),
                          capture_output=True, text=True, timeout=300, cwd=str(_HERE))
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if "skip" in report:
        pytest.skip(report["skip"])
    kinds = {**_ATTRIBUTES, "status": "EnumerationLiteral"}
    assert report == {"objects": [kinds, kinds]}
