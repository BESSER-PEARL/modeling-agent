"""An abstract base declared as the CHILD of its own subclasses.

On the hotel benchmark prompt the spec shipped

    Inheritance  Person -> Guest
    Inheritance  Person -> Employee

with Person marked abstract. The converter reads source as the SUBCLASS, so the
domain model came out as "Person extends Guest" and "Person extends Employee":
an abstract class multiply inheriting from two concrete ones, exactly backwards
from the spec's "two specialised kinds of persons exist".

Nothing caught it. ``DomainModel.validate()`` checks that both ends EXIST, never
that the direction is sensible, so the model validated CLEAN and reached code
generation inverted. The benchmark's own known-good model has it the right way
round (source=Guest -> target=Person), which is the control for the convention.

The signal is the SHARED SOURCE. A base extended by two kinds appears as two
links sharing a TARGET; the inverted form shares a SOURCE. A class asked to
inherit from two unrelated classes looks the same, so there the request decides.

Keying on ``isAbstract`` is wrong: a spec can emit the direction CORRECTLY
(``Employee -> Person``) while marking *Employee* abstract and Person concrete
-- an abstract-child rule would invert a correct hierarchy. Pinned below.
"""
import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler


@pytest.fixture
def handler():
    return ClassDiagramHandler(None)


def _spec(classes, rels):
    return {"classes": [dict(c) for c in classes],
            "relationships": [dict(r) for r in rels]}


def _pairs(spec):
    return [(r["source"], r["target"]) for r in spec["relationships"]]


PERSON = {"className": "Person", "isAbstract": True}
GUEST = {"className": "Guest"}
EMPLOYEE = {"className": "Employee"}


def test_the_live_hotel_inversion_is_corrected(handler):
    """The regression, verbatim from the reported run."""
    spec = _spec([PERSON, GUEST, EMPLOYEE], [
        {"type": "Inheritance", "source": "Person", "target": "Guest"},
        {"type": "Inheritance", "source": "Person", "target": "Employee"},
    ])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("Guest", "Person"), ("Employee", "Person")]


def test_a_correct_hierarchy_is_left_alone(handler):
    """Must not flip what the benchmark model already gets right."""
    spec = _spec([PERSON, GUEST, EMPLOYEE], [
        {"type": "Inheritance", "source": "Guest", "target": "Person"},
        {"type": "Inheritance", "source": "Employee", "target": "Person"},
    ])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("Guest", "Person"), ("Employee", "Person")]


def test_the_abstract_flag_does_not_arbitrate_direction(handler):
    """Observed spec, verbatim: correct direction, flag on the WRONG
    class. An abstract-child rule would invert this. It must not move."""
    spec = _spec([{"className": "Person"},
                  {"className": "Employee", "isAbstract": True},
                  {"className": "Guest"}],
                 [{"type": "Inheritance", "source": "Employee", "target": "Person"},
                  {"type": "Inheritance", "source": "Guest", "target": "Person"}])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("Employee", "Person"), ("Guest", "Person")]


@pytest.mark.parametrize("classes, why", [
    ([{"className": "A"}, {"className": "B"}],
     "a lone link has no shared end to judge by"),
    ([{"className": "A", "isAbstract": True}, {"className": "B"}],
     "still a lone link -- the abstract flag is not evidence"),
])
def test_a_lone_link_is_left_alone(handler, classes, why):
    spec = _spec(classes, [{"type": "Inheritance", "source": "A", "target": "B"}])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("A", "B")], why


def test_a_genuine_diamond_is_left_alone(handler):
    """Two links sharing a TARGET is the normal shape and must never flip."""
    spec = _spec([{"className": "P"}, {"className": "X"}, {"className": "Y"}],
                 [{"type": "Inheritance", "source": "X", "target": "P"},
                  {"type": "Inheritance", "source": "Y", "target": "P"}])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("X", "P"), ("Y", "P")]


def test_associations_are_not_inheritance(handler):
    """An abstract class on either end of an ASSOCIATION is ordinary."""
    spec = _spec([PERSON, GUEST], [
        {"type": "Association", "source": "Person", "target": "Guest", "name": "contact"},
    ])

    handler._fix_inverted_inheritance(spec)

    assert _pairs(spec) == [("Person", "Guest")]


@pytest.mark.parametrize("rels", [
    [{"type": "Inheritance", "source": "Person", "target": "Nope"}],
    [{"type": "Inheritance", "source": "Person", "target": "Person"}],
    [{"type": "Inheritance"}],
])
def test_a_malformed_relationship_is_survived(handler, rels):
    """A dangling or self-referential end must not raise; a later guard owns it."""
    spec = _spec([PERSON, GUEST], rels)

    handler._fix_inverted_inheritance(spec)   # must not raise


def test_no_classes_is_survived(handler):
    handler._fix_inverted_inheritance({"classes": [], "relationships": []})
    handler._fix_inverted_inheritance({})


def test_a_class_with_two_parents_that_share_an_ancestor_is_left_as_written(handler):
    """A TeachingAssistant is a Student and an Employee, both a Person: the two
    used to become children of TeachingAssistant, so every student had its hours."""
    written = [
        {"type": "Inheritance", "source": "TeachingAssistant", "target": "Student"},
        {"type": "Inheritance", "source": "TeachingAssistant", "target": "Employee"},
        {"type": "Inheritance", "source": "Student", "target": "Person"},
        {"type": "Inheritance", "source": "Employee", "target": "Person"},
    ]
    spec = _spec([PERSON, EMPLOYEE, {"className": "Student"}, {"className": "TeachingAssistant"}], written)
    handler._fix_inverted_inheritance(spec)
    assert _pairs(spec) == [(r["source"], r["target"]) for r in written]


def test_a_hierarchy_of_two_levels_written_the_wrong_way_round_is_still_corrected(handler):
    """Vehicle "inherits" from Car and Truck, Car from Sedan and Coupe: no class above the supposed parents."""
    names = ["Vehicle", "Car", "Truck", "Sedan", "Coupe"]
    spec = _spec([{"className": n} for n in names], [
        {"type": "Inheritance", "source": "Vehicle", "target": "Car"},
        {"type": "Inheritance", "source": "Vehicle", "target": "Truck"},
        {"type": "Inheritance", "source": "Car", "target": "Sedan"},
        {"type": "Inheritance", "source": "Car", "target": "Coupe"},
    ])
    handler._fix_inverted_inheritance(spec)
    assert _pairs(spec) == [("Car", "Vehicle"), ("Truck", "Vehicle"), ("Sedan", "Car"), ("Coupe", "Car")]


# -- a class that is asked to be two things ------------------------------

class _Asked(ClassDiagramHandler):
    """Answers which classes are a special kind of all their parents."""

    def __init__(self, special_kinds):
        super().__init__(None)
        self.special_kinds, self.prompts = special_kinds, []

    def predict_structured(self, prompt, response_schema, **kwargs):
        self.prompts.append(prompt)
        if isinstance(self.special_kinds, Exception):
            raise self.special_kinds
        return response_schema(specialKinds=self.special_kinds)


CAR_BOAT = [
    {"type": "Inheritance", "source": "AmphibiousCar", "target": "Car"},
    {"type": "Inheritance", "source": "AmphibiousCar", "target": "Boat"},
]
CAR_BOAT_CLASSES = [{"className": n} for n in ("AmphibiousCar", "Car", "Boat")]


def test_a_class_asked_to_inherit_from_two_unrelated_classes_does():
    """Car and Boat used to become children of AmphibiousCar, and the reply said nothing."""
    handler = _Asked(["AmphibiousCar"])
    spec = _spec(CAR_BOAT_CLASSES, CAR_BOAT)

    handler._fix_inverted_inheritance(spec, "An amphibious car is both a car and a boat")

    assert _pairs(spec) == [("AmphibiousCar", "Car"), ("AmphibiousCar", "Boat")]
    assert "- AmphibiousCar: Car, Boat" in handler.prompts[0]
    assert "An amphibious car is both a car and a boat" in handler.prompts[0]


def test_each_class_with_several_parents_is_judged_on_its_own():
    handler = _Asked(["AmphibiousCar", "Unknown"])
    spec = _spec(CAR_BOAT_CLASSES + [PERSON, GUEST, EMPLOYEE], CAR_BOAT + [
        {"type": "Inheritance", "source": "Person", "target": "Guest"},
        {"type": "Inheritance", "source": "Person", "target": "Employee"},
    ])

    handler._fix_inverted_inheritance(spec, "Amphibious cars; persons are guests or employees")

    assert _pairs(spec) == [("AmphibiousCar", "Car"), ("AmphibiousCar", "Boat"),
                            ("Guest", "Person"), ("Employee", "Person")]
    assert len(handler.prompts) == 1


@pytest.mark.parametrize("answer", [[], RuntimeError("provider is down")])
def test_an_inverted_hierarchy_is_still_corrected_when_the_request_says_nothing_else(answer):
    spec = _spec([PERSON, GUEST, EMPLOYEE], [
        {"type": "Inheritance", "source": "Person", "target": "Guest"},
        {"type": "Inheritance", "source": "Person", "target": "Employee"},
    ])

    _Asked(answer)._fix_inverted_inheritance(spec, "Two kinds of persons exist: guests and employees")

    assert _pairs(spec) == [("Guest", "Person"), ("Employee", "Person")]


def test_an_ordinary_hierarchy_costs_no_call():
    handler = _Asked([])
    handler._fix_inverted_inheritance(_spec([PERSON, GUEST, EMPLOYEE], [
        {"type": "Inheritance", "source": "Guest", "target": "Person"},
        {"type": "Inheritance", "source": "Employee", "target": "Person"},
    ]), "Guests and employees are persons")

    assert handler.prompts == []


def test_a_class_with_two_parents_repeats_an_attribute_of_neither(handler):
    """Only the last parent was looked at; a repeated attribute fails the model's check."""
    spec = _spec([
        {"className": "Car", "attributes": [{"name": "wheels"}]},
        {"className": "Boat", "attributes": [{"name": "draft"}]},
        {"className": "AmphibiousCar", "attributes": [{"name": "wheels"}, {"name": "draft"}, {"name": "mode"}]},
    ], CAR_BOAT)

    handler._strip_shadowed_attributes(spec)

    assert spec["classes"][2]["attributes"] == [{"name": "mode"}]


def test_the_whole_design_keeps_both_parents(monkeypatch):
    """The guard gets the user's own words."""
    from schemas.compact_class_diagram import CompactSystemClassSpec

    handler = _Asked(["AmphibiousCar"])
    rel = {"k": "inher", "how_many_TARGET_for_one_SOURCE": "", "how_many_SOURCE_for_one_TARGET": "", "l": ""}
    monkeypatch.setattr(handler, "predict_two_pass_structured", lambda **kw: CompactSystemClassSpec(
        name="Vehicles",
        classes=[{"n": n, "a": [f"{n[:3].lower()}Code: str"], "m": [], "k": ""} for n in ("AmphibiousCar", "Car", "Boat")],
        rels=[{**rel, "f": "AmphibiousCar", "t": "Car"}, {**rel, "f": "AmphibiousCar", "t": "Boat"}],
        ocl=[],
    ))

    reply = handler.generate_complete_system("An amphibious car is both a car and a boat")

    assert _pairs(reply["systemSpec"]) == [("AmphibiousCar", "Car"), ("AmphibiousCar", "Boat")]
