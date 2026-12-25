"""Two classes may reach a third by the same role name.

A relationship's name is the role of its target end. "customer" reached from
Order and from Review is two ends of two classes, which is legal and usual.
A step used to rename the second one (``reviewCustomer``): the odd name went
into the generated app, and a rule that read ``self.customer`` on Review was
refused by BESSER ("Property 'customer' not found in context 'Review'") while
the reply said the rule had been added. In saved production logs the step
fired in about one generation in three.
"""

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from schemas.compact_class_diagram import CompactSystemClassSpec

RULE = "context Review inv notBlocked: self.customer.blocked = false"


def _generate(rels, ocl=()):
    handler = ClassDiagramHandler(llm=None)
    answer = CompactSystemClassSpec(
        name="Shop",
        classes=[
            {"n": "Customer", "a": ["name: str", "blocked: bool"], "m": [], "k": ""},
            {"n": "Order", "a": ["number: str"], "m": [], "k": ""},
            {"n": "Review", "a": ["text: str"], "m": [], "k": ""},
        ],
        rels=rels, ocl=list(ocl),
    )
    handler.predict_two_pass_structured = lambda *args, **kwargs: answer
    return handler.generate_complete_system("a shop with customers, orders and reviews")["systemSpec"]


def _to_customer(source, role="customer", back=None):
    return {"f": source, "t": "Customer", "k": "assoc", "how_many_TARGET_for_one_SOURCE": "1",
            "how_many_SOURCE_for_one_TARGET": "0..*", "l": role, "ls": back or f"{source.lower()}s"}


def test_the_same_role_from_two_classes_keeps_its_name_and_the_rule_that_reads_it():
    spec = _generate([_to_customer("Order"), _to_customer("Review")], [RULE])
    assert [r["name"] for r in spec["relationships"]] == ["customer", "customer"]
    assert [c["expression"] for c in spec["constraints"]] == [RULE]


def test_two_links_of_one_class_to_another_still_get_ends_of_their_own():
    """The step that keeps the end names of one class apart is another one and stays."""
    spec = _generate([_to_customer("Order", "customer", "orders"), _to_customer("Order", "customer", "billedOrders")])
    names = [r["name"] for r in spec["relationships"]]
    assert len(names) == len(set(names))
