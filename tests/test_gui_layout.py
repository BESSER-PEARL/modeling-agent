"""Page layout the handler owns: KPI rows and the spacing of stacked sections."""

from diagram_handlers.types.gui_design_system import stylesheet_rules, theme_tokens

from tests.test_gui_aggregation import _generate


def _metric(title, **bind):
    return {"bind": {"kind": "metric_card", "className": "Book", "title": title, **bind}}


def _main_sections(model):
    top = model["pages"][0]["frames"][0]["component"]["components"]
    return next(c for c in top if c.get("tagName") == "main")["components"]


def _widgets(node, kind):
    found = [node] if node.get("type") == kind else []
    for child in node.get("components") or []:
        found += _widgets(child, kind)
    return found


def test_consecutive_metric_cards_share_one_row():
    """Saved 'Daymark' design: three KPI figures came out as three full-width
    sections stacked down the page."""
    model = _generate([{"name": "Dashboard", "sections": [
        {"html": "<section class='ds-section'><h1 class='ds-heading'>Library</h1></section>"},
        _metric("Books", aggregation="count"),
        {**_metric("Copies", aggregation="sum", valueField="copies"),
         "html": "<section class='ds-section app-kpi'><h3>Stock</h3><!--WIDGET:metric_card--></section>"},
        _metric("Average score", aggregation="avg", valueField="score"),
        {"bind": {"kind": "table", "className": "Book", "title": "All books"}},
        _metric("Members", aggregation="count"),
    ]}])
    sections = _main_sections(model)
    assert len(sections) == 4  # heading, KPI row, table, the lone metric
    row = sections[1]
    assert row["attributes"]["class"] == "ds-section"
    grid = row["components"][0]
    assert grid["attributes"]["class"] == "ds-grid-3"
    assert [len(_widgets(item, "metric-card")) for item in grid["components"]] == [1, 1, 1]
    # A grid item keeps its authored class but not the section spacing.
    assert [item["attributes"].get("class") for item in grid["components"]] == [None, "app-kpi", None]
    assert all(item["tagName"] == "div" for item in grid["components"])
    assert len(_widgets(sections[3], "metric-card")) == 1 and "ds-grid-3" not in str(sections[3])


def test_two_metric_cards_use_the_two_column_grid():
    model = _generate([{"name": "Dashboard", "sections": [
        _metric("Books", aggregation="count"), _metric("Copies", aggregation="sum", valueField="copies"),
    ]}])
    assert _main_sections(model)[0]["components"][0]["attributes"]["class"] == "ds-grid-2"


def test_sections_stacked_in_the_page_column_sit_close():
    """Each ds-section carries band spacing above and below (4rem on the
    default theme): two cards in the column stood 8rem apart."""
    tokens = theme_tokens("default")
    rule = next(r for r in stylesheet_rules("default") if r.get("selectorsAdd") == ".assistant-main > .ds-section")
    assert rule["style"] == {"padding-top": tokens["spacing"]["lg"], "padding-bottom": tokens["spacing"]["lg"]}
