"""GUI No-Code builders: forms bound to classes, charts, tables and dashboards."""

from __future__ import annotations

import json
import logging
import re
from html import escape as _html_escape
from typing import Any

from .gui_html_converter import html_to_components
from .gui_widgets_base import (
    _CHART_COLORS,
    _PIE_COLORS,
    _aggregation,
    _clean_text,
    _coerce_numeric,
    _human_label,
    _slug,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


def _form_component(
    title: str,
    fields: list[str],
    cta_label: str,
    cls: dict[str, Any] | None = None,
    classes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A styled form; with *cls*, a create form bound to that class.

    A bound form carries ``data-source`` = the class id and one labelled
    input per attribute, named after it: *fields* that name attributes, then
    every other attribute a new record needs. BESSER generates it as a form
    that POSTs the record.
    """
    input_style = {
        "padding": "12px 14px",
        "border": "1px solid #e2e8f0",
        "border-radius": "10px",
        "font-size": "0.95rem",
        "background-color": "#f8fafc",
        "outline": "none",
    }
    if cls:
        attrs = _create_form_attributes(cls, fields, classes or [cls])
        form_key = f"form-{_slug(cls['name'])}"
        controls = [_labelled_input(attr, form_key, input_style) for attr in attrs]
    else:
        cleaned_fields = [field for field in (field.strip() for field in fields if isinstance(field, str)) if field]
        if not cleaned_fields:
            cleaned_fields = ["Name", "Email"]
        controls = [
            {
                "tagName": "input",
                "attributes": {
                    "type": "text",
                    "name": re.sub(r"[^a-z0-9_]+", "_", field.lower()),
                    "placeholder": field,
                },
                "style": dict(input_style),
            }
            for field in cleaned_fields
        ]

    form: dict[str, Any] = {
        "tagName": "form",
        "components": [
            {
                "tagName": "div",
                "style": {"display": "grid", "gap": "14px"},
                "components": controls,
            },
            {
                "tagName": "button",
                "content": cta_label,
                # A bound form's button submits it; the action pass leaves it be
                "attributes": {"type": "submit" if cls else "button"},
                "style": {
                    "margin-top": "16px",
                    "padding": "12px 24px",
                    "border": "none",
                    "border-radius": "10px",
                    "background-color": "#2563eb",
                    "color": "#ffffff",
                    "font-weight": "600",
                    "font-size": "0.95rem",
                    "cursor": "pointer",
                },
            },
        ],
    }
    if cls:
        form["attributes"] = {"data-source": cls["id"]}

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-form"},
        "style": {
            "padding": "32px",
            "border": "1px solid #f1f5f9",
            "border-radius": "14px",
            "margin": "12px 24px",
            "background-color": "#ffffff",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
        },
        "components": [
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 20px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            },
            form,
        ],
    }


# Input type per attribute type; anything else is a text input.
_INPUT_TYPES = {
    "int": "number",
    "integer": "number",
    "float": "number",
    "double": "number",
    "decimal": "number",
    "date": "date",
    "datetime": "datetime-local",
    "time": "time",
    "bool": "checkbox",
    "boolean": "checkbox",
}


def _is_server_owned(attr: dict[str, Any]) -> bool:
    """BESSER's ``is_server_owned_attribute``: the surrogate ``id``, audit
    timestamps and derived attributes are never sent on create."""
    if attr.get("isId"):
        return False
    name = str(attr.get("name", ""))
    return name == "id" or name.lower().replace("_", "") in {"createdat", "updatedat"} or bool(attr.get("isDerived"))


def _is_required(attr: dict[str, Any]) -> bool:
    """Whether a new record must be given this attribute."""
    return not (_is_server_owned(attr) or attr.get("isOptional") or attr.get("hasDefault"))


def _all_attributes(cls: dict[str, Any], classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Own attributes of *cls*, then those it inherits."""
    by_name = {c["name"]: c for c in classes}
    out = list(cls.get("attributes", []))
    seen, parents = {cls["name"]}, list(cls.get("inheritsFrom") or [])
    while parents:
        parent = by_name.get(parents.pop(0))
        if parent and parent["name"] not in seen:
            seen.add(parent["name"])
            out.extend(parent.get("attributes", []))
            parents.extend(parent.get("inheritsFrom") or [])
    return out


def _create_form_attributes(
    cls: dict[str, Any],
    fields: list[str],
    classes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The attributes a create form of *cls* asks for: those *fields* name,
    then every other one a new record needs (all of them if *fields* name none
    and none is required)."""
    creatable = [a for a in _all_attributes(cls, classes) if not _is_server_owned(a)]
    chosen: list[dict[str, Any]] = []
    for field in fields or []:
        attr = next((a for a in creatable if _names_match(a["name"], field)), None)
        if attr and attr not in chosen:
            chosen.append(attr)
    chosen += [a for a in creatable if _is_required(a) and a not in chosen]
    return chosen or creatable


def _make_enum_select(node: dict[str, Any], attr: dict[str, Any]) -> None:
    """Turn a form control into a ``<select>`` of *attr*'s enumeration literals, in place.

    BESSER's form converter reads the choices from ``data-options``; the
    ``<option>`` children show them in the editor. A field a new record may
    leave out starts with an empty choice, as the generated app's dropdown does.
    """
    literals = attr["enumLiterals"]
    attrs = node.setdefault("attributes", {})
    for key in ("type", "placeholder", "list", "value"):
        attrs.pop(key, None)
    attrs["data-options"] = ",".join(literals)
    node["tagName"] = "select"
    node.pop("type", None)
    node.pop("content", None)
    node["components"] = [
        {"tagName": "option", "attributes": {"value": literal}, "content": literal}
        for literal in ([] if _is_required(attr) else [""]) + literals
    ]


def _labelled_input(attr: dict[str, Any], form_key: str, input_style: dict[str, str]) -> dict[str, Any]:
    """A ``<label>`` + ``<input name=attribute>`` pair for a create form."""
    input_id = f"{form_key}-{_slug(attr['name'])}"
    label = _human_label(attr["name"])
    input_type = _INPUT_TYPES.get(str(attr.get("type", "")).lower(), "text")
    input_attrs = {"type": input_type, "name": attr["name"], "id": input_id}
    if input_type != "checkbox":
        input_attrs["placeholder"] = label
        if _is_required(attr):
            input_attrs["required"] = "required"
    control = {
        "tagName": "input",
        "attributes": input_attrs,
        "style": dict(input_style) if input_type != "checkbox" else {},
    }
    if attr.get("enumLiterals"):
        _make_enum_select(control, attr)
    return {
        "tagName": "div",
        "style": {"display": "grid", "gap": "6px"},
        "components": [
            {
                "tagName": "label",
                "attributes": {"for": input_id},
                "content": label,
                "style": {"font-size": "0.85rem", "font-weight": "600", "color": "#334155"},
            },
            control,
        ],
    }


# ---------------------------------------------------------------------------
# Data-bound component builders (charts, tables, dashboards)
# ---------------------------------------------------------------------------


def _resolve_class_binding(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Resolve which class from the metadata the section should bind to.

    The LLM may provide a ``className`` or ``classId`` in the section spec.
    A name matches case- and plural-insensitively ("books" -> Book). An
    unmatched name returns ``None`` so the caller renders static content: a
    widget bound to an unrelated class shows the wrong data. With no name at
    all, only a single-class diagram is unambiguous enough to bind.
    """
    if not class_metadata:
        return None
    class_name = _clean_text(section_spec.get("className"))
    class_id = _clean_text(section_spec.get("classId"))

    # Try matching by ID first
    if class_id:
        for cls in class_metadata:
            if cls["id"] == class_id:
                return cls
    if class_name:
        for cls in class_metadata:
            if cls["name"].lower() == class_name.lower():
                return cls
        for cls in class_metadata:
            if _names_match(cls["name"], class_name):
                return cls
        logger.warning(
            "[GUINoCode] no class matches %r; rendering static content instead of binding",
            class_name,
        )
        return None
    if len(class_metadata) == 1:
        return class_metadata[0]
    return None


def _name_forms(text: Any) -> set:
    """Comparable forms of a name: lowercase alphanumerics, plus singulars."""
    key = re.sub(r"[^a-z0-9]", "", str(text or "").lower())
    forms = {key}
    if key.endswith("ies") and len(key) > 4:
        forms.add(key[:-3] + "y")
    if key.endswith("es") and len(key) > 3:
        forms.add(key[:-2])
    if key.endswith("s") and len(key) > 3:
        forms.add(key[:-1])
    forms.discard("")
    return forms


def _names_match(a: Any, b: Any) -> bool:
    """Case/separator/plural-insensitive name equality (Books == book)."""
    return bool(_name_forms(a) & _name_forms(b))


def _find_attribute(cls: dict[str, Any] | None, name: Any) -> dict[str, Any] | None:
    """The attribute of *cls* named *name* (fuzzy), or ``None``."""
    if not cls or not _clean_text(name):
        return None
    for attr in cls.get("attributes", []):
        if _names_match(attr.get("name"), name):
            return attr
    return None


def _value_attribute(cls: dict[str, Any] | None, name: Any) -> dict[str, Any] | None:
    """The NUMERIC attribute of *cls* named *name*, or ``None``."""
    attr = _find_attribute(cls, name)
    return attr if attr and attr.get("isNumeric") else None


def _is_id_like(attr: dict[str, Any]) -> bool:
    name = str(attr.get("name", "")).lower()
    return name == "id" or name.endswith("_id")


def _pick_label_field(cls: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the best string attribute for chart label-field.

    Prefers meaningful string attributes (skipping 'id') so that chart
    labels show human-readable values like 'Nike' instead of 'S001'.
    """
    attrs = cls.get("attributes", [])
    # First pass: skip attributes named 'id'
    for a in attrs:
        if a.get("isString") and a.get("name", "").lower() != "id":
            return a
    # Second pass: accept 'id' if it's the only string attribute
    for a in attrs:
        if a.get("isString"):
            return a
    return attrs[0] if attrs else None


def _pick_data_field(cls: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the best numeric attribute for chart data-field (an id last)."""
    attrs = cls.get("attributes", [])
    numeric = [a for a in attrs if a.get("isNumeric")]
    for a in numeric:
        if not _is_id_like(a):
            return a
    if numeric:
        return numeric[0]
    return attrs[0] if attrs else None


def _dummy_chart_data(chart_type: str) -> list[dict[str, Any]]:
    """Return sample preview data appropriate for *chart_type*.

    This data is shown inside the GrapesJS editor so that LLM-generated
    charts are not empty placeholders.  At runtime the data is replaced
    by real values fetched from the data source.
    """
    if chart_type == "radar-chart":
        return [
            {"subject": "Category A", "value": 85, "fullMark": 100},
            {"subject": "Category B", "value": 75, "fullMark": 100},
            {"subject": "Category C", "value": 90, "fullMark": 100},
            {"subject": "Category D", "value": 80, "fullMark": 100},
            {"subject": "Category E", "value": 70, "fullMark": 100},
        ]
    # bar-chart, line-chart, and general fallback
    return [
        {"name": "Category A", "value": 40},
        {"name": "Category B", "value": 65},
        {"name": "Category C", "value": 85},
        {"name": "Category D", "value": 55},
        {"name": "Category E", "value": 75},
    ]


def _dummy_pie_data() -> list[dict[str, Any]]:
    """Return sample preview data for pie / radial-bar charts."""
    return [
        {"name": "Desktop", "value": 45, "color": "#0088FE"},
        {"name": "Mobile", "value": 35, "color": "#00C49F"},
        {"name": "Tablet", "value": 15, "color": "#FFBB28"},
        {"name": "Other", "value": 5, "color": "#FF8042"},
    ]


def _convert_table_rows_to_chart_data(
    rows: list[dict[str, Any]],
    chart_type: str,
    cls: dict[str, Any] | None = None,
    value_attr_name: str | None = None,
) -> list[dict[str, Any]] | None:
    """Convert table-format rows to chart-format data points.

    When the LLM provides ``sampleData`` in table format (keyed by column
    names, e.g. ``{"brand": "Nike", "size": 42}``), this function picks
    the best string column as label and the best numeric column as value
    to produce ``{"name": "Nike", "value": 42}``.

    If *value_attr_name* is given, that specific column is used as the
    value source instead of auto-detecting the first numeric column.
    This allows extracting per-series data (e.g. "size" for the Size
    series and "price" for the Price series).
    """
    if not rows:
        return None

    first = rows[0]

    # --- Determine label key (first string-valued column) ---
    label_key: str | None = None
    # If we have class metadata, prefer the label-field attribute
    if cls:
        lf = _pick_label_field(cls)
        if lf and lf["name"] in first:
            label_key = lf["name"]
    if not label_key:
        for k, v in first.items():
            if isinstance(v, str) and k.lower() not in ("id", "imageurl", "image_url", "url", "description"):
                label_key = k
                break
    if not label_key:
        # Fallback: any string at all
        for k, v in first.items():
            if isinstance(v, str):
                label_key = k
                break

    # --- Determine value key ---
    value_key: str | None = None
    # If a specific attribute name was requested, find it (case-insensitive)
    if value_attr_name:
        for k in first:
            if k.lower() == value_attr_name.lower():
                value_key = k
                break
    # Auto-detect from class metadata
    if not value_key and cls:
        df = _pick_data_field(cls)
        if df and df["name"] in first:
            value_key = df["name"]
    # Auto-detect first numeric column
    if not value_key:
        for k, v in first.items():
            if isinstance(v, (int, float)) and k != label_key:
                value_key = k
                break

    if not label_key or not value_key:
        return None

    converted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        label = row.get(label_key, f"Item {idx + 1}")
        value = row.get(value_key, 0)
        if chart_type == "radar-chart":
            converted.append({"subject": str(label), "value": value, "fullMark": 100})
        elif chart_type == "pie-chart":
            converted.append({"name": str(label), "value": value, "color": _PIE_COLORS[idx % len(_PIE_COLORS)]})
        else:
            converted.append({"name": str(label), "value": value})
    return converted if converted else None


def _extract_sample_data(
    section_spec: dict[str, Any],
    chart_type: str,
    cls: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Extract LLM-provided sample data from the section spec.

    The LLM is instructed to include a ``sampleData`` array with
    realistic preview rows.  Returns ``None`` if nothing usable was
    provided, so callers can fall back to generic dummy data.

    Handles two formats:
    1. **Chart format** — ``{"name": "...", "value": 42}`` (used directly)
    2. **Table format** — ``{"brand": "Nike", "size": 42, ...}`` (converted
       automatically by picking the best label/numeric columns)
    """
    raw = section_spec.get("sampleData")
    if not isinstance(raw, list) or not raw:
        return None

    # --- Try chart-native format first ---
    cleaned: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if chart_type == "radar-chart":
            if "subject" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
            elif "name" in item and "value" in item:
                cleaned.append(
                    {
                        "subject": item["name"],
                        "value": _coerce_numeric(item.get("value")),
                        "fullMark": item.get("fullMark", 100),
                    }
                )
        elif chart_type == "pie-chart":
            if "name" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
        else:
            if "name" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
    if cleaned:
        return cleaned

    # --- Fallback: convert table-format rows to chart format ---
    table_rows = [item for item in raw if isinstance(item, dict)]
    return _convert_table_rows_to_chart_data(table_rows, chart_type, cls)


def _build_series(
    chart_type: str,
    cls: dict[str, Any],
    section_spec: dict[str, Any],
) -> str:
    """Build the JSON-serialized series array for a chart component."""
    label_attr = _find_attribute(cls, section_spec.get("labelField")) or _pick_label_field(cls)
    value_attr = _value_attribute(cls, section_spec.get("valueField"))
    data_attr = value_attr or _pick_data_field(cls)

    # Try to use LLM-provided contextual sample data, else generic fallback
    llm_data = _extract_sample_data(section_spec, chart_type, cls)
    fallback_data = llm_data or _dummy_chart_data(chart_type)

    if _aggregation(section_spec.get("aggregation")) == "count":
        # Records per label: one series, no value field to plot
        series: dict[str, Any] = {
            "name": _clean_text(section_spec.get("title")) or cls["name"],
            "data-source": cls["id"],
            "color": _CHART_COLORS[0],
            "data": fallback_data,
        }
        if label_attr:
            series["label-field"] = label_attr["id"]
        return json.dumps([series])

    series_list: list[dict[str, Any]] = []
    # If the LLM provided explicit series, use them
    raw_series = section_spec.get("series")
    if isinstance(raw_series, list) and raw_series:
        for idx, raw in enumerate(raw_series):
            if not isinstance(raw, dict):
                continue
            # Per-series sample data takes priority over section-level
            per_series_data = None
            raw_data = raw.get("data")
            if isinstance(raw_data, list) and raw_data and all(isinstance(d, dict) for d in raw_data):
                per_series_data = raw_data
            s: dict[str, Any] = {
                "name": _clean_text(raw.get("name"), fallback=f"Series {idx + 1}"),
                "data-source": raw.get("classId") or cls["id"],
                "color": raw.get("color") or _CHART_COLORS[idx % len(_CHART_COLORS)],
                "data": per_series_data or fallback_data,
            }
            # Resolve label/data fields
            lf = raw.get("labelField") or raw.get("label-field")
            df = raw.get("dataField") or raw.get("data-field")
            if lf:
                s["label-field"] = lf
            elif label_attr:
                s["label-field"] = label_attr["id"]
            if df:
                s["data-field"] = df
            elif data_attr:
                s["data-field"] = data_attr["id"]
            series_list.append(s)
    else:
        # Auto-generate one series per numeric attribute (up to 3).
        # Each series gets its OWN data extracted from the LLM sample rows
        # so that e.g. the "Size" series shows size values and the "Price"
        # series shows price values (instead of all sharing one column).
        numeric_attrs = [a for a in cls.get("attributes", []) if a.get("isNumeric")]
        numeric_attrs = [a for a in numeric_attrs if not _is_id_like(a)] or numeric_attrs
        if value_attr:
            numeric_attrs = [value_attr]
        if not numeric_attrs:
            numeric_attrs = cls.get("attributes", [])[:1]

        # Grab raw table-format sampleData once for per-attribute extraction
        raw_sample = section_spec.get("sampleData")
        table_rows: list[dict[str, Any]] | None = None
        if isinstance(raw_sample, list) and raw_sample:
            candidate = [r for r in raw_sample if isinstance(r, dict)]
            # Only treat as table rows if NOT already in chart-native format
            if candidate and "name" not in candidate[0] and "subject" not in candidate[0]:
                table_rows = candidate

        for idx, num_attr in enumerate(numeric_attrs[:3]):
            # Try per-attribute extraction from table rows
            per_attr_data = None
            if table_rows:
                per_attr_data = _convert_table_rows_to_chart_data(
                    table_rows,
                    chart_type,
                    cls,
                    value_attr_name=num_attr["name"],
                )
            s = {
                "name": _human_label(num_attr["name"]),
                "data-source": cls["id"],
                "color": _CHART_COLORS[idx % len(_CHART_COLORS)],
                "data": per_attr_data or fallback_data,
            }
            if label_attr:
                s["label-field"] = label_attr["id"]
            s["data-field"] = num_attr["id"]
            series_list.append(s)

    if not series_list:
        series_list = [
            {
                "name": "Series 1",
                "data-source": cls["id"],
                "color": _CHART_COLORS[0],
                "data": fallback_data,
            }
        ]

    return json.dumps(series_list)


def _chart_component(
    chart_type: str,
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a GrapesJS chart component (bar-chart, pie-chart, line-chart, etc.)
    bound to class diagram data.
    """
    title = _clean_text(section_spec.get("title"), fallback=chart_type.replace("-", " ").title())
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Chart attributes that GrapesJS chart components expect
    chart_attrs: dict[str, Any] = {
        "class": f"{chart_type}-component",
        "chart-title": title,
        "show-grid": "true",
        "show-legend": "true",
    }

    if cls:
        label_attr = _find_attribute(cls, section_spec.get("labelField")) or _pick_label_field(cls)
        data_attr = _value_attribute(cls, section_spec.get("valueField")) or _pick_data_field(cls)
        # Records are grouped by label: counted, or their value field reduced
        aggregation = _aggregation(section_spec.get("aggregation"))
        if aggregation:
            chart_attrs["aggregation"] = aggregation

        # For pie-chart: data-source, label-field, data-field go directly on attrs
        if chart_type == "pie-chart":
            chart_attrs["data-source"] = cls["id"]
            if label_attr:
                chart_attrs["label-field"] = label_attr["id"]
            if data_attr and aggregation != "count":
                chart_attrs["data-field"] = data_attr["id"]
            # Use LLM-provided sample data for pie if available
            llm_pie = _extract_sample_data(section_spec, "pie-chart", cls)
            pie_series: dict[str, Any] = {
                "name": cls["name"],
                "data-source": cls["id"],
                "color": _PIE_COLORS[0],
                "data": llm_pie or _dummy_pie_data(),
            }
            # BESSER binds a pie through its series, not the chart attributes
            for key in ("label-field", "data-field"):
                if key in chart_attrs:
                    pie_series[key] = chart_attrs[key]
            chart_attrs["series"] = json.dumps([pie_series])
        else:
            # For line/bar/radar charts: binding goes inside the series
            chart_attrs["series"] = _build_series(chart_type, cls, section_spec)
    else:
        # No class binding — use LLM sample data or generic fallback
        llm_data = _extract_sample_data(section_spec, chart_type, None)
        if chart_type == "pie-chart":
            chart_attrs["series"] = json.dumps(
                [
                    {
                        "name": "Series 1",
                        "color": _PIE_COLORS[0],
                        "data": llm_data or _dummy_pie_data(),
                    }
                ]
            )
        else:
            chart_attrs["series"] = json.dumps(
                [
                    {
                        "name": "Series 1",
                        "color": _CHART_COLORS[0],
                        "data": llm_data or _dummy_chart_data(chart_type),
                    }
                ]
            )

    # Chart-type specific defaults
    if chart_type == "bar-chart":
        chart_attrs.setdefault("bar-width", "30")
        chart_attrs.setdefault("orientation", "vertical")
        chart_attrs.setdefault("stacked", "false")
    elif chart_type == "line-chart":
        chart_attrs.setdefault("line-width", "2")
        chart_attrs.setdefault("curve-type", "monotone")
        chart_attrs.setdefault("show-tooltip", "true")
        chart_attrs.setdefault("animate", "true")
    elif chart_type == "pie-chart":
        chart_attrs.setdefault("legend-position", "bottom")
        chart_attrs.setdefault("show-labels", "true")
        chart_attrs.setdefault("label-position", "inside")
        chart_attrs.setdefault("padding-angle", "0")
    elif chart_type == "radar-chart":
        chart_attrs.setdefault("show-tooltip", "true")
        chart_attrs.setdefault("show-radius-axis", "true")

    return {
        "type": chart_type,
        "attributes": chart_attrs,
        "style": {
            "width": "100%",
            "min-height": "400px",
            "margin": "12px 0",
            "border-radius": "12px",
        },
    }


def _coerce_table_rows(src: dict[str, Any], columns: list[str], sample: list[Any]) -> tuple[list[str], list[list[str]]]:
    """Best-effort REAL rows for a standalone (class-less) data table.

    Priority: explicit ``rows`` (each a ``{cells:[...]}`` aligned to columns) →
    chart-style ``sampleData`` (name/value → 2 columns) → a couple of synthesized
    rows from the column names. NEVER returns an empty body — the whole point is
    that a class-less table stops rendering as one blank cell.
    """
    rows: list[list[str]] = []
    for r in src.get("rows") or []:
        cells = r.get("cells") if isinstance(r, dict) else (r if isinstance(r, list) else None)
        if isinstance(cells, list):
            vals = [_clean_text(str(c)) for c in cells if c is not None]
            if any(vals):
                rows.append(vals)
    if rows:
        return columns, rows

    sv: list[list[str]] = []
    for d in sample or []:
        if isinstance(d, dict) and _clean_text(str(d.get("name", ""))):
            val = d.get("value")
            sv.append([_clean_text(str(d.get("name"))), "" if val is None else _clean_text(str(val))])
    if sv:
        cols = columns if len(columns) == 2 else ["Item", "Value"]
        return cols, sv

    if columns:
        # A few neutral rows so the table has structure even with no data.
        rows = [["—" for _ in columns] for _ in range(3)]
    return columns, rows


def _html_data_table_node(columns: list[str], rows: list[list[str]]) -> dict[str, Any]:
    """A themed, ALWAYS-populated ``<table class='ds-table'>`` component node.

    Used for standalone GUIs (no ClassDiagram) where the data-bound table widget
    would render empty — a plain HTML table with real rows renders directly.
    """
    cols = [str(c) for c in (columns or []) if _clean_text(str(c))] or ["Item", "Value"]
    head = "".join(f"<th>{_html_escape(str(c))}</th>" for c in cols)
    body = ""
    for r in rows or []:
        cells = [str(x) for x in r][: len(cols)]
        cells += [""] * (len(cols) - len(cells))
        body += "<tr>" + "".join(f"<td>{_html_escape(c)}</td>" for c in cells) + "</tr>"
    markup = f"<table class='ds-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    nodes = html_to_components(markup)
    return nodes[0] if nodes else {"tagName": "table", "attributes": {"class": "ds-table"}}


def _display_attribute(cls: dict[str, Any]) -> dict[str, Any] | None:
    """The attribute that names a record of *cls* to a reader: ``name`` /
    ``title`` / ``label``, else its first text attribute, else its natural
    key. The surrogate id only when the class has nothing else."""
    attrs = cls.get("attributes", [])
    for wanted in ("name", "title", "label"):
        named = next((a for a in attrs if str(a.get("name", "")).lower() == wanted), None)
        if named:
            return named
    candidates = [a for a in attrs if not _is_server_owned(a)]
    return (
        next((a for a in candidates if a.get("isString")), None)
        or next((a for a in candidates if a.get("isId") or a.get("isExternalId")), None)
        or _pick_label_field(cls)
    )


def _table_columns(
    cls: dict[str, Any],
    designed: list[Any],
    classes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The columns of a table bound to *cls*.

    The *designed* columns that name an attribute or a related class, in the
    designed order, when at least half of them do; otherwise (headers written
    as free labels) every attribute, inherited ones included, and related
    class. The surrogate ``id`` is a column only when the design asks for it.
    """
    by_id = {c["id"]: c for c in classes}

    def field(attr: dict[str, Any]) -> dict[str, Any]:
        return {
            "field": attr["name"],
            "label": _human_label(attr["name"]),
            "columnType": "field",
            "_expanded": False,
        }

    def lookup(end: dict[str, Any]) -> dict[str, Any]:
        target = by_id.get(end.get("targetClassId"))
        shown = _display_attribute(target) if target else None
        return {
            "field": end.get("targetClassName", end.get("targetClassId", "")),
            "label": _human_label(end.get("targetClassName", "Related")),
            "columnType": "lookup",
            "lookupEntity": end.get("targetClassId", ""),
            "lookupField": shown["name"] if shown else end.get("displayAttributeName", ""),
            "_expanded": False,
        }

    attrs = _all_attributes(cls, classes)
    ends = cls.get("associationEnds", [])
    columns: list[dict[str, Any]] = []
    unknown: list[str] = []
    for name in designed:
        attr = next((a for a in attrs if _names_match(a["name"], name)), None)
        end = None if attr else next((e for e in ends if _names_match(e.get("targetClassName"), name)), None)
        column = field(attr) if attr else lookup(end) if end else None
        if column is None:
            unknown.append(str(name))
        elif column not in columns:
            columns.append(column)
    if columns and len(unknown) <= len(designed) / 2:
        if unknown:
            logger.info(
                "[GUINoCode] table of %s: designed column(s) %s name no attribute, left out",
                cls["name"],
                unknown,
            )
        return columns
    if designed:
        logger.info(
            "[GUINoCode] table of %s: %d of %d designed columns name an attribute, showing all",
            cls["name"],
            len(designed) - len(unknown),
            len(designed),
        )
    shown_attrs = [a for a in attrs if a.get("isId") or a.get("name") != "id"] or attrs
    return [field(a) for a in shown_attrs] + [lookup(e) for e in ends]


def _table_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a data table for a section.

    With a resolved ClassDiagram binding → the recognizer-compatible data-bound
    ``type:'table'`` widget (columns from the class, rows from its data-source).
    WITHOUT a class (the common standalone-GUI case) → a themed HTML table
    populated from the LLM's ``fields`` + ``rows``/``sampleData`` so it renders
    with real content instead of a single empty cell.
    """
    title = _clean_text(section_spec.get("title"), fallback="Data Table")
    cls = _resolve_class_binding(section_spec, class_metadata)

    if not cls:
        columns = [c for c in (section_spec.get("fields") or []) if isinstance(c, str) and c.strip()]
        cols, rows = _coerce_table_rows(section_spec, columns, section_spec.get("sampleData") or [])
        return _html_data_table_node(cols, rows)

    table_attrs: dict[str, Any] = {
        "class": "table-component",
        "chart-title": title,
        "show-header": "true",
        "striped-rows": "false",
        "show-pagination": "true",
        # Add/edit/delete unless the design marks the table read-only
        "action-buttons": "false" if section_spec.get("editable") is False else "true",
        "rows-per-page": "5",
    }

    if cls:
        table_attrs["data-source"] = cls["id"]
        columns = _table_columns(cls, section_spec.get("fields") or [], class_metadata or [cls])
        if columns:
            table_attrs["columns"] = json.dumps(columns)

    return {
        "type": "table",
        "attributes": table_attrs,
        "style": {
            "width": "100%",
            "min-height": "300px",
            "margin": "12px 0",
            "border-radius": "12px",
        },
    }


def _has_read_only_table(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    if node.get("type") == "table" and attrs.get("action-buttons") == "false":
        return True
    return any(_has_read_only_table(child) for child in node.get("components") or [])


def _dashboard_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a dashboard section with a table + charts for the bound class."""
    title = _clean_text(section_spec.get("title"), fallback="Dashboard")
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Build sub-components: a table + up to 2 charts
    components: list[dict[str, Any]] = [
        {
            "tagName": "h2",
            "content": title,
            "style": {
                "margin": "0 0 20px 0",
                "font-size": "1.35rem",
                "font-weight": "700",
                "color": "#0f172a",
            },
        },
    ]

    # Table
    table_spec = dict(section_spec)
    table_spec["type"] = "table"
    table_spec["title"] = f"{cls['name']} Data" if cls else "Data Table"
    components.append(_table_component(table_spec, class_metadata))

    if cls:
        numeric_attrs = [a for a in cls.get("attributes", []) if a.get("isNumeric")]
        if numeric_attrs:
            # Bar chart
            chart_spec = dict(section_spec)
            chart_spec["type"] = "bar_chart"
            chart_spec["title"] = f"{cls['name']} Overview"
            components.append(_chart_component("bar-chart", chart_spec, class_metadata))

            if len(numeric_attrs) >= 2:
                # Pie chart for the second numeric attribute
                pie_spec = dict(section_spec)
                pie_spec["type"] = "pie_chart"
                pie_spec["title"] = f"{cls['name']} Distribution"
                components.append(_chart_component("pie-chart", pie_spec, class_metadata))

    # Charts grid container
    chart_grid: dict[str, Any] = {
        "tagName": "div",
        "style": {
            "display": "grid",
            "grid-template-columns": "1fr 1fr",
            "gap": "20px",
            "margin-top": "20px",
        },
        "components": components[2:],  # Charts only (skip h2 + table)
    }

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-dashboard"},
        "style": {
            "padding": "32px",
            "background-color": "#ffffff",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid #f1f5f9",
        },
        "components": [components[0], components[1], chart_grid] if len(components) > 2 else components,
    }


# ---------------------------------------------------------------------------
# Card wrapper — wraps bare data components (table, chart) inside a styled card
# ---------------------------------------------------------------------------
