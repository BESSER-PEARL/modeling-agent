"""GUI No-Code builders: model scaffolding, CSS intake, colors and the basic sections (hero, features, content)."""

from __future__ import annotations

import copy
import logging
import re
from typing import Any

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


DEFAULT_GUI_VERSION = "0.21.13"

# Complete-system JSON is the one generation path that produces very large
# multi-page output. The shared free-text budget (LLM_MAX_TOKENS_LARGE = 8192)
# truncates ambitious requests mid-stream — exactly the requests users care
# about — collapsing the whole app to a one-line "Welcome" stub. Give this
# path a much larger cap. Scoped here (passed explicitly to predict_two_pass)
# so no other handler's budget changes.
GUI_COMPLETE_SYSTEM_MAX_TOKENS = 16384


# Chart colour palette (deterministic cycling)
_CHART_COLORS = [
    "#3498db",
    "#e74c3c",
    "#2ecc71",
    "#f39c12",
    "#9b59b6",
    "#1abc9c",
    "#e67e22",
    "#34495e",
    "#16a085",
    "#d35400",
]

# Pie / radial-bar palette — matches the drag-and-drop editor defaults
_PIE_COLORS = ["#00C49F", "#0088FE", "#FFBB28", "#FF8042", "#A569BD"]


def _clean_text(value: Any, fallback: str = "") -> str:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else fallback
    return fallback


def _human_label(name: Any) -> str:
    """A reader's label for a model name: ``dueDate`` / ``due_date`` -> ``Due date``."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", str(name or ""))
    words = re.sub(r"[_\-\s]+", " ", spaced).split()
    text = " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
    return text[:1].upper() + text[1:]


def _coerce_numeric(value: Any) -> Any:
    """Best-effort convert a chart ``value`` to a number.

    ``GUISampleDataPoint.value`` is typed as ``str`` (so OpenAI strict
    structured outputs accept it), but charts expect numbers. Convert
    numeric-looking strings to int/float; leave non-numeric values as-is.
    """
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return value
        try:
            if "." in text or "e" in text.lower():
                return float(text)
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return value
    return value


def _sanitize_page_name(value: Any, fallback: str = "Page") -> str:
    label = _clean_text(value, fallback=fallback)
    if not label:
        return fallback
    label = re.sub(r"\s+", " ", label)
    return label[:40]


def _main_container(children: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap a list of section components inside a centered <main> container."""
    return {
        "tagName": "main",
        "attributes": {"class": "assistant-main"},
        "style": {
            "max-width": "1200px",
            "margin": "0 auto",
            "padding": "24px 16px",
        },
        "components": children,
    }


_CSS_BLOCK_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
# One top-level block: a single-level @media block, or a plain rule.
_CSS_TOP_LEVEL_RE = re.compile(
    r"@media(?P<media>[^{]+)\{(?P<rules>(?:[^{}]*\{[^{}]*\})*)\s*\}"
    r"|(?P<selector>[^{}]+)\{(?P<body>[^{}]*)\}",
    re.DOTALL,
)
_SAFE_SELECTOR_RE = re.compile(r"^[.#a-zA-Z][-\w\s.,:#>()\[\]='\"*+~^$|]*$")
_MAX_LLM_CSS_RULES = 160


def _parse_llm_css(css: Any) -> list[dict[str, Any]]:
    """Parse an LLM-authored stylesheet into GrapesJS style-rule dicts.

    Supports plain rules and single-level @media blocks. The stylesheet is the
    LLM's creative escape hatch beyond the ds-* kit; safety comes first — one
    forbidden token (@import / url() / expression / javascript:) voids the
    WHOLE sheet (the ds baseline still styles the page), and malformed pieces
    are silently dropped, never raised.
    """
    rules: list[dict[str, Any]] = []
    over_cap = 0
    if not isinstance(css, str) or not css.strip():
        return rules
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    if re.search(r"@import|url\s*\(|expression\s*\(|javascript:|</", text, re.IGNORECASE):
        logger.warning("[GUINoCode] LLM stylesheet rejected (forbidden token)")
        return rules

    def parse_decls(body: str) -> dict[str, str]:
        style: dict[str, str] = {}
        for decl in body.split(";"):
            if ":" not in decl:
                continue
            prop, _, value = decl.partition(":")
            prop, value = prop.strip(), value.strip()
            if prop and value and re.match(r"^[-a-zA-Z]+$", prop):
                style[prop] = value
        return style

    def add_rule(selector: str, body: str, media: str | None = None) -> None:
        selector = selector.strip()
        if not selector or not _SAFE_SELECTOR_RE.match(selector):
            return
        style = parse_decls(body)
        if not style:
            return
        if len(rules) >= _MAX_LLM_CSS_RULES:
            nonlocal over_cap
            over_cap += 1
            return
        rule: dict[str, Any] = {"selectors": [], "selectorsAdd": selector, "style": style}
        if media:
            rule["atRuleType"] = "media"
            rule["mediaText"] = media
        rules.append(rule)

    # Source order is kept: a media rule only wins over the base rule it
    # refines (equal specificity) when it comes after it.
    for match in _CSS_TOP_LEVEL_RE.finditer(text):
        if match.group("media") is not None:
            media_text = match.group("media").strip()
            for sel, body in _CSS_BLOCK_RE.findall(match.group("rules")):
                add_rule(sel, body, media=media_text)
        elif not match.group("selector").strip().startswith("@"):
            add_rule(match.group("selector"), match.group("body"))
    if over_cap:
        logger.warning(
            "[GUINoCode] LLM stylesheet cut at %d rules: the last %d rule(s) are not applied",
            _MAX_LLM_CSS_RULES,
            over_cap,
        )
    return rules


def _default_wrapper_component(tokens: dict[str, Any] | None = None) -> dict[str, Any]:
    # The page canvas takes its ground from the THEME, not from constants —
    # a teal app must not sit on a foreign gray/Inter base.
    palette = (tokens or {}).get("palette", {})
    return {
        "type": "wrapper",
        "style": {
            "background-color": palette.get("background", "#f8fafc"),
            "font-family": (tokens or {}).get("font", "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"),
            "color": palette.get("text", "#1e293b"),
            "min-height": "100vh",
        },
        "stylable": [
            "background",
            "background-color",
            "background-image",
            "background-repeat",
            "background-attachment",
            "background-position",
            "background-size",
        ],
        "components": [],
        "head": {"type": "head"},
        "docEl": {"tagName": "html"},
    }


def _default_gui_model() -> dict[str, Any]:
    return {
        "pages": [
            {
                "name": "Home",
                "frames": [
                    {
                        "component": _default_wrapper_component(),
                    }
                ],
            }
        ],
        "styles": [],
        "assets": [],
        "symbols": [],
        "version": DEFAULT_GUI_VERSION,
    }


def _normalize_gui_model(candidate: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        return _default_gui_model()

    model = copy.deepcopy(candidate)
    pages = model.get("pages")
    if not isinstance(pages, list):
        pages = []
    model["pages"] = pages
    model["styles"] = model.get("styles") if isinstance(model.get("styles"), list) else []
    model["assets"] = model.get("assets") if isinstance(model.get("assets"), list) else []
    model["symbols"] = model.get("symbols") if isinstance(model.get("symbols"), list) else []
    model["version"] = model.get("version") if isinstance(model.get("version"), str) else DEFAULT_GUI_VERSION

    if not pages:
        model["pages"] = _default_gui_model()["pages"]

    return model


def _ensure_page_wrapper(page: dict[str, Any]) -> dict[str, Any]:
    frames = page.get("frames")
    if not isinstance(frames, list) or not frames:
        frames = [{"component": _default_wrapper_component()}]
        page["frames"] = frames

    first_frame = frames[0]
    if not isinstance(first_frame, dict):
        first_frame = {"component": _default_wrapper_component()}
        frames[0] = first_frame

    component = first_frame.get("component")
    if not isinstance(component, dict):
        component = _default_wrapper_component()
        first_frame["component"] = component

    components = component.get("components")
    if not isinstance(components, list):
        component["components"] = []

    return component


# ----------------------------------------------------------------------
# Page / section lookup + edit helpers (used by generate_modification)
# ----------------------------------------------------------------------

# Common CSS color names → hex, so requests like "make it red" map to a
# concrete value. Anything already looking like a CSS color is passed through.
_NAMED_COLORS = {
    "red": "#e74c3c",
    "blue": "#2563eb",
    "green": "#2ecc71",
    "yellow": "#f1c40f",
    "orange": "#e67e22",
    "purple": "#9b59b6",
    "pink": "#ff69b4",
    "teal": "#1abc9c",
    "cyan": "#00bcd4",
    "black": "#111827",
    "white": "#ffffff",
    "gray": "#6b7280",
    "grey": "#6b7280",
    "navy": "#1e3a5f",
    "indigo": "#4f46e5",
    "violet": "#8b5cf6",
    "brown": "#92400e",
    "gold": "#d4af37",
    "silver": "#c0c0c0",
    "maroon": "#800000",
    "lime": "#84cc16",
    "magenta": "#d946ef",
}


def _resolve_color(value: Any) -> str | None:
    """Resolve a color name or CSS color to a concrete CSS color string."""
    text = _clean_text(value)
    if not text:
        return None
    lowered = text.lower()
    if lowered in _NAMED_COLORS:
        return _NAMED_COLORS[lowered]
    # Already a hex / rgb / hsl / named CSS value — pass through.
    if re.match(r"^#([0-9a-f]{3}|[0-9a-f]{6})$", lowered) or lowered.startswith(("rgb", "hsl")):
        return text
    return text


def _iter_section_components(wrapper: dict[str, Any]):
    """Yield ``(parent_list, index, component)`` for every top-level section.

    Sections live either directly under the page wrapper or one level deep
    inside an ``assistant-main`` container. This flattens both so callers can
    edit, remove, or reorder a section regardless of nesting.
    """
    top = wrapper.get("components")
    if not isinstance(top, list):
        return
    for comp in list(top):
        if not isinstance(comp, dict):
            continue
        cls = comp.get("attributes", {}).get("class", "") if isinstance(comp.get("attributes"), dict) else ""
        if cls == "assistant-main":
            inner = comp.get("components")
            if isinstance(inner, list):
                for child in list(inner):
                    if isinstance(child, dict):
                        yield inner, inner.index(child), child
        else:
            yield top, top.index(comp), comp


def _section_label(comp: dict[str, Any]) -> str:
    """Human label for a section: its first heading text, else its type class."""

    def _first_heading(node: dict[str, Any]) -> str | None:
        for child in node.get("components", []) if isinstance(node.get("components"), list) else []:
            if not isinstance(child, dict):
                continue
            if child.get("tagName") in ("h1", "h2", "h3") and _clean_text(child.get("content")):
                return _clean_text(child.get("content"))
            nested = _first_heading(child)
            if nested:
                return nested
        return None

    heading = _first_heading(comp)
    if heading:
        return heading
    cls = comp.get("attributes", {}).get("class", "") if isinstance(comp.get("attributes"), dict) else ""
    return cls.replace("assistant-", "").replace("-", " ").strip() or "section"


def _set_section_heading(comp: dict[str, Any], new_title: str) -> bool:
    """Replace the first heading's text in a section. Returns True if changed."""
    if not isinstance(comp.get("components"), list):
        return False
    for child in comp["components"]:
        if not isinstance(child, dict):
            continue
        if child.get("tagName") in ("h1", "h2", "h3"):
            child["content"] = new_title
            return True
        if _set_section_heading(child, new_title):
            return True
    return False


def _match_section(comp: dict[str, Any], query: str) -> bool:
    """Does *comp* match the user's section reference (by heading or type)?"""
    q = _clean_text(query).lower()
    if not q:
        return False
    label = _section_label(comp).lower()
    if q in label or label in q:
        return True
    cls = comp.get("attributes", {}).get("class", "") if isinstance(comp.get("attributes"), dict) else ""
    section_type = cls.replace("assistant-", "")
    return bool(section_type) and q in section_type


def _hero_component(title: str, body: str, cta_label: str) -> dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-hero"},
        "style": {
            "padding": "64px 48px",
            "background": "linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%)",
            "color": "#ffffff",
            "border-radius": "16px",
            "margin": "24px",
            "text-align": "center",
        },
        "components": [
            {
                "tagName": "h1",
                "content": title,
                "style": {
                    "margin": "0 0 16px 0",
                    "font-size": "2.25rem",
                    "font-weight": "800",
                    "letter-spacing": "-0.02em",
                    "line-height": "1.2",
                },
            },
            {
                "tagName": "p",
                "content": body,
                "style": {
                    "margin": "0 auto 28px auto",
                    "font-size": "1.1rem",
                    "line-height": "1.6",
                    "max-width": "600px",
                    "opacity": "0.9",
                },
            },
            {
                "tagName": "button",
                "content": cta_label,
                "attributes": {"class": "assistant-cta"},
                "style": {
                    "padding": "12px 28px",
                    "border": "none",
                    "border-radius": "10px",
                    "font-weight": "600",
                    "font-size": "1rem",
                    "background-color": "#ffffff",
                    "color": "#2563eb",
                    "cursor": "pointer",
                    "box-shadow": "0 2px 8px rgba(0,0,0,0.15)",
                },
            },
        ],
    }


def _feature_list_component(title: str, items: list[str]) -> dict[str, Any]:
    cleaned_items = [item for item in (item.strip() for item in items if isinstance(item, str)) if item]
    if not cleaned_items:
        cleaned_items = ["Feature 1", "Feature 2", "Feature 3"]

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-features"},
        "style": {
            "padding": "32px",
            "background-color": "#ffffff",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid #f1f5f9",
        },
        "components": [
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 18px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            },
            {
                "tagName": "ul",
                "style": {"padding-left": "20px", "margin": "0"},
                "components": [
                    {
                        "tagName": "li",
                        "content": item,
                        "style": {
                            "margin": "10px 0",
                            "color": "#334155",
                            "line-height": "1.5",
                        },
                    }
                    for item in cleaned_items
                ],
            },
        ],
    }


def _content_component(title: str, body: str) -> dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-content"},
        "style": {
            "padding": "32px",
            "background-color": "#ffffff",
            "border": "1px solid #f1f5f9",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
        },
        "components": [
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 12px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            },
            {
                "tagName": "p",
                "content": body,
                "style": {
                    "margin": "0",
                    "line-height": "1.6",
                    "color": "#475569",
                },
            },
        ],
    }


_AGGREGATIONS = {
    "count": "count",
    "sum": "sum",
    "total": "sum",
    "avg": "avg",
    "average": "avg",
    "mean": "avg",
    "min": "min",
    "minimum": "min",
    "max": "max",
    "maximum": "max",
}


def _aggregation(value: Any) -> str | None:
    """The aggregation *value* names (count/sum/avg/min/max), else ``None``."""
    return _AGGREGATIONS.get(_clean_text(value).lower())


def _page_route(name: Any) -> str:
    """The route BESSER derives from a page name: ``/`` and the name in lower
    case, each run of characters that are not letters, digits or ``_`` as one
    ``-`` (``Q&A / Help`` -> ``/q-a-help``). Any other spelling of a route is
    redirected to the start page."""
    return "/" + re.sub(r"[^\w]+", "-", _clean_text(name).lower()).strip("-")


# A stored route BESSER keeps as is: letters, digits, "_" and "-" in each segment.
_STORED_ROUTE_RE = re.compile(r"(?:/[\w-]+)+")


def _model_page_routes(pages: list[dict[str, Any]]) -> list[str]:
    """The route of each page, in page order, as BESSER assigns them: the
    page's stored ``route_path`` when it is URL-safe and not taken, else the
    route of its name (``Page_<n>`` without a name, ``Screen_<n>`` with a
    blank one); ``/page-<n>`` when that leaves no route, and ``-2``, ``-3``,
    ... for a route already taken. Pages are taken in id order."""
    routes: dict[int, str] = {}
    for position in sorted(range(len(pages)), key=lambda i: (str(pages[i].get("id") or ""), i)):
        page = pages[position]
        stored = str(page.get("route_path") or "")
        route = stored if _STORED_ROUTE_RE.fullmatch(stored) and stored not in routes.values() else ""
        route = route or _page_route(page.get("name", f"Page_{position + 1}") or f"Screen_{position + 1}")
        if route == "/":
            route = f"/page-{position + 1}"
        base, suffix = route, 1
        while route in routes.values():
            suffix += 1
            route = f"{base}-{suffix}"
        routes[position] = route
    return [routes[i] for i in range(len(pages))]


def _page_routes(names: list[Any]) -> list[str]:
    """The route of each page of a new design, in page order."""
    return _model_page_routes([{"name": name} for name in names])


def _slug(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
