"""LLM-authored HTML → GrapesJS component-definition tree converter.

This module turns rich themed markup
written by the LLM into the nested component-definition nodes the GUI editor
already loads via ``loadProjectData`` — the same node shape the typed Python
builders in ``gui_nocode_diagram_handler.py`` emit (e.g. ``_hero_component``).

Node shapes (matching the existing builders exactly):

* element node — ``{"tagName": <tag>, "attributes": {...}, "style": {...},
  "components": [<child nodes>]}``. An element whose only child is text carries
  its text via ``content`` (like the current builders) instead of a textnode
  child, unless HTML would read that text as markup (``text_fields``); mixed
  content uses textnode children.
* text node — ``{"type": "textnode", "content": <text>}``.

Design constraints baked in here:

* **Tag identity is preserved** — an ``<h2>`` becomes ``tagName:"h2"``, never
  collapsed to a div. The frontend's ``markTextEditable`` coerces text tags
  (``p``/``h1``-``h6``/``span``/``a``/``li``/``label``/``blockquote``) to
  double-click-editable text purely by tag name, so we must NOT stamp
  ``type:"text"`` ourselves — that is the frontend's job and stamping it here
  would break editability.
* **Sanitised** — ``<script>``/``<style>`` dropped, ``on*`` handlers stripped,
  external URL attributes (``href``, ``src``, ``xlink:href``, ``srcset``,
  ``poster``, ``background``) dropped, only ``data:image/`` URIs and ``#``
  anchors survive, plus in-app ``/route`` hrefs on links and the addresses that
  the section being edited already had (``addresses_in``). Any other attribute
  holding a ``javascript:``/``vbscript:`` value is dropped. Form ``action`` and
  ``formaction`` are always dropped.
  Raw button-action attributes are dropped too: the handler wires actions.
* **Widget-spoof guarded** — LLM markup can never masquerade as a data-bound
  widget: ``data-gjs-type``/``data-source``/``series``/``columns`` attributes
  are dropped and no parsed node is ever given a top-level ``type`` of a widget.
  Real widgets come only from the typed Python builders.

The module is pure/standalone — it never imports the handler.
"""

from __future__ import annotations

import copy
import hashlib
import html as html_lib
import json
import re
from html.parser import HTMLParser
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Whitelists
# ---------------------------------------------------------------------------

#: Structural / text / media tags safe to keep verbatim, plus inline-SVG icon
#: tags and plain (NON data-bound) table tags.
SAFE_TAGS = frozenset({
    # layout / structure
    "div", "section", "header", "footer", "nav", "main", "article", "aside",
    # headings
    "h1", "h2", "h3", "h4", "h5", "h6",
    # text / inline
    "p", "span", "a", "ul", "ol", "li", "img", "button", "label",
    "strong", "em", "b", "i", "small", "br", "hr", "blockquote",
    "figure", "figcaption", "details", "summary", "dl", "dt", "dd", "cite",
    # form controls (static mockup fields — GrapesJS renders them editable)
    "form", "fieldset", "legend", "input", "textarea", "select", "option",
    "optgroup",
    # inline svg (icons)
    "svg", "path", "g", "circle", "rect", "line", "polyline", "polygon", "text",
    # plain, non data-bound tables
    "table", "thead", "tbody", "tfoot", "tr", "td", "th",
})

#: Kept inside an ``<svg>`` only. Not here for safety: use, image,
#: foreignObject, animate, set.
_SVG_ONLY_TAGS = frozenset({
    "ellipse", "defs", "lineargradient", "radialgradient", "stop", "clippath",
    "mask", "pattern", "symbol", "tspan", "title",
})

#: Tags that never have children — treated as self-closing so the parser's
#: lack of HTML void-element knowledge doesn't leave them "open".
VOID_TAGS = frozenset({
    "img", "br", "hr", "input",
    "path", "circle", "rect", "line", "polyline", "polygon", "ellipse", "stop",
})

#: Content of these tags is dropped entirely (not flattened).
DROP_TAGS = frozenset({"script", "style"})

#: Attributes that would let LLM markup spoof a real data-bound widget, or that
#: the frontend uses to assign a GrapesJS component type. Always dropped.
_WIDGET_ATTR_BLOCKLIST = frozenset({
    "data-gjs-type", "data-source", "series", "columns", "data-widget-slot",
})

#: Raw action wiring the BESSER GUI processor reads off a button. Markup never
#: sets these directly: the handler writes them from the friendly
#: ``data-page`` / ``data-method`` vocabulary once it has resolved real page
#: and method ids, so a guessed id can't produce a half-wired button.
_ACTION_ATTR_BLOCKLIST = frozenset({
    "action-type", "data-action-type", "target-screen", "data-target-screen",
    "method-class", "data-method-class", "data-method-name", "method-name",
    "instance-source", "data-instance-source", "entity-class", "data-entity-class",
    "instance-method", "data-instance-method",
})

#: Other attributes that load a URL: kept only under the ``src`` rule.
_URL_ATTRS = frozenset({"src", "xlink:href", "srcset", "poster", "background"})

#: Form targets: forms are wired by the handler, never by markup.
_FORM_TARGET_ATTRS = frozenset({"action", "formaction"})

#: html.parser lowercases names; restore the camelCase SVG tags and
#: attributes, which are case-sensitive, so drawings still render correctly.
_SVG_TAG_CASE = {
    "lineargradient": "linearGradient",
    "radialgradient": "radialGradient",
    "clippath": "clipPath",
}
_SVG_ATTR_CASE = {
    "viewbox": "viewBox",
    "preserveaspectratio": "preserveAspectRatio",
    "gradientunits": "gradientUnits",
    "gradienttransform": "gradientTransform",
    "spreadmethod": "spreadMethod",
    "clippathunits": "clipPathUnits",
    "maskunits": "maskUnits",
    "maskcontentunits": "maskContentUnits",
    "patternunits": "patternUnits",
    "patterncontentunits": "patternContentUnits",
    "patterntransform": "patternTransform",
    "textlength": "textLength",
    "lengthadjust": "lengthAdjust",
}

#: Node ``type`` used for a widget splice point the caller fills in later.
WIDGET_SLOT_TYPE = "widget-slot"

_WIDGET_COMMENT_RE = re.compile(r"^\s*WIDGET:\s*(.+?)\s*$")


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def _is_safe_url(value: str, name: str = "src") -> bool:
    """A URL value survives only if it is a ``data:image/`` URI or #anchor.

    Everything else (http(s), protocol-relative, ``javascript:``, other data:
    types, bare paths) is dropped. An SVG data URI is kept as an image source
    but not as a link ``href``, where it would open as a script-capable page.
    """
    v = (value or "").strip()
    if not v:
        return False
    lower = v.lower()
    if lower.startswith("data:image/"):
        return not (name == "href" and lower.startswith("data:image/svg"))
    return v.startswith("#")


def _has_script_scheme(value: str) -> bool:
    """True for a ``javascript:``/``vbscript:`` value, after the whitespace and
    control characters browsers ignore inside a scheme are removed."""
    v = "".join(c for c in (value or "") if c > " ").lower()
    return v.startswith(("javascript:", "vbscript:"))


_SCHEME_RE = re.compile(r"([a-z][a-z0-9+.-]*):", re.IGNORECASE)
_CSS_ADDRESS_RE = re.compile(r"url\(\s*([\"']?)(.*?)\1\s*\)", re.IGNORECASE)


def addresses_in(node: Any) -> FrozenSet[str]:
    """The links, pictures and backgrounds outside the app that *node* and its
    children use, which an edit of it keeps: web, mail and phone addresses and files."""
    found: set = set()

    def _walk(item: Any) -> None:
        if not isinstance(item, dict):
            return
        attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else {}
        found.update(attrs.get(name) for name in ("href", *_URL_ATTRS))
        found.add(item.get("src"))
        style = item.get("style") if isinstance(item.get("style"), dict) else {}
        found.update(match[2] for value in style.values() for match in _CSS_ADDRESS_RE.finditer(str(value)))
        for child in item.get("components") or []:
            _walk(child)

    def _is_address(value: Any) -> bool:
        if not isinstance(value, str) or not value.strip():
            return False
        scheme = _SCHEME_RE.match("".join(c for c in value if c > " "))
        return scheme is None or scheme[1].lower() in ("http", "https", "mailto", "tel")

    _walk(node)
    return frozenset(value.strip() for value in found if _is_address(value))


def _is_page_route(value: str) -> bool:
    """An in-app route (``/tasks``) for a link ``href`` — not protocol-relative."""
    v = (value or "").strip()
    # Browsers read '/\host' like '//host'.
    return v.startswith("/") and v[1:2] not in ("/", "\\")


def _split_declarations(style_str: str) -> List[str]:
    """Split an inline style string on ``;`` while respecting parentheses.

    Keeps ``url(data:image/svg+xml;base64,...)`` intact — a naive ``split(';')``
    would corrupt data: URIs that carry a ``;base64`` marker.
    """
    decls: List[str] = []
    current: List[str] = []
    depth = 0
    for ch in style_str:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch == ";" and depth == 0:
            decls.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        decls.append("".join(current))
    return decls


_CSS_UNSAFE_VALUE_RE = re.compile(r"expression\s*\(|javascript:|image-set\s*\(|@import|</", re.IGNORECASE)
_CSS_URL_RE = re.compile(r"url\s*\((?!\s*[\"']?\s*(?:data:image/|#))", re.IGNORECASE)


def is_unsafe_css_value(value: str) -> bool:
    """Whether a CSS value loads something from outside the app, or runs something."""
    return bool(_CSS_UNSAFE_VALUE_RE.search(value) or _CSS_URL_RE.search(value))


def _parse_style(style_str: str, known: FrozenSet[str] = frozenset()) -> Dict[str, str]:
    """Parse an inline ``style="prop: val; prop2: val2"`` into a css dict.

    GrapesJS wants ``style`` as a mapping of css-property -> value, mirroring
    the ``style`` dicts the typed builders emit. A value that loads or runs
    something is left out, as in a stylesheet, unless it loads a *known* address.
    """
    style: Dict[str, str] = {}
    for decl in _split_declarations(style_str or ""):
        if ":" not in decl:
            continue
        prop, _, val = decl.partition(":")  # first colon only (keeps url(http:))
        prop = prop.strip().lower()
        val = val.strip()
        # An escape outside a string could spell a word the check looks for
        escaped = "\\" in re.sub(r"\"[^\"]*\"|'[^']*'", "", val)
        checked = _CSS_ADDRESS_RE.sub(lambda m: "url(#)" if m[2] in known else m[0], val)
        if prop and val and not escaped and not is_unsafe_css_value(checked):
            style[prop] = val
    return style


def text_fields(text: str) -> Dict[str, Any]:
    """The key of an element that shows *text* as it is: GrapesJS reads
    ``content`` as HTML, so text with markup in it goes in a text node."""
    if re.search(r"<|&[#\w]", text):
        return {"components": [{"type": "textnode", "content": text}]}
    return {"content": text}


def _widget_slot_node(slot_id: str) -> Dict[str, Any]:
    """A locatable marker node the caller later swaps for a real typed widget."""
    return {"type": WIDGET_SLOT_TYPE, "attributes": {"data-widget-slot": slot_id}}


# ---------------------------------------------------------------------------
# Tree builder
# ---------------------------------------------------------------------------

class _Frame:
    """A single open element while parsing.

    ``node`` is the element dict being built (``None`` for the document root or
    for a dropped/flattened tag). ``children`` is the list child nodes are
    appended to — for a flattened tag it is the *parent's* list, so the tag's
    safe children survive as siblings.
    """

    __slots__ = ("tag", "node", "children")

    def __init__(self, tag: Optional[str], node: Optional[Dict[str, Any]],
                 children: List[Dict[str, Any]]):
        self.tag = tag
        self.node = node
        self.children = children


class _ComponentTreeBuilder(HTMLParser):
    """Streams HTML into a nested list of GrapesJS component-definition nodes."""

    def __init__(self, known: FrozenSet[str] = frozenset()) -> None:
        super().__init__(convert_charrefs=True)
        self._known = known  # outside addresses that stay
        self._root: List[Dict[str, Any]] = []
        self._stack: List[_Frame] = [_Frame(None, None, self._root)]
        self._drop_data = False  # inside <script>/<style> CDATA

    # -- public result -----------------------------------------------------

    def result(self) -> List[Dict[str, Any]]:
        """Finalise any unclosed tags and return the root component list."""
        while len(self._stack) > 1:
            self._pop()
        return _without_loose_blanks(self._root)

    # -- element attribute → node ------------------------------------------

    def _build_node(self, tag: str, attrs: List[tuple]) -> Dict[str, Any]:
        """Turn a whitelisted tag + its attributes into a bare element node.

        Sanitises as it goes: ``on*`` handlers dropped, ``style`` parsed into a
        dict, ``href``/``src`` kept only when safe, widget-spoofing attributes
        dropped. ``class``/``id``/``data-*`` and other benign attributes (svg
        geometry, ``alt``, ``type``, ...) are preserved.
        """
        attributes: Dict[str, Any] = {}
        style: Dict[str, str] = {}

        for raw_name, raw_value in attrs:
            name = (raw_name or "").lower()
            value = raw_value if raw_value is not None else ""

            if name.startswith("on"):
                continue  # strip event handlers (onclick, onerror, ...)
            if name in _WIDGET_ATTR_BLOCKLIST or name in _ACTION_ATTR_BLOCKLIST or name in _FORM_TARGET_ATTRS:
                continue  # never let markup spoof a data-bound widget or action
            if name == "style":
                style.update(_parse_style(value, self._known))
                continue
            if name == "href" or name in _URL_ATTRS:
                if _is_safe_url(value, name) or (name == "href" and _is_page_route(value)) or value.strip() in self._known:
                    attributes[name] = value.strip()
                continue  # external asset → drop the attribute, keep the element
            if _has_script_scheme(value):
                continue
            if name in ("class", "id"):
                if value:
                    attributes[name] = value
                continue
            attributes[_SVG_ATTR_CASE.get(name, name)] = value

        node: Dict[str, Any] = {"tagName": tag}
        if attributes:
            node["attributes"] = attributes
        if style:
            node["style"] = style
        return node

    # -- HTMLParser hooks --------------------------------------------------

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        self._open(tag, attrs, self_closing=False)

    def handle_startendtag(self, tag: str, attrs: List[tuple]) -> None:
        self._open(tag, attrs, self_closing=True)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in DROP_TAGS:
            self._drop_data = False
            return
        # Pop back to the matching open frame (tolerates missing/misnested ends).
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                while len(self._stack) > i:
                    self._pop()
                return
        # No matching open tag — ignore the stray end tag.

    def handle_data(self, data: str) -> None:
        if self._drop_data or not data:
            return
        collapsed = re.sub(r"\s+", " ", data)
        if not collapsed.strip():
            # Formatting whitespace between tags shows only between inline
            # neighbours; ``_pop`` drops it when the next one is not.
            siblings = self._stack[-1].children
            if not siblings or not _is_inline(siblings[-1]) or any(
                frame.tag in _NO_BLANK_TAGS for frame in self._stack[-1:] + [f for f in self._stack if f.tag == "svg"]
            ):
                return
        self._stack[-1].children.append({"type": "textnode", "content": collapsed})

    def handle_comment(self, data: str) -> None:
        if self._drop_data:
            return
        match = _WIDGET_COMMENT_RE.match(data or "")
        if match:
            slot_id = match.group(1).strip()
            if slot_id:
                self._stack[-1].children.append(_widget_slot_node(slot_id))

    # -- open / close mechanics --------------------------------------------

    def _open(self, tag: str, attrs: List[tuple], self_closing: bool) -> None:
        tag = tag.lower()
        if self._drop_data:
            return
        if tag in DROP_TAGS:
            if not self_closing:
                self._drop_data = True  # enter CDATA-drop until the end tag
            return

        parent = self._stack[-1]

        # Explicit widget splice point: <div data-widget-slot="slot_id"></div>.
        attr_map = {(k or "").lower(): (v or "") for k, v in attrs}
        if tag == "div" and "data-widget-slot" in attr_map:
            slot_id = attr_map["data-widget-slot"].strip()
            if slot_id:
                parent.children.append(_widget_slot_node(slot_id))
                if not self_closing:
                    # Flatten any (unexpected) children out as siblings.
                    self._stack.append(_Frame(tag, None, parent.children))
                return

        in_svg = any(frame.tag == "svg" for frame in self._stack)
        if tag in SAFE_TAGS or (in_svg and tag in _SVG_ONLY_TAGS):
            node = self._build_node(_SVG_TAG_CASE.get(tag, tag), attrs)
            # GrapesJS builds untyped nodes as HTML elements, which draw nothing
            # inside an <svg>; its svg types create them in the SVG namespace.
            if tag == "svg":
                node["type"] = "svg"
            elif in_svg:
                node["type"] = "svg-in"
            parent.children.append(node)
            if not self_closing and tag not in VOID_TAGS:
                self._stack.append(_Frame(tag, node, []))
        elif not self_closing:
            # Unknown/unsafe tag: drop the tag but keep + flatten safe children.
            self._stack.append(_Frame(tag, None, parent.children))

    def _pop(self) -> None:
        """Close the top frame, attaching its collected children to its node."""
        frame = self._stack.pop()
        node = frame.node
        if node is None:  # root or flattened tag — children already placed
            return
        children = frame.children = _without_loose_blanks(frame.children)
        if not children:
            return
        # Single text child → ``content`` (matches the typed builders); mixed or
        # element content → textnode/element children under ``components``.
        if len(children) == 1 and children[0].get("type") == "textnode":
            node.update(text_fields(children[0]["content"]))
        else:
            node["components"] = children
        if frame.tag == "svg":
            _own_drawing_ids(node)


_INLINE_TAGS = frozenset({
    "a", "span", "strong", "em", "b", "i", "small", "cite", "button", "input", "label", "img", "svg",
})
#: Extra text in these is invalid or breaks their layout.
_NO_BLANK_TAGS = frozenset({
    "table", "thead", "tbody", "tfoot", "tr", "ul", "ol", "dl", "select", "optgroup", "svg",
})


def _is_blank(node: Dict[str, Any]) -> bool:
    return node.get("type") == "textnode" and node.get("content") == " "


def _is_inline(node: Dict[str, Any]) -> bool:
    return node.get("tagName") in _INLINE_TAGS


def _without_loose_blanks(children: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """*children* with only the blanks that separate two inline neighbours."""
    return [
        child for i, child in enumerate(children)
        if not _is_blank(child) or (0 < i < len(children) - 1 and _is_inline(children[i + 1]))
    ]


_DRAWING_REF_RE = re.compile(r"url\(\s*['\"]?#([^)'\"\s]+)['\"]?\s*\)")


def _own_drawing_ids(svg: Dict[str, Any]) -> None:
    """Make the ids an ``<svg>`` points to (gradients, clips) its own, in place:
    of two drawings that both call theirs "g", the second would use the first's."""
    nodes: List[Dict[str, Any]] = [svg]
    for node in nodes:
        nodes += node.get("components") or []
    text = json.dumps(svg, sort_keys=True)
    used = {m for m in _DRAWING_REF_RE.findall(text)} | set(re.findall(r'"(?:xlink:)?href": "#([^"]+)"', text))
    mark = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]
    new = {
        node["attributes"]["id"]: f"{node['attributes']['id']}-{mark}" for node in nodes
        if (node.get("attributes") or {}).get("id") in used
        and not re.search(r"-[0-9a-f]{6}$", node["attributes"]["id"])  # done when it was first authored
    }
    if not new:
        return

    def repoint(value: Any) -> Any:
        return _DRAWING_REF_RE.sub(lambda m: f"url(#{new.get(m.group(1), m.group(1))})", value) if (
            isinstance(value, str)) else value

    for node in nodes:
        attrs = node.get("attributes") or {}
        for name, value in attrs.items():
            attrs[name] = repoint(value)
        for name in ("href", "xlink:href"):
            if str(attrs.get(name) or "")[1:] in new:
                attrs[name] = f"#{new[attrs[name][1:]]}"
        if attrs.get("id") in new:
            attrs["id"] = new[attrs["id"]]
        for name, value in (node.get("style") or {}).items():
            node["style"][name] = repoint(value)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def html_to_components(html: str, known: FrozenSet[str] = frozenset()) -> List[Dict[str, Any]]:
    """Convert LLM-authored HTML into a GrapesJS component-definition tree.
    Of the addresses outside the app only the *known* ones stay.

    Returns a list of top-level component nodes ready to drop into a frame's
    ``components`` (the same shape ``loadProjectData`` consumes). Malformed or
    empty input yields an empty list rather than raising.
    """
    if not isinstance(html, str) or not html.strip():
        return []
    builder = _ComponentTreeBuilder(known)
    builder.feed(html)
    builder.close()
    return lift_controls_from_labels(lift_actions_from_text(builder.result()))


# ---------------------------------------------------------------------------
# Components -> markup (what an edit starts from)
# ---------------------------------------------------------------------------

#: Component types that are plain markup; any other typed node is a live
#: widget or a wired control and is kept as it is across an edit.
_PLAIN_TYPES = frozenset({
    "", "text", "textnode", "link", "default", "image", "wrapper", "label",
    "input", "select", "option", "textarea", "form", "button", "checkbox",
    "radio", "svg", "svg-in", "row", "cell", "thead", "tbody", "tfoot", "table",
})
#: The tag of a node the editor saved without one, because it is the usual one of its type.
_TYPE_TAGS = {
    "link": "a", "image": "img", "svg": "svg", "svg-in": "svg", "label": "label",
    "table": "table", "thead": "thead", "tbody": "tbody", "tfoot": "tfoot", "row": "tr", "cell": "td",
}
_KEEP_SLOT_RE = re.compile(r"^keep-(\d+)")


def _is_kept(node: Dict[str, Any]) -> bool:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    node_type = node.get("type") or ""
    # A table with a title setting is the editor's data table, also before a class is chosen for it
    return node_type not in _PLAIN_TYPES or (
        node_type == "table" and bool(attrs.get("data-source") or "chart-title" in attrs))


def components_to_html(
    node: Any, kept: List[Dict[str, Any]], class_names: Optional[Dict[str, str]] = None,
    describe: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> str:
    """The markup of a component, as ``html_to_components`` reads it back.
    A form bound to a class of *class_names* (id -> name) states it as ``data-class``.

    A live widget or wired button is written as ``<!--WIDGET:keep-N kind
    "title" (settings)-->``, the settings as *describe* puts them, and appended to *kept* at index N: ``restore_kept`` puts the
    very same node back where an edit left the marker.
    """
    if not isinstance(node, dict):
        return ""
    if node.get("type") == "textnode":
        return html_lib.escape(str(node.get("content") or ""), quote=False)
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    if _is_kept(node):
        kept.append(node)
        title = attrs.get("chart-title") or attrs.get("metric-title") or attrs.get("data-button-label") or attrs.get("data-title") or ""
        label = f"{node.get('type')} \"{title}\"" if title else str(node.get("type"))
        state = describe(node) if describe else ""
        label = f"{label} ({state})" if state else label
        label = label.replace("--", "-")
        return f"<!--WIDGET:keep-{len(kept) - 1} {label}-->"
    if node.get("type") == "image" and node.get("src"):
        attrs = {**attrs, "src": node["src"]}  # a picture picked in the editor, beside the address it replaced
    tag = node.get("tagName") or _TYPE_TAGS.get(node.get("type") or "", "div")
    classes = (attrs.get("class") or "").split() if isinstance(attrs.get("class"), str) else []
    for item in node.get("classes") or []:
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name not in classes:
            classes.append(name)
    parts = [tag]
    if classes:
        parts.append(f"class='{html_lib.escape(' '.join(classes))}'")
    for name, value in attrs.items():
        if name == "class" or name in _WIDGET_ATTR_BLOCKLIST or name in _ACTION_ATTR_BLOCKLIST:
            continue
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            parts.append(f"{name}='{html_lib.escape(str(value))}'")
    if tag == "form" and (class_names or {}).get(attrs.get("data-source")):
        parts.append(f"data-class='{html_lib.escape(class_names[attrs['data-source']])}'")
    style = node.get("style")
    if isinstance(style, dict) and style:
        css = "; ".join(f"{k}: {v}" for k, v in style.items())
        parts.append(f"style='{html_lib.escape(css)}'")
    opening = "<" + " ".join(parts) + ">"
    if tag in VOID_TAGS:
        return opening
    inner = "".join(components_to_html(child, kept, class_names, describe) for child in node.get("components") or [])
    if not inner and isinstance(node.get("content"), str):
        inner = node["content"]  # HTML, as GrapesJS reads it
    return f"{opening}{inner}</{tag}>"


def restore_kept(nodes: List[Dict[str, Any]], kept: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Put each kept node back at its ``keep-N`` marker, once; a marker that
    names no kept node stays for ``splice_widget`` to handle."""
    for slot_id in dict.fromkeys(find_widget_slots(nodes)):
        match = _KEEP_SLOT_RE.match(slot_id)
        if match and int(match.group(1)) < len(kept):
            nodes = replace_widget_slot(nodes, slot_id, kept[int(match.group(1))])
    return nodes


# Tags BESSER's GUI processor turns into one plain Text, dropping every child
# element (its TEXT_TAGS); only p and headings are block-level.
TEXT_FLATTENED_TAGS = frozenset({
    "p", "span", "label", "strong", "em", "small",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "strike", "u", "s", "del", "ins", "mark",
    "code", "kbd", "samp", "var", "sub", "sup",
    "abbr", "cite", "q", "dfn", "time", "b", "i",
})
_BLOCK_TEXT_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "h5", "h6"})


def _is_action(node: Dict[str, Any]) -> bool:
    return node.get("tagName") in ("a", "button") or node.get("type") in ("link", "action-button")


def _holds_action(items: Any) -> bool:
    return any(
        isinstance(n, dict) and (_is_action(n) or _holds_action(n.get("components")))
        for n in (items if isinstance(items, list) else [])
    )


def lift_actions_from_text(nodes: List[Any]) -> List[Any]:
    """Make links and buttons inside text tags survive web-app generation, in place.

    A text tag holding one becomes a ``div`` with the same attributes and
    style; its loose text becomes ``span`` runs, so text and order are kept
    (an inline tag keeps inline flow). Returns *nodes*.
    """
    for node in nodes if isinstance(nodes, list) else []:
        if not isinstance(node, dict):
            continue
        children = node.get("components")
        lift_actions_from_text(children)
        if (
            node.get("tagName") not in TEXT_FLATTENED_TAGS
            or node.get("type") not in (None, "text")
            or not _holds_action(children)
        ):
            continue
        parts: List[Any] = [node["content"]] if isinstance(node.get("content"), str) else []
        parts += [
            c.get("content", "") if isinstance(c, dict) and c.get("type") == "textnode" else c
            for c in children
        ]
        runs: List[Any] = []
        for i, part in enumerate(parts):
            if not isinstance(part, str):
                runs.append(part)
            elif part.strip():
                # The generated app strips text, so the spaces around a run
                # become margins.
                span: Dict[str, Any] = {"tagName": "span", **text_fields(part.strip())}
                margins = {}
                if part[0].isspace() and i > 0:
                    margins["margin-left"] = "0.25em"
                if part[-1].isspace() and i < len(parts) - 1:
                    margins["margin-right"] = "0.25em"
                if margins:
                    span["style"] = margins
                runs.append(span)
        if node["tagName"] not in _BLOCK_TEXT_TAGS:
            style = node.setdefault("style", {})
            if isinstance(style, dict):
                style.setdefault("display", "inline")
        node["tagName"] = "div"
        node["components"] = runs
        for key in ("type", "editable", "content"):
            node.pop(key, None)
    return nodes


_FORM_CONTROL_TAGS = frozenset({"input", "select", "textarea"})


def _holds_control(items: Any) -> bool:
    return any(
        isinstance(n, dict)
        and (n.get("tagName") in _FORM_CONTROL_TAGS or _holds_control(n.get("components")))
        for n in (items if isinstance(items, list) else [])
    )


def _text_of(node: Any) -> str:
    if not isinstance(node, dict):
        return ""
    parts = [node["content"]] if isinstance(node.get("content"), str) else []
    parts += [_text_of(c) for c in node.get("components") or []]
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def lift_controls_from_labels(nodes: List[Any]) -> List[Any]:
    """Make inputs wrapped in a ``<label>`` survive web-app generation, in place.

    BESSER's GUI processor turns a label into plain text and drops the input
    inside it. ``<label class=x><span>Title</span><input></label>`` becomes
    ``<div class=x><label for=..>Title</label><input></div>``: the label text
    now names the input (``for`` its id or name) and the input is kept.
    Returns *nodes*.
    """
    for node in nodes if isinstance(nodes, list) else []:
        if not isinstance(node, dict):
            continue
        children = node.get("components")
        lift_controls_from_labels(children)
        if (
            node.get("tagName") != "label"
            or node.get("type") not in (None, "text")
            or not _holds_control(children)
        ):
            continue
        controls = [
            c for c in children
            if isinstance(c, dict) and (c.get("tagName") in _FORM_CONTROL_TAGS or _holds_control(c.get("components")))
        ]
        text = " ".join(
            t for t in [node.get("content") if isinstance(node.get("content"), str) else ""]
            + [_text_of(c) for c in children if c not in controls]
            if t and t.strip()
        ).strip()
        runs: List[Any] = []
        if text:
            label: Dict[str, Any] = {"tagName": "label", **text_fields(text)}
            # The text's own look (e.g. <span class='ds-label'>) stays on it
            styled = next(
                (c for c in children if isinstance(c, dict) and c not in controls and c.get("tagName")),
                None,
            )
            if styled and isinstance(styled.get("attributes"), dict):
                label["attributes"] = dict(styled["attributes"])
            if isinstance(styled, dict) and styled.get("style"):
                label["style"] = styled["style"]
            first = controls[0]
            ref = (first.get("attributes") or {}).get("id") or (first.get("attributes") or {}).get("name")
            if ref and first.get("tagName") in _FORM_CONTROL_TAGS:
                label.setdefault("attributes", {})["for"] = ref
            runs.append(label)
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        attrs.pop("for", None)
        node["tagName"] = "div"
        node["components"] = runs + controls
        for key in ("type", "editable", "content"):
            node.pop(key, None)
    return nodes


def find_widget_slots(nodes: List[Dict[str, Any]]) -> List[str]:
    """Return the slot ids of every widget-slot marker in *nodes* (depth-first)."""
    found: List[str] = []

    def _walk(items: Any) -> None:
        if not isinstance(items, list):
            return
        for node in items:
            if not isinstance(node, dict):
                continue
            if node.get("type") == WIDGET_SLOT_TYPE:
                slot_id = node.get("attributes", {}).get("data-widget-slot")
                if slot_id:
                    found.append(slot_id)
            _walk(node.get("components"))

    _walk(nodes)
    return found


def replace_widget_slot(
    nodes: List[Dict[str, Any]],
    slot_id: str,
    widget_node: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return a NEW tree with every ``slot_id`` marker replaced by *widget_node*.

    Deep — recurses into ``components`` — and non-mutating: the input tree and
    *widget_node* are left untouched (a fresh deepcopy of the widget is spliced
    in at each matching slot).
    """
    def _transform(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for node in items:
            if (
                isinstance(node, dict)
                and node.get("type") == WIDGET_SLOT_TYPE
                and node.get("attributes", {}).get("data-widget-slot") == slot_id
            ):
                out.append(copy.deepcopy(widget_node))
                continue
            new_node = copy.deepcopy(node)
            if isinstance(new_node, dict) and isinstance(new_node.get("components"), list):
                new_node["components"] = _transform(new_node["components"])
            out.append(new_node)
        return out

    return _transform(nodes)


def splice_widget(
    nodes: List[Dict[str, Any]],
    widget_node: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return ``(tree, placed)``: a NEW tree with *widget_node* at the first
    widget-slot marker and every other marker removed.

    The editor has no widget-slot component, so a marker left in the tree is a
    node it cannot load. With no *widget_node* every marker is removed.
    ``placed`` is False when the tree had no marker to splice into.
    """
    placed = False

    def _transform(items: List[Any]) -> List[Any]:
        nonlocal placed
        out: List[Any] = []
        for node in items:
            if isinstance(node, dict) and node.get("type") == WIDGET_SLOT_TYPE:
                if widget_node is not None and not placed:
                    out.append(copy.deepcopy(widget_node))
                    placed = True
                continue
            if isinstance(node, dict) and isinstance(node.get("components"), list):
                node = {**node, "components": _transform(node["components"])}
            out.append(node)
        return out

    return _transform(nodes), placed
