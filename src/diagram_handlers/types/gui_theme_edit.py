"""Changing the theme of an existing GUI: the ``set_theme`` edit.

The ``:root`` rule holds the theme. New designs only read it (``var(--ds-*)``);
in a project saved before that, the ``ds-*`` and ``screen-*`` rules repeat its
colours, so those values are changed with it. A value the user gave a rule or
an element of their own is not the theme's and stays.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic.color import COLORS_BY_NAME, parse_str

from .gui_design_system import (
    DEFAULT_DOMAIN,
    DOMAINS,
    THEMES,
    _hex_to_rgba,
    _readable_on,
    _rgb,
    _safe_css_value,
    merge_theme_overrides,
    stylesheet_rules_from_tokens,
)

_PALETTE = ("primary", "secondary", "accent", "surface", "background", "text", "muted", "border")
_COLOR_RE = re.compile(r"#[0-9a-f]{3,6}\b|rgba?\([^)]*\)", re.IGNORECASE)
_VAR_RE = re.compile(r"var\((--[\w-]+)\s*(?:,([^()]*(?:\([^()]*\))?[^()]*))?\)")
_MIX_RE = re.compile(r"color-mix\(in srgb,\s*(#[0-9a-f]{6})\s+([\d.]+)%,\s*transparent\)", re.IGNORECASE)

# Colours of the default screens before they read the theme: (class, property) -> (colour in it, token)
_OLD_SCREEN_COLORS = {
    ("screen-nav", "background"): ("#4b3c82", "primary"),
    ("screen-nav", "color"): ("#ffffff", "primary"),
    ("screen-link", "color"): ("#ffffff", "primary"),
    ("screen-content", "background"): ("#f5f5f5", "background"),
    ("screen-title", "color"): ("#333333", "text"),
    ("screen-intro", "color"): ("#666666", "muted"),
    ("screen-button", "background"): ("#2563eb", "primary"),
    ("screen-button", "color"): ("#ffffff", "primary"),
}
# What a button of the older editor wrote into its own rule
_OLD_BUTTON = "linear-gradient(90deg,#2563eb0%,#1e40af100%)"


# A plain name means a tone that suits a screen, not the pure CSS colour
_NAMED_COLORS = {
    "red": "#e74c3c", "blue": "#2563eb", "green": "#2ecc71",
    "yellow": "#f1c40f", "orange": "#e67e22", "purple": "#9b59b6",
    "pink": "#ff69b4", "teal": "#1abc9c", "cyan": "#00bcd4",
    "black": "#111827", "white": "#ffffff", "gray": "#6b7280",
    "grey": "#6b7280", "navy": "#1e3a5f", "indigo": "#4f46e5",
    "violet": "#8b5cf6", "brown": "#92400e", "gold": "#d4af37",
    "silver": "#c0c0c0", "maroon": "#800000", "lime": "#84cc16",
    "magenta": "#d946ef",
    # Not CSS names, but people ask for them
    "cream": "#fffdd0", "mint": "#98ff98",
}
_LENGTH_RE = re.compile(r"\d*\.?\d+(px|rem|em|%)?")
_GRADIENT_RE = re.compile(r"(?:repeating-)?(?:linear|radial|conic)-gradient\((.+)\)", re.IGNORECASE)


def resolve_color(value: Any, model: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """A colour name, a CSS colour or a theme variable of *model* as a CSS colour; None for
    any other text, which a browser would drop. "dark green" is the CSS name ``darkgreen``."""
    root = _root_rule((model or {}).get("styles") or []) or {}
    text = _VAR_RE.sub(lambda m: str((root.get("style") or {}).get(m.group(1), "")), str(value or "")).strip()
    name = re.sub(r"[\s_-]+", "", text.lower())
    if name in _NAMED_COLORS:
        return _NAMED_COLORS[name]
    if name in COLORS_BY_NAME:
        return "#" + "".join(f"{part:02x}" for part in COLORS_BY_NAME[name])
    if not text.lower().startswith(("#", "rgb", "hsl")):
        return None
    try:
        color = parse_str(text)
    except ValueError:
        return None
    if text.startswith("#") or color.alpha is not None:
        return text
    return "#" + "".join(f"{round(part * 255):02x}" for part in (color.r, color.g, color.b))


def _resolve_hero(value: str, model: Optional[Dict[str, Any]]) -> Optional[str]:
    """A colour, or a gradient whose every stop is one."""
    gradient = _GRADIENT_RE.fullmatch(value.strip())
    if not gradient or not _safe_css_value(value):
        return resolve_color(value, model)
    first, *stops = re.split(r",(?![^()]*\))", gradient.group(1))
    if re.match(r"\s*(to|from|at|circle|ellipse|-?[\d.]+(deg|turn|rad))\b", first) is None:
        stops.insert(0, first)
    colors = [re.sub(r"(\s+-?[\d.]+(%|px|rem|deg))+\s*$", "", stop).strip() for stop in stops]
    usable = all(c.startswith("var(--ds-") or (resolve_color(c, model) and " " not in c.split("(")[0]) for c in colors)
    return value.strip() if usable else None


def resolve_theme(
    theme: Dict[str, Any], model: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, str], List[str]]:
    """The fields of a ``GUIThemeSpec`` as values CSS can use, and the fields that are none."""
    out: Dict[str, str] = {}
    unread: List[str] = []
    for key, asked in theme.items():
        text = str(asked or "").strip()
        if not text:
            continue
        if key == "radius":
            length = _LENGTH_RE.fullmatch(text)
            value = text if length and (length.group(1) or not float(text)) else f"{text}px" if length else None
        else:
            value = _resolve_hero(text, model) if key == "heroBackground" else resolve_color(text, model)
        if value:
            out[key] = value
        else:
            unread.append(key)
    return out, unread


def rule_key(rule: Dict[str, Any]) -> Tuple[str, str]:
    """``(selector, media)`` of a style rule, in any of the forms the editor saves."""
    parts = []
    for sel in rule.get("selectors") or []:
        name = sel.get("name") if isinstance(sel, dict) else sel
        if isinstance(name, str) and name:
            by_id = isinstance(sel, dict) and sel.get("type") == 2
            parts.append(f"#{name}" if by_id else name if name[0] in "#." else f".{name}")
    selector = "".join(parts) + (f":{rule['state']}" if rule.get("state") else "")
    raw = str(rule.get("selectorsAdd") or "").strip()
    return ", ".join(s for s in (selector, raw) if s), str(rule.get("mediaText") or "")


def _hex(color: str) -> str:
    """A ``#rgb`` / ``rgb()`` colour as ``#rrggbb``; any other text as it is."""
    text = color.strip().lower()
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        return "#" + "".join(c * 2 for c in text[1:])
    parts = re.fullmatch(r"rgba?\(([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+1(?:\.0+)?)?\)", text)
    return "#" + "".join(f"{int(float(p)):02x}" for p in parts.groups()) if parts else text


def _plain(value: Any, root: Dict[str, str]) -> str:
    """*value* in one comparable spelling, with the variables of *root* filled in."""
    text = str(value)
    for _ in range(3):  # a variable may hold another one
        text = _VAR_RE.sub(lambda m: str(root.get(m.group(1)) or m.group(2) or "").strip(), text)
    text = _COLOR_RE.sub(lambda m: _hex(m.group(0)), text)
    text = _MIX_RE.sub(lambda m: _hex_to_rgba(m.group(1), float(m.group(2)) / 100), text)
    if text.strip().lower() == "white":
        return "#ffffff"
    return re.sub(r"[\s\"']+", "", text).lower()


def _longhands(style: Dict[str, Any]) -> Dict[str, Any]:
    """*style* with the longhand properties the editor saves its shorthands as."""
    out: Dict[str, Any] = {}
    for prop, value in style.items():
        out[prop] = value
        color = str(value).split(" ", 2)[-1]
        if prop in ("border", "border-color"):
            for side in ("top", "right", "bottom", "left"):
                out[f"border-{side}-color"] = color
            out["border-color"] = color
        elif prop in ("border-left", "border-bottom"):
            out[f"{prop}-color"] = color
        elif prop == "border-radius":
            for corner in ("top-left", "top-right", "bottom-right", "bottom-left"):
                out[f"border-{corner}-radius"] = value
        elif prop == "background":
            out["background-image" if "gradient" in str(value) else "background-color"] = value
    return out


def _root_rule(styles: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return next((
        r for r in styles
        if isinstance(r, dict) and rule_key(r) == (":root", "") and isinstance(r.get("style"), dict)
        and "--ds-primary" in r["style"]
    ), None)


def _domain_of(root: Dict[str, str]) -> str:
    """The preset the stylesheet of *root* was made from: the one sharing most of its values."""
    def shared(domain: str) -> int:
        preset = THEMES[domain]
        values = {f"--ds-{k}": v for k, v in preset["palette"].items()}
        values.update({"--ds-radius": preset["radius"], "--ds-space-lg": preset["spacing"]["lg"],
                       "--ds-font": preset["font"], "--ds-font-heading": preset["font_heading"]})
        return sum(_plain(root.get(k, ""), {}) == _plain(v, {}) for k, v in values.items())

    best = max(DOMAINS, key=shared)
    return best if shared(best) else DEFAULT_DOMAIN


def _mix(color: str, other: str, share: float) -> str:
    a, b = _rgb(color), _rgb(other)
    return "#" + "".join(f"{round(x + (y - x) * share):02x}" for x, y in zip(a, b)) if a and b else color


def _readable_palette(overrides: Dict[str, str], current: Dict[str, str]) -> Dict[str, str]:
    """*overrides* with the colours that must follow a page background going
    from light to dark, or back, when the request did not name them."""
    background = overrides.get("background")
    if not background or not _rgb(background) or not _rgb(current.get("background", "")):
        return overrides
    ink = _readable_on(background)
    if ink == _readable_on(current["background"]):
        return overrides
    dark = ink == "#ffffff"
    return {
        "text": "#f1f5f9" if dark else "#0f172a",
        "muted": _mix(ink, background, 0.35),
        "surface": _mix(background, "#ffffff", 0.08) if dark else "#ffffff",
        "border": _mix(background, ink, 0.2),
        **overrides,
    }


_HERO_PARTS = {"heroBackground": ("background", "background-image", "background-color"), "heroText": ("color",)}


def _own_hero(styles: List[Dict[str, Any]], root: Dict[str, str], theme: Dict[str, Any]) -> Dict[str, str]:
    """The hero colours the ``.ds-hero`` rules hold where they are not those of *theme*: ``:root`` has none
    of them, so a hero colour of the design, or of an earlier change, is known from these rules only."""
    own = {}
    for rule in styles:
        style = rule.get("style")
        if rule_key(rule) != (".ds-hero", "") or not isinstance(style, dict):
            continue
        for key, props in _HERO_PARTS.items():
            value = next((str(style[p]) for p in props if style.get(p) not in (None, "", "none")), "")
            if value:
                own[key] = value
    given = {"heroBackground": theme["hero_bg"], "heroText": theme["hero_text"]}
    return {k: v for k, v in own.items() if _plain(v, root) != _plain(given[k], root)}


def _set_hero(styles: List[Dict[str, Any]], asked: Dict[str, str]) -> None:
    """Put the hero colours that are *asked* for in the rules of the hero, whatever these hold now."""
    for rule in styles:
        selector, media = rule_key(rule)
        style = rule.get("style")
        if media or not isinstance(style, dict):
            continue
        for key, selectors in (("heroBackground", (".ds-hero",)), ("heroText", (".ds-hero", ".ds-hero .ds-heading"))):
            props = _HERO_PARTS[key]
            if key in asked and selector in selectors and any(p in style for p in props):
                for prop in props:
                    style.pop(prop, None)
                style[props[0]] = asked[key]


def change_theme(model: Dict[str, Any], overrides: Dict[str, Any]) -> List[str]:
    """Apply theme *overrides* (the fields of ``GUIThemeSpec``) to *model* in place.

    Returns the tokens that changed, ``[]`` when none of the values is one CSS can use.
    """
    asked = {k: _hex(_safe_css_value(v)) for k, v in (overrides or {}).items() if _safe_css_value(v)}
    if not asked:
        return []
    styles = [r for r in model.get("styles") or [] if isinstance(r, dict)]
    root = _root_rule(styles)
    old_root = dict(root["style"]) if root else {}
    domain = _domain_of(old_root)
    current = {k: _hex(old_root[f"--ds-{k}"]) for k in _PALETTE if old_root.get(f"--ds-{k}")}
    if old_root.get("--ds-radius"):
        current["radius"] = old_root["--ds-radius"]
    asked = _readable_palette(asked, current or THEMES[domain]["palette"])
    current.update(_own_hero(styles, old_root, merge_theme_overrides(domain, current)))
    hero_text = _plain(current.get("heroText") or merge_theme_overrides(domain, {**current, **asked})["hero_text"], old_root)
    ink = readable_text(asked.get("heroBackground", ""))
    if ink and "heroText" not in asked and not reads_on(hero_text, asked["heroBackground"]):
        asked["heroText"] = ink  # the text there was chosen for another background

    was = {rule_key(r): r["style"] for r in stylesheet_rules_from_tokens(merge_theme_overrides(domain, current))}
    rules = stylesheet_rules_from_tokens(merge_theme_overrides(domain, {**current, **asked}))
    now = {rule_key(r): r["style"] for r in rules}
    if root is None:
        model["styles"] = rules + styles
        changed = sorted(asked)
    else:
        # A font the user chose in the editor is part of the theme too
        fresh = {k: v for k, v in now[(":root", "")].items() if v != was[(":root", "")].get(k) or k not in old_root}
        root["style"].update(fresh)
        root["style"]["--ds-on-primary"] = _readable_on(_hex(root["style"]["--ds-primary"]))
        changed = [k for k in asked if _plain(current.get(k, ""), old_root) != _plain(asked[k], old_root)]
        before = {**was[(":root", "")], **old_root}
        for rule in styles:
            if rule is not root and isinstance(rule.get("style"), dict) and rule_key(rule) in now:
                key = rule_key(rule)
                _follow(rule["style"], _longhands(was[key]), _longhands(now[key]), before, root["style"])
        _set_hero(styles, asked)
    _follow_old_screens(model, changed)
    _follow_assistant_bands(model, current, asked)
    return changed


def _follow(style: Dict[str, Any], was: Dict[str, Any], now: Dict[str, Any],
            old_root: Dict[str, str], root: Dict[str, str]) -> None:
    """Give each value of *style* that is the theme's (*was*, read with *old_root*) its new one (*now*, with *root*)."""
    for prop, value in list(style.items()):
        if prop not in was or prop not in now or _plain(value, old_root) != _plain(was[prop], old_root):
            continue
        if _plain(now[prop], root) != _plain(was[prop], old_root):
            style[prop] = now[prop]


def _old_parts(model: Dict[str, Any]) -> Dict[str, str]:
    """The oldest default screens hold their look by element: the class each part has today, by its ``#id``."""
    parts: Dict[str, str] = {}

    def links(node: Dict[str, Any]) -> None:
        for child in _children(node):
            if child.get("type") == "link":
                parts[_selector_of(child)] = ".screen-link"
            links(child)

    for page in model.get("pages") or []:
        for frame in (page.get("frames") or []) if isinstance(page, dict) else []:
            for shell in _children(frame.get("component") if isinstance(frame, dict) else None):
                for part in _children(shell) if "auto-page" in _class_names(shell) else []:
                    if "auto-page-nav" in _class_names(part):
                        parts[_selector_of(part)] = ".screen-nav"
                        links(part)
                    elif "auto-page-main" in _class_names(part):
                        parts[_selector_of(part)] = ".screen-content"
                        for child in _children(part):
                            if child.get("tagName") in ("h1", "p"):
                                parts[_selector_of(child)] = ".screen-title" if child["tagName"] == "h1" else ".screen-intro"
    return parts


def _follow_old_screens(model: Dict[str, Any], changed: List[str]) -> None:
    parts = _old_parts(model)
    for rule in model.get("styles") or []:
        selector, media = rule_key(rule) if isinstance(rule, dict) else ("", "")
        style = rule.get("style") if isinstance(rule, dict) else None
        if media or not isinstance(style, dict):
            continue
        name = parts.get(selector, selector)
        if selector.startswith("#") and _plain(style.get("background") or style.get("background-image"), {}) == _OLD_BUTTON:
            name = ".screen-button"
        for (cls, prop), (value, token) in _OLD_SCREEN_COLORS.items():
            if name != f".{cls}" or token not in changed:
                continue
            for key in ("background", "background-image", "background-color") if prop == "background" else (prop,):
                if key not in style or value not in _plain(style[key], {}):
                    continue
                del style[key]
                style["background-color" if prop == "background" else prop] = (
                    "var(--ds-on-primary)" if prop == "color" and token == "primary" else f"var(--ds-{token})"
                )


def _children(node: Any) -> List[Dict[str, Any]]:
    found = node.get("components") if isinstance(node, dict) else None
    return [child for child in found if isinstance(child, dict)] if isinstance(found, list) else []


def _selector_of(node: Dict[str, Any]) -> str:
    attrs = node.get("attributes")
    return f"#{attrs.get('id')}" if isinstance(attrs, dict) else ""


def _class_names(node: Dict[str, Any]) -> List[str]:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    return str(attrs.get("class") or "").split() + [
        str(c.get("name") if isinstance(c, dict) else c) for c in node.get("classes") or []
    ]


def _follow_assistant_bands(model: Dict[str, Any], current: Dict[str, str], asked: Dict[str, str]) -> None:
    """Menu bars and page wrappers made before they had class rules carry the theme's colours themselves."""
    swap = {current[k]: f"var(--ds-{k})" for k in reversed(_PALETTE) if k in asked and k in current}
    if not swap:
        return
    ids = set()

    def recolor(style: Any) -> None:
        for prop, value in list(style.items()) if isinstance(style, dict) else []:
            if "var(" in str(value):
                continue
            style[prop] = _COLOR_RE.sub(lambda m: swap.get(_hex(m.group(0)), m.group(0)), str(value))

    def walk(node: Any, wrapper: bool = False) -> None:
        if not isinstance(node, dict):
            return
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if wrapper or any(n.startswith("assistant-nav") for n in _class_names(node)):
            recolor(node.get("style"))
            ids.add(attrs.get("id"))
        for child in node.get("components") or []:
            walk(child)

    for page in model.get("pages") or []:
        for frame in (page.get("frames") or []) if isinstance(page, dict) else []:
            walk(frame.get("component") if isinstance(frame, dict) else None, wrapper=True)
    for rule in model.get("styles") or []:
        selector = rule_key(rule)[0] if isinstance(rule, dict) else ""
        if selector.startswith("#") and selector[1:] in ids:
            recolor(rule.get("style"))


def _luminance(color: str) -> Optional[float]:
    rgb = _rgb(_hex(color))
    if not rgb:
        return None
    r, g, b = (c / 255 / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def readable_text(ground: str) -> str:
    """A text colour that reads on *ground*, ``""`` for a colour not known here (hsl, names)."""
    color = _hex(ground)
    return _readable_on(color) if _rgb(color) else ""


def reads_on(color: str, ground: str) -> bool:
    """Whether text of *color* has enough contrast (WCAG large text) on *ground*."""
    a, b = _luminance(color or ""), _luminance(ground)
    return a is not None and b is not None and (max(a, b) + 0.05) / (min(a, b) + 0.05) >= 3
