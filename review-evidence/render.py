"""GrapesJS project JSON -> static HTML per page (widgets drawn as labelled boxes)."""
import json, html, sys, os
VOID = {"input", "img", "br", "hr"}
def css_of(styles):
    out = []
    for r in styles or []:
        if not isinstance(r, dict): continue
        sel = r.get("selectorsAdd") or ""
        sels = r.get("selectors") or []
        parts = "".join(s if isinstance(s, str) and s[:1] in "#." else "." + (s.get("name") if isinstance(s, dict) else s) for s in sels)
        if parts and sel: sel = parts + sel if sel.startswith(":") else parts + ", " + sel
        sel = (parts or sel) + (":" + r["state"] if r.get("state") else "")
        if not sel: continue
        body = ";".join(f"{k}:{v}" for k, v in (r.get("style") or {}).items())
        rule = f"{sel}{{{body}}}"
        if r.get("mediaText"): rule = f"@media {r['mediaText']}{{{rule}}}"
        out.append(rule)
    return "\n".join(out)
def style_attr(n):
    s = n.get("style")
    return ";".join(f"{k}:{v}" for k, v in s.items()) if isinstance(s, dict) else (s or "")
def node(n):
    if not isinstance(n, dict): return ""
    t = n.get("type")
    if t == "textnode": return html.escape(str(n.get("content", "")))
    a = dict(n.get("attributes") or {})
    classes = (a.pop("class", "") or "").split() + [c.get("name") if isinstance(c, dict) else c for c in n.get("classes") or []]
    if t in ("table", "bar-chart", "pie-chart", "line-chart", "radar-chart", "metric-card"):
        title = a.get("chart-title") or a.get("metric-title") or ""
        extra = ""
        if t == "table":
            try: cols = [c.get("label") for c in json.loads(a.get("columns") or "[]")]
            except Exception: cols = []
            extra = "<table style='width:100%;border-collapse:collapse;font-size:13px'><tr>" + "".join(f"<th style='text-align:left;border-bottom:1px solid #ccc;padding:6px'>{html.escape(str(c))}</th>" for c in cols) + "</tr><tr><td colspan=99 style='padding:14px;color:#888'>rows from the class data" + (" · add/edit/delete" if a.get("action-buttons") == "true" else " · read-only") + "</td></tr></table>"
        elif t == "metric-card":
            extra = f"<div style='font-size:28px;font-weight:700'>123</div><small>{a.get('aggregation','')}</small>"
        else:
            extra = f"<div style='height:160px;background:repeating-linear-gradient(90deg,#cbd5e1 0 24px,transparent 24px 40px);opacity:.6'></div>"
        return f"<div data-widget='{t}' style='border:1px dashed #94a3b8;border-radius:10px;padding:12px;margin:8px 0;background:#fff;{style_attr(n) if t!='table' else ''}'><b>[{t}] {html.escape(str(title))}</b>{extra}</div>"
    tag = n.get("tagName") or ({"link": "a", "text": "div", "action-button": "button", "image": "img", "wrapper": "div"}.get(t) or "div")
    if t == "action-button" and not n.get("components") and not n.get("content"):
        n = {**n, "content": a.get("data-button-label", "")}
    attrs = "".join(f' {k}="{html.escape(str(v), quote=True)}"' for k, v in a.items() if isinstance(v, (str, int, float)))
    if classes: attrs += f' class="{" ".join(c for c in classes if c)}"'
    st = style_attr(n)
    if st: attrs += f' style="{html.escape(st, quote=True)}"'
    if tag in VOID: return f"<{tag}{attrs}>"
    inner = html.escape(str(n.get("content"))) if isinstance(n.get("content"), str) and not n.get("components") else ""
    inner += "".join(node(c) for c in n.get("components") or [])
    return f"<{tag}{attrs}>{inner}</{tag}>"
def render(model, outdir, prefix):
    os.makedirs(outdir, exist_ok=True)
    css = css_of(model.get("styles"))
    files = []
    for p in model["pages"]:
        w = p["frames"][0]["component"]
        body = "".join(node(c) for c in w.get("components") or [])
        doc = f"<!doctype html><meta charset=utf-8><title>{html.escape(p.get('name',''))}</title><style>body{{margin:0}}\n{css}</style><body style=\"{html.escape(style_attr(w), quote=True)}\">{body}</body>"
        name = "".join(ch if ch.isalnum() else "-" for ch in str(p.get("name"))).lower()
        f = os.path.join(outdir, f"{prefix}-{name}.html"); open(f, "w").write(doc); files.append(f)
    return files
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__)); from survey import find
    for f in sys.argv[2:]:
        for m in find(json.load(open(f))):
            print("\n".join(render(m, sys.argv[1], os.path.basename(os.path.dirname(f)))))
