import json,sys,collections,os
def find(o):
    if isinstance(o,dict):
        if isinstance(o.get("pages"),list) and "styles" in o and o["pages"] and isinstance(o["pages"][0],dict) and "frames" in o["pages"][0]: yield o; return
        for v in o.values(): yield from find(v)
    elif isinstance(o,list):
        for v in o: yield from find(v)
def walk(n):
    if isinstance(n,dict):
        yield n
        for c in n.get("components") or []: yield from walk(c)
def cls(n):
    a=n.get("attributes") or {}
    c=(a.get("class") or "").split()
    for x in n.get("classes") or []: c.append(x.get("name") if isinstance(x,dict) else x)
    return c
def text(n): return " ".join(x.get("content","") for x in walk(n) if isinstance(x.get("content"),str)).strip()
for f in sys.argv[1:]:
    try: d=json.load(open(f))
    except Exception as e: print(f,"ERR",e); continue
    for m in find(d):
        pages=m["pages"]
        print("\n==",f.replace("/Users/sulejmani/Desktop/BESSER-Experimental/",""),"pages",len(pages),"styles",len(m["styles"]))
        for p in pages:
            w=p["frames"][0]["component"]; top=w.get("components") or []
            def lab(c): return (c.get("tagName") or c.get("type") or "div")+"."+".".join(cls(c)[:2])
            nodes=list(walk(w))
            navs=[n for n in nodes if n.get("tagName")=="nav" or "ds-nav" in cls(n) or "assistant-nav-header" in cls(n)]
            types=collections.Counter(n.get("type") for n in nodes if n.get("type") in("table","bar-chart","pie-chart","line-chart","radar-chart","metric-card","action-button","form","link"))
            unbound=[n.get("type") for n in nodes if n.get("type") in("table","bar-chart","pie-chart","line-chart","radar-chart","metric-card") and not (n.get("attributes") or {}).get("data-source")]
            links=[(text(n)[:18],(n.get("attributes") or {}).get("href")) for n in nodes if n.get("type")=="link" or n.get("tagName")=="a"]
            btn=[text(n)[:20] for n in nodes if n.get("tagName")=="button" and n.get("type")!="action-button" and not (n.get("attributes") or {}).get("data-action-type")]
            print(f"  [{p.get('name')}] id={p.get('id')} route={p.get('route_path')} top={[lab(c) for c in top][:8]}")
            print(f"     navs={len(navs)} widgets={dict(types)} unbound={unbound} deadbuttons={btn[:6]}")
            print(f"     links={links[:14]}")
