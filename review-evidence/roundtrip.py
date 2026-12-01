import json,copy,sys
from survey import find
from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler,_iter_section_components,_ensure_page_wrapper,_build_section_component,_section_label,_node_text
from diagram_handlers.types.gui_html_converter import components_to_html
h=GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
B="/Users/sulejmani/Desktop/BESSER-Experimental/"
def norm(n):
    """Comparable form: tag, classes, attrs, style, text, children (textnode/content unified)."""
    if not isinstance(n,dict): return n
    if n.get("type")=="textnode": return ("T"," ".join(str(n.get("content","")).split()))
    a=dict(n.get("attributes") or {}); cl=sorted((a.pop("class","") or "").split()+[c.get("name") if isinstance(c,dict) else c for c in n.get("classes") or []])
    kids=[norm(c) for c in n.get("components") or []]
    if not kids and isinstance(n.get("content"),str) and n["content"].strip(): kids=[("T"," ".join(n["content"].split()))]
    kids=[k for k in kids if k!=("T","")]
    typ=n.get("type") if n.get("type") not in (None,"","text","default","link","image") else None
    tag=n.get("tagName") or {"link":"a","image":"img"}.get(n.get("type"),"div")
    return (tag,typ,tuple(cl),tuple(sorted((k,str(v)) for k,v in a.items())),tuple(sorted((n.get("style") or {}).items())) if isinstance(n.get("style"),dict) else (),tuple(kids))
for f in sys.argv[1:]:
    for m in find(json.load(open(B+f))):
        ok=bad=0; first=None
        for p in m["pages"]:
            for _,_,c in _iter_section_components(_ensure_page_wrapper(p)):
                kept=[]; src=components_to_html(c,kept)
                new=_build_section_component({"html":src},None,kept)
                if norm(new)==norm(c): ok+=1
                else:
                    bad+=1
                    if first is None:
                        def diff(a,b,path=""):
                            if a==b: return None
                            if not(isinstance(a,tuple) and isinstance(b,tuple) and len(a)==6 and len(b)==6): return (path,str(a)[:160],str(b)[:160])
                            for i,nm in enumerate(["tag","type","cls","attrs","style"]):
                                if a[i]!=b[i]: return (path+"/"+a[0]+":"+nm,str(a[i])[:200],str(b[i])[:200])
                            if len(a[5])!=len(b[5]): return (path+"/"+a[0]+":nkids",str([k[0] for k in a[5]])[:200],str([k[0] for k in b[5]])[:200])
                            for x,y in zip(a[5],b[5]):
                                d=diff(x,y,path+"/"+a[0])
                                if d: return d
                        first=(p["name"],_section_label(c),str(diff(norm(c),norm(new))),"")
        print(f[-45:],"sections ok",ok,"differ",bad,"| source chars",len(h._section_sources(m)))
        if first: print("   first diff:",first[0],"/",first[1]); print("   SRC",first[2]); print("   NEW",first[3])
