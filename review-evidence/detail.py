import json,sys
sys.path.insert(0,sys.argv[1]); from survey import find,walk,cls,text
for f in sys.argv[2:]:
    d=json.load(open(f))
    for m in find(d):
        print("\n==",f[-45:])
        for p in m["pages"]:
            w=p["frames"][0]["component"]
            def rec(n,form=None,depth=0):
                a=n.get("attributes") or {}
                t=n.get("type"); tag=n.get("tagName")
                if t and t.endswith("chart") or t=="metric-card":
                    print("  ",p["name"],"|",t,{k:(str(v)[:150]) for k,v in a.items() if k in("data-source","label-field","data-field","series","chart-title","metric-title","aggregation","filter","data")}, "series" in n and str(n.get("series"))[:200])
                if tag=="form":
                    print("  ",p["name"],"| FORM",{k:str(v)[:60] for k,v in a.items()}, "inputs:",[ (x.get("attributes") or {}).get("name") for x in walk(n) if x.get("tagName") in("input","select","textarea")])
                    form=n
                if tag=="button" or t=="action-button":
                    print("  ",p["name"],"| BTN",repr(text(n)[:24]),"type=",t,"inform=",bool(form),{k:str(v)[:40] for k,v in a.items() if k.startswith("data-") or k=="type"})
                if tag in("input","select","textarea") and not form:
                    print("  ",p["name"],"| LOOSE INPUT",a.get("name"),a.get("placeholder"))
                if t=="table":
                    cols=a.get("columns"); 
                    print("  ",p["name"],"| TABLE",a.get("chart-title"),"src=",str(a.get("data-source"))[:14],"actions=",a.get("action-buttons"),"cols=",[ (c.get("field"),c.get("columnType")) for c in cols][:8] if isinstance(cols,list) else str(cols)[:80])
                for c in n.get("components") or []: rec(c,form,depth+1)
            rec(w)
