"""Fit the same local direct memory using corroboration across physically neighboring balls."""
from collections import defaultdict
import numpy as np
from . import tt583_local_memory as m
from .tt4_transfer_trial import _read, _write


def train(rows):
    by_parent=defaultdict(list)
    for r in rows:
        if r is not None:
            by_parent[r["id"]].append(r)
    result=[]
    for group in by_parent.values():
        ys=np.asarray([r["y"] for r in group])
        vote=ys.mean(axis=0)
        # If a correction spoiled any previously paid neighbor, this
        # family cannot vote for replacing the original movement with it.
        vote[np.any(ys<=-1.,axis=0)]=-1.
        result.extend(dict(id=r["id"],x=r["x"],y=vote) for r in group)
    return result


def main():
    c=m.course;p=c.check()
    scale=_read(c.ROOT/"local-memory-results.json")["scale"]
    rows=[m.observed(q) for q in p["families"]]
    rows.extend(m.observed(q,v["label"],i) for i,q in enumerate(p["families"])
                for v in q["variants"] if v["label"].startswith("fit_"))
    model=train(rows);logs=[]
    for label,cases in (("new_neighbor",[(i,q,v["label"]) for i,q in enumerate(p["families"])
                         for v in q["variants"] if v["label"].startswith("test_")]),
                        ("independent_family",[(None,q,None) for q in p["unrelated"]])):
        for i,q,v in cases:
            r=m.observed(q,v,i)
            if r is None:
                continue
            j=m.decide(model,r["x"],scale)
            logs.append(dict(split=label,id=q["id"],variant=v,mode=c.MODES[j],
                             stock=r["actual"][0],selected=r["actual"][j]))
    summary={}
    for split in ("new_neighbor","independent_family"):
        test=[r for r in logs if r["split"]==split]
        summary[split]=dict(n=len(test),paid=sum(r["selected"]["legal"] for r in test),
            saved=sum(r["selected"]["legal"] and not r["stock"]["legal"] for r in test),
            spoiled=sum(r["stock"]["legal"] and not r["selected"]["legal"] for r in test))
    _write(c.ROOT/"corroborated.json",dict(rows=logs,summary=summary))
    print(summary)


if __name__=="__main__":
    main()
