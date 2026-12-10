"""Compare center, neighboring, and equal-budget unrelated real motor practice."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import tt583_neighboring_arrivals as course
from .tt4_transfer_trial import _read, _write, _hash


def public_state(cut):
    q=np.asarray(cut["q"])[:5]
    return np.r_[cut["x"],q,np.asarray(cut["ref"])[:5]-q,np.asarray(cut["q"])[:5]-np.asarray(cut["prev"])[:5]]


def observed(case,variant=None,family=None):
    paths=[course.expanded.dest(case,k) if variant is None else course.trial_path(family,variant,k) for k in course.MODES]
    if not all(p.exists() for p in paths):
        if variant is not None and any((course.ROOT/f"{why}-{family:02d}-{variant}.json").exists()
                                       for why in ("no-cue","unoffered")):
            return None
        raise ValueError(f"Missing physically preassigned trial: {paths}")
    blocks=[_read(p) for p in paths]
    if not all(b["scorable"] for b in blocks):
        return None
    if len({b["target"]["incoming"] for b in blocks})!=1 or len({b["cut"]["prefix"] for b in blocks})!=1:
        raise ValueError("Options were not physically compared at same receive")
    base=blocks[0]["target"]
    values=[]
    for b in blocks:
        target=b["target"]
        gain=float(target["legal"])-float(base["legal"])
        if base["legal"] and target["legal"] and base["powered"] and target["powered"]:
            if base["next_legal"] is not None and target["next_legal"] is not None:
                gain=.35*(float(target["next_legal"])-float(base["next_legal"]))
        values.append(gain)
    return dict(id=case["id"],x=public_state(blocks[0]["cut"]),y=np.array(values),actual=[b["target"] for b in blocks],
                bounce=(blocks[0].get("actual_bounce") or
                        blocks[0]["placements"]["delivered"][case["leg"]]["near_bounce"]["location"]),
                variant=variant)


def decide(rows,x,scale):
    # Each independent parent receives a single vote. Additional reached optical
    # states within one family specify how that parent's measured advice changes.
    # The sensor vector determines distances; evaluation never supplies a family ID.
    grouped=defaultdict(list)
    for r in rows:
        ds=np.mean(((r["x"]-x)/scale)**2)
        grouped[r["id"]].append((ds,r["y"]))
    groups=[]
    for group in grouped.values():
        closest=sorted(group,key=lambda a:a[0])[:2]
        wt=np.array([(.012+d)**-1.5 for d,_ in closest])
        score=np.average([a for _,a in closest],axis=0,weights=wt)
        groups.append((closest[0][0],score))
    nearest=sorted(groups,key=lambda a:a[0])[:3]
    if nearest[0][0]>1.8**2:
        return 0
    weights=[(.012+d)**-1.5 for d,_ in nearest]
    value=np.average([a for _,a in nearest],axis=0,weights=weights)
    best=int(np.argmax(value))
    return best if value[best]>.08 else 0


def report():
    p=course.check()
    center=[observed(c) for c in p["families"]]
    fit_near=[observed(c,v["label"],i) for i,c in enumerate(p["families"]) for v in c["variants"] if v["label"].startswith("fit_")]
    other=[observed(c) for c in p["other_practice"]]
    train={k:[r for r in v if r is not None] for k,v in {
        "center":center, "neighbor":center+fit_near, "unrelated_practice":center+other}.items()}
    features=np.array([r["x"] for r in train["center"]+other if r is not None])
    scale=np.maximum(np.quantile(features,.75,axis=0)-np.quantile(features,.25,axis=0),
                     np.r_[[.06,.06,.06,.25,.25,.25],np.full(5,.04),np.full(5,.025),np.full(5,.01)])
    detail=[];summary={}
    for split,cases in (("new_neighbor",[(i,c,v["label"]) for i,c in enumerate(p["families"]) for v in c["variants"] if v["label"].startswith("test_")]),
                        ("independent_family",[(None,c,None) for c in p["unrelated"]])):
        totals=defaultdict(Counter)
        for i,c,v in cases:
            r=observed(c,v,i)
            if r is None:
                detail.append(dict(split=split,parent=c["id"],variant=v,scorable=False))
                continue
            decisions={"stock":0,**{k:decide(rows,r["x"],scale) for k,rows in train.items()}}
            output={}
            for name,j in decisions.items():
                a=r["actual"][j];base=r["actual"][0];counts=totals[name]
                counts.update(dict(scored=1,paid=int(a["legal"]),answered=int(a["powered"]),
                                   saved=int(a["legal"] and not base["legal"]),spoiled=int(base["legal"] and not a["legal"]),
                                   following=int(a["next_legal"] is True),altered=int(bool(j))))
                output[name]=dict(mode=course.MODES[j],outcome=a)
            detail.append(dict(split=split,parent=c["id"],variant=v,scorable=True,decisions=output,
                bounce=r["bounce"],baseline_arrival=r["actual"][0]["incoming"],
                center_bounce=center[i]["bounce"] if i is not None else None))
        summary[split]=dict(assigned=len(cases),roles={k:dict(z) for k,z in totals.items()})
    _write(course.ROOT/"local-memory-results.json",dict(protocol=_hash(course.PLAN),method=_hash(Path(__file__)),
           training_rows={k:len(v) for k,v in train.items()},scale=scale.tolist(),detail=detail,summary=summary))
    print(summary)


if __name__=="__main__":
    report()
