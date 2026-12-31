"""CL2053. Count displaced skill alongside the new awards."""
from pathlib import Path
from time import process_time
import json
import gzip

import numpy as np

from . import rival_transit53_play as play
from .rival_transit53_play import match, ROOT


def quality(q):
    speed=np.diff(q,axis=0)*60.
    rms=float(np.sqrt(np.mean(speed**2)))
    return [rms,float(np.sqrt(np.mean(np.diff(speed,2,axis=0)**2))*3600/rms)]


def score(rows,uncovered):
    outcome={}
    nominal=np.array([r["results"]["base"]["grades"][0]["win"] for r in rows])
    for role in ["base",*play.ROLES]:
        values=[r["results"][r["roles"][role]] for r in rows]
        wins=np.array([[g["win"] for g in u["grades"]] for u in values])
        def ids(mask):
            return [r["index"] for r,t in zip(rows,mask,strict=True) if t]
        gains=ids(wins[:,0]&~nominal)
        outcome[role]=dict(each=wins.sum(0).tolist(),stable=int(wins.all(1).sum()),
                    saved=gains,lost=ids(~wins[:,0]&nominal),
                    new=[a for a in gains if a in uncovered])
    changed=[]
    for r in rows:
        if r["roles"]["warm"]=="base":
            continue
        a,b=[r["results"][k] for k in ("base","warm")]
        va,vb=(t["clearance"] for t in (a,b))
        n=min(r["n"],len(a["q"]),len(b["q"]))
        np.testing.assert_array_equal(a["tape"][:4],b["tape"][:4])
        assert max(abs(np.ravel(b["tape"])))<=.80000001
        assert all(not v["truncated"] or not r["results"][role]["grades"][0]["win"]
                   for v,role in zip((va,vb),("base","warm")))
        changed.append(dict(index=r["index"],stopped=[v["truncated"] for v in (va,vb)],speed_jerk=[quality(v["q"][:n]) for v in (a,b)],
                            millimeters=[va["minimum"]*1000,vb["minimum"]*1000],
                            negative=[va["negative"],vb["negative"]],samples=[va["samples"],vb["samples"]]))
    return dict(scores=outcome,changed=changed,average=np.mean([r["speed_jerk"] for r in changed],axis=0).tolist())


def main():
    t=process_time()
    prior=ROOT.parent/"cl2051_rival_drive/summary.json"
    history=ROOT/"reading.json"
    files={Path(__file__),prior,history}
    cases=json.loads(prior.read_bytes())["rows"]
    old=json.loads(history.read_bytes())
    cpu=old["cpu"]
    by={}
    for panel in ("earlier","next"):
        blocked=[r["index"] for r in cases if r["panel"]==panel and not r["prior"]]
        path=ROOT/f"motion-{panel}.json.gz"
        files.add(path)
        data=json.loads(gzip.decompress(path.read_bytes()))
        assert match.pins(data["pins"])==data["pins"]
        cpu+=data["cpu"]
        result=by[panel]=score(data["rows"],blocked)
        print(panel,len(result["changed"]),result["average"],result["scores"]["warm"],flush=True)
    report={}
    for role in ["base",*play.ROLES]:
        groups=[r["scores"][role] for r in by.values()]
        report[role]=dict(each=np.sum([r["each"] for r in groups],axis=0).tolist(),
                          stable=sum(r["stable"] for r in groups),
                          new=sum(len(r["new"]) for r in groups),
                          gains=sum(len(r["saved"]) for r in groups),
                          lost=sum(len(r["lost"]) for r in groups))
    a,b=report["warm"],report["base"]
    rule=dict(new=a["new"]>=2,no_displacement=a["lost"]==0,
              legal=a["each"][0]>b["each"][0],
              all_heights=all(k>=v for k,v in zip(a["each"],b["each"])),
              stable=a["stable"]>=b["stable"],
              clear=not any(r["negative"][1] for group in by.values() for r in group["changed"]))
    out=dict(by=by,combined=report,checks=rule,eligible=all(rule.values()),
             pins=match.pins(files),cpu=cpu+process_time()-t)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print(report,rule,out["cpu"])


if __name__=="__main__":
    main()
