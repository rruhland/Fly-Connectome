"""Grade the entire actual later/opening delivery docket, including reach failures."""
from collections import Counter
import numpy as np
from . import tt350_pooled_high as s
from .tt4_transfer_trial import _hash, _read, _write


def grade(path,offer,requested):
    if not offer:
        return dict(delivered=False,bound=False,high=[],contact=False)
    paths=s.OP.atlas().scan(path) if len(path) else []
    sectors=[name for name in ("left","right","core","forward_low","high")
             if len(path) and s.OP.old.atlas().screen(path,name)]
    high=[p for p in paths if p["cell"][1]>=25]
    contact=offer["near_contact"] is not None
    return dict(delivered=True,bound=bool(paths or sectors or contact),high=high,contact=contact,
                sectors=sectors,cells=[p["cell"] for p in paths],committed=requested["selected_sector"],
                far_time=offer["far_contact"]["time"],far_commit=requested["commit_time_s"])


def run():
    plan=_read(s.PLAN)
    baseline={r["card"]["id"]:r["stock"] for r in _read(s.narrow.prior.TAPES)["pairs"]}
    groups={};sources={}
    for mode in ("openings","later"):
        rows=[]
        for c in plan["openings" if mode=="openings" else "cards"]:
            i=c["id"]
            for role in ("ordinary","pooled"):
                f=(s.ROOT/f"opening-{i}.json.gz") if mode=="openings" else (s.ROOT/f"later-{i}-{role}.json.gz")
                if mode=="openings" and role=="ordinary":
                    f=s.narrow.prior.TAPES
                    d=baseline[i]
                else:
                    d=_read(f)
                    if d["protocol"]!=_hash(s.PLAN):raise ValueError("Changed experimental source")
                    d=d.get("point",d)
                sources[str(f)]=_hash(f)
                if not d.get("eligible",True):
                    rows.append(dict(id=i,role=role,eligible=False)); continue
                leg=0 if mode=="openings" else 1
                req=next((r for r in d["placements"]["requested"] if r["leg"]==leg),None)
                o=next((r for r in d["placements"]["delivered"] if r["leg"]==leg),None)
                if mode=="openings":
                    receipt=s.narrow.prior.old.first_receipt(d)
                    if not receipt["eligible_legal_feed"]:
                        rows.append(dict(id=i,role=role,eligible=False));continue
                    poly=d["observations"][0].get("path",[])
                else:
                    poly=d["path"]
                row=grade(np.asarray(poly),o,req)
                if o and not row["far_commit"]<row["far_time"]:
                    raise ValueError("Late opponent commitment")
                rows.append(dict(id=i,role=role,eligible=True,**row))
        tallies={}
        for role in ("ordinary","pooled"):
            v=Counter()
            for row in rows:
                if row["role"]!=role:continue
                v["assigned"]+=1
                if not row["eligible"]:v["no_feed"]+=1;continue
                v["eligible_feed"]+=1
                if not row["delivered"]:v["far_failed_delivery"]+=1;continue
                v["legally_delivered"]+=1
                v["uncertified_flight"]+=not row["bound"]
                v["high_actual"]+=bool(row["high"])
            tallies[role]=dict(v)
        groups[mode]=dict(summary=tallies,rows=rows)
    body=dict(sources=sources,protocol=_hash(s.PLAN),groups=groups)
    _write(s.ROOT/"results.json",body)
    print({k:v["summary"] for k,v in groups.items()})


if __name__=="__main__":
    run()
