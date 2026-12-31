"""CL2000. Separate physical checks, common-cue effects and complete online games."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from . import rival_pressure_games as study, rival_clearance_score as shadow
from . import rival_settle_score as settle
from .rival_settle_score import scoring,score,pins,cpu,earlier
from .rival_pressure_games import ROOT,PANELS,job,proof

OUT=ROOT/"summary.json"


def hanging(g):
    return bool(g["win"] and g["exit"][3]<2.70 and g["exit"][4]>3.60)


def local(path,files):
    d=json.loads(gzip.decompress(path.read_bytes()))
    assert all(earlier.digest(k)==v for k,v in d["pins"].items())
    files.update([path,*map(Path,d["pins"])])
    R=d["rows"]
    out={}
    for method in R[0]["result"]:
        r=[x["result"][method] for x in R]
        b=[x["result"]["stock"]["grades"][0] for x in R]
        a=[x["grades"][0] for x in r]
        def jerk(key):
            # Matched valid prefix up to the shorter of the two traces.
            e=[np.diff(np.array(y[key][:min(len(y[key]),len(z["result"]["stock"][key]))]),
                       n=(3 if key=="q" else 2),axis=0) for y,z in zip(r,R,strict=True)]
            scale=1. if key=="q" else 4.16/.8/60.
            return float(np.sqrt(np.mean(np.vstack(e)**2))*60**3*scale)
        out[method]=dict(legal=sum(y["win"] for y in a),hit=sum(y["hit"] for y in a),
            stable=sum(all(g["win"] for g in y["grades"]) for y in r),
            dropped=[u["index"] for u,x,y in zip(R,b,a,strict=True) if x["win"] and not y["win"]],
            saved=[u["index"] for u,x,y in zip(R,b,a,strict=True) if y["win"] and not x["win"]],
            hanging=sum(map(hanging,a)),measured_jerk=jerk("q"),proposed_jerk=jerk("tape"))
        z=out[method]
        z["passes"]=bool(z["legal"]>=out["stock"]["legal"]-1 and
                          3*z["hanging"]<=2*out["stock"]["hanging"])
    return dict(controls=out,cpu=d["cpu"],n=len(R),checks=d["checks"])


def following(game,change):
    p,k=change["point"],change["leg"]
    delivered=game["points"][p]["placements"]["delivered"]
    return (None if k+1==len(delivered) else bool(delivered[k+1]["near_landed"]))


def effect(games,other):
    d=settle.effect(games,other)
    summary=dict(both=0,missing=0,wins=0,lost=0,kept=0,neither=0)
    for r in d["rows"]:
        c=r["change"]
        if not c:
            continue
        i=r["i"]
        pair=(games[i],other[i])
        state=[next((x for x in score.records(g) if x["point"]==c["point"]
                                      and x["leg"]==c["leg"]),None) for g in pair]
        assert not c["early"]
        c["strokes"]=[x["branch"] if x else None for x in state]
        c["branch"]="after cue"
        offset=sum(len(p["obs"]) for p in pair[0]["points"][:c["point"]])
        c["delay"]=offset+c["t"]-state[0]["tick"] if state[0] else None
        active=next((t for t in pair[0]["trials"] if t.get("cue")==state[0]["tick"]),{}) if state[0] else {}
        c["pressure"]=active.get("pressure",0.)
        if c["paired"] and all(x["legal"] for x in state):
            summary["both"]+=1
            a,b=c["next"]=[following(g,c) for g in pair]
            summary["missing" if None in (a,b) else "kept" if a and b else "wins" if a
                    else "lost" if b else "neither"]+=1
    d["follow"]=summary
    # The older generic comparison names every after-cue change optical.
    d["after_cue"]=d.pop("optical")
    return d


def permit(player,old,delta):
    return (delta["trim"]>0 and player["above_two"]>=old["above_two"]
            and player["median"]>=old["median"])


def run():
    sys.setrecursionlimit(7700)
    t=cpu()
    from . import intercept_games as native
    files={Path(__file__),*[Path(m.__file__) for m in (settle,scoring,score,score.stats,
           score.stats.audit,score.stats.audit.audit,score.stats.audit.timing,score.calibrate,
           proof,proof.witness,proof.witness.check,score.audit,native,shadow)]}
    results={}
    for panel in PANELS:
        pilot={k:local(ROOT/(k+"-"+panel+".json.gz"),files) for k in ("local","aim")}
        with study.application(panel) as (deck,practice,m,locked),native.context():
            files.update(map(Path,locked))
            games,cost=scoring.collect(panel,deck,practice,m,locked,files)
            with job.guard.supported():
                row=scoring.summary(games)
        old=ROOT.parent/("cl1987_rival_settle" if panel=="earlier" else "cl1993_rival_confirm")
        paths=[old/f"settle-{i}.json.gz" for i in range(24)]
        files.update([*paths,old/"summary.json"])
        other=[job.read(p)["game"] for p in paths]
        baseline=json.loads((old/"summary.json").read_bytes())["data"]
        if panel=="next":
            baseline=baseline["settle"]
        delta=effect(games,other)
        clear,_=shadow.checked(ROOT/f"clearance-{panel}.json",24,files)
        orig,_=shadow.checked(shadow.ROOT/("earlier.json" if panel=="earlier" else "settle.json"),24,files)
        assert clear["native"]["scores"]==row["scores"] and orig["native"]["scores"]==baseline["scores"]
        changed=[t for g in games for t in g["trials"] if t.get("pressure",0.)]
        results[panel]=dict(matched=pilot,data=row,cost=cost,paired=delta,clearance=clear,
             prior=orig["native"],prior_clear=orig["before_first"],positive_weight=len(changed),
             passes=permit(row,baseline,delta))
        print(panel,row["scores"],row["median"],row["branches"],clear["games_affected"],
              {k:v for k,v in delta.items() if k!="rows"},flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=results,advance=all(m["passes"] for m in results.values()),
                       cpu=cpu()-t,pins=pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
