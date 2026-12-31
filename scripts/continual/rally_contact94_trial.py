"""CL2094. Whole archived writes and changed continuations at played optical cues."""
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np

from . import rally_contact94_live as live,rally_contact94_archive as archive
from .rally_contact94_archive import model,streams,history,ROOT,save,checked,DEV,TRANSFER
from . import rally_contact94_audit as audit

PLAN = ROOT/"SHIFT.md"
DEVELOP = ROOT/"develop.json.gz"
STUDY = dict(small=.012,large=.026,small_fixed=.012,large_fixed=.026)


def preparation(files,panels):
    files.update([PLAN,Path(__file__),Path(live.__file__),Path(audit.__file__)])
    checked(audit.AUDIT,files)
    body = archive.ingredients(files)
    bank = model.Map()
    for panel in panels:
        for _,public,*_ in streams(panel,files):
            live.learn(bank,body,public)
    return body,bank


def prefix(actor,public,tape):
    """The actuation prefix is physically identical up to the first correction."""
    out = tape.copy()
    for k,u in enumerate(tape):
        sensed = actor.info is None and k<len(public["x"])
        if actor.info is None and not sensed:
            break
        x,q,ref = ((public[a][k] for a in ("x","q","ref")) if sensed else (None,None,None))
        out[k] = actor.step(x,q,ref,u)
    return out


def evaluate(court,match,geometry,sample,actors):
    meta,p,state,tape,obs = sample
    unique = {"archive":tape}
    names = {"archive":"archive"}
    details = {}
    for name,actor in actors.items():
        v = prefix(actor,p,tape)
        details[name] = actor.info
        alias = next((k for k,u in unique.items() if np.array_equal(u,v)),None)
        names[name] = name if alias is None else alias
        if alias is None:
            unique[name] = v
    runs = court.run(state,{k:match.env.fixed(u) for k,u in unique.items()},heights=(0.,-1.,1.))
    base = runs["archive"]
    g = base["grades"][0]
    assert (g["hit"],g["win"])==(meta["hit"],meta["won"]),meta["index"]
    n = min(len(base["q"]),len(obs))
    np.testing.assert_allclose(base["q"][:n],[o[2] for o in obs[:n]],atol=1.e-7,rtol=0.)
    for name,actor in actors.items():
        if actor.info is None:
            assert names[name]=="archive"
            continue
        result = runs[names[name]]
        m = actor.info["at"]
        np.testing.assert_array_equal(result["tape"][:m],tape[:m])
        np.testing.assert_allclose(result["q"][:m+1],p["q"][:min(len(result["q"]),m+1)],
                                   atol=1.e-7,rtol=0.)
    geometry.measure(court,state,runs,46)
    return dict(**meta,matched=n,issued=details,roles=names,results=runs)


def run(panels,training,roles,dest,build=live.Stroke,extra=()):
    from . import rival_symmetry_match as match,rival_floor_shadow as geometry
    files = {Path(geometry.__file__),*extra}
    body,prior = preparation(files,training)
    rows = []
    with match.native(files) as court:
        for panel in panels:
            memory = deepcopy(prior)
            for sample in streams(panel,files,cuts=True):
                f = sample[1]["f"]
                actors = {name:build(body,prior if name.endswith("_fixed") else memory,court.limits,f,amount)
                          for name,amount in roles.items()}
                r = evaluate(court,match,geometry,sample,actors)
                r["before"] = len(memory.keys)
                r["written"] = live.learn(memory,body,sample[1])
                rows.append(r)
                if len(rows)%20==0:
                    print(panel,len(rows),{k:(sum(
                        x["results"][x["roles"][k]]["grades"][0]["win"] for x in rows),
                        sum(x["results"][x["roles"][k]]["clearance"]["negative"]>0 for x in rows))
                        for k in r["roles"]},round(history.cpu(),2),flush=True)
        save(dest,files,rows=rows,checks=court.checks,limits=court.limits,
             roles=roles,training=training,panels=panels)
        print(len(rows),court.checks,round(history.cpu(),2),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    run(("next",),("earlier",),STUDY,DEVELOP)
