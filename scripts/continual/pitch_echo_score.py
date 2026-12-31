"""CL2026. Separate conventional rise, moving-face criterion and reported carry."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pitch_echo_panel as paired
from .pitch_echo_panel import probe,policy,live,delivery,ROOT

OUT=ROOT/"summary.json"


def changes(power,base):
    return dict(gained=[np.flatnonzero((power>=k)&(base<k)).tolist() for k in (1,2,3,4)],
                lost=[np.flatnonzero((power<k)&(base>=k)).tolist() for k in (1,2,3,4)])


def totals(power,strict):
    return dict(n=len(power),returns=int(power.sum()),peak=int(power.max()),strict=int(strict.sum()),
        reaches=[int((power>=k).sum()) for k in (1,2,3,4,8)],
        strict_reaches=[int((strict>=k).sum()) for k in (1,2,3,4,8)])


def simplified(d,files):
    files.add(d/"probe.npz")
    cpu=0.
    for m in ("memory","static"):
        p=d/(m+".npz")
        files.add(p)
        with np.load(p) as z:
            assert len(z["metrics"])==120
            cpu+=float(z["cpu"])
    scores={}
    with np.load(d/"probe.npz",allow_pickle=False) as z:
        for name in ("stock","memory","erase","static"):
            v=z[name]
            power,strict=v[:,-2:].T
            scores[name]=dict(**totals(power,strict),groups={str(int(j)):totals(power[z["group"]==j],
                 strict[z["group"]==j]) for j in np.unique(z["group"])},
                 versus=changes(power,z["stock"][:,-2]),
                 issued=v[:,6:10].mean(0).tolist(),measured=v[:,10:14].mean(0).tolist(),
                 training_gap_total=int(v[:,3].sum()),grade_different=int((power!=v[:,1]).sum()))
        cpu+=float(z["cpu"])
    return dict(results=scores,cpu=cpu)


def responsive(r):
    groups=r["groups"]
    scores={}
    for name in paired.ROLES:
        rows=[q for g in groups for q in g["history"][name]]
        power=np.array([v["power"] for v in rows])
        strict=np.array([v["strict"] for v in rows])
        if name=="stock":
            stock=power
        scores[name]=dict(**totals(power,strict),active=sum(v["active"] for v in rows),
            visits=power.reshape(-1,4).sum(0).tolist(),
            updated=sum(v["before"]!=v["after"] for v in rows),
            versus=changes(power,stock),issued=np.mean([v["issued"] for v in rows],0).tolist(),
            measured=np.mean([v["measured"] for v in rows],0).tolist(),
            picks=power.reshape(-1,4).tolist(),coast=float(np.mean([v["coast"] for v in rows])),
            groups={g:totals(power[ix],strict[ix]) for g in sorted(set(x["label"] for x in groups))
                    if len(ix:=np.array([x["label"]==g for x in groups]).repeat(4))})
    return scores


def run():
    start=process_time()
    data=delivery.read(paired.PATH)
    files={Path(__file__),*map(Path,data["pins"]),paired.PATH,probe.fit.PLAN,ROOT/"SEPARATION.md",
        Path(probe.fit.search.__file__),Path(probe.fit.work.records.__file__),
        ROOT/"vertical"/"pitch_echo_fit.py",ROOT/"vertical"/"pitch_echo_probe.py",
        live.records.ROOT/"pilot.json.gz",live.records.ROOT/"practice.json.gz",
        live.records.bank.PILOT,live.records.bank.PRACTICE,live.s.c.CPP,
        live.s.c.CPP.with_name("fast_impact.cpp"),live.s.c.CPP.with_name("sliding_impact.inc")}
    before=simplified(ROOT/"vertical",files)
    correction=simplified(ROOT,files)
    study=responsive(data)
    print([(k,v["returns"],v["reaches"]) for k,v in study.items()])
    cost=before["cpu"]+correction["cpu"]+data["cpu"]+process_time()-start
    with OUT.open("x") as f:
        json.dump(dict(pilot=before,corrected=correction,paired=study,pins=delivery.pins(files),
                  cpu=cost),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
