"""CL2053. Replay only earlier information, then examine the resulting joint motion."""
import sys
from pathlib import Path
import json
import numpy as np
from . import rival_transit53_read as source, rival_clear47 as stop
from .rival_transit53_read import match, revision, ROOT
from .rival_clear47_play import reference, pilot, latent

ROLES=("warm","frozen","cold","unit","phase","full")
MOTION=ROOT/"MOTION.md"


def taper(f,g):
    w=np.clip((60*abs(g[2]-f[2])-.70)/1.20,0.,1.)
    return w*w*(3.-2.*w)


def change(f,g,role):
    if role not in ROLES or not np.isfinite(g).all():
        raise ValueError("invalid forecast")
    if f[0]*g[0]<=0 or not (.06<abs(g[0])<.49 and .76<g[1]<1.19 and .23<g[2]<.61):
        return f
    if role in ("full","unit"):
        return g
    w=taper(f,g)
    d=g-f
    if role=="phase":
        d=d*np.array([0.,0.,1.,0.,1.,0.])
    return f+w*d


def play(court,case,params,body,library,sample):
    cut,p,t,m=case
    f,ref,z,_=params
    models=(library[0],library[1:])
    trial=m["trial"]
    rate=latent.issue(np.zeros(11),z,ref,f,court.limits)
    answers={"base":rate}
    for role in ROLES:
        key="warm" if role in ("phase","full") else role
        g=change(f,np.asarray(sample["predictions"][key]),role)
        y=revision.answer(f,g,models,court.limits,trial,rate)
        np.testing.assert_array_equal(y[:4],rate[:4])
        answers[role]=y
    actions={"stock":reference.actor(court,body,case,params,np.zeros(11))}
    group={}
    for key,y in answers.items():
        if y.tobytes() not in group:
            actions[key]=pilot.Task(body,court.limits,p["obs"][t-1][2],"rim",y,46,stop.Support)
            group[y.tobytes()]=key
    y=court.run(cut,actions)
    control=y.pop("stock")
    assert reference.check(control,case)
    assert control["grades"][0]["win"]==sample["legal"]
    assert np.array_equal(y["base"]["grades"][0]["win"],sample["legal"])
    _,n=pilot.tape(p,t,m)
    if "warm" in y:
        pair={r:y[r] for r in ("base","warm")}
        pilot.shadow.measure(court,cut,pair,n)
    scored={k:group[u.tobytes()] for k,u in answers.items()}
    for key,r in y.items():
        if "clearance" not in r:
            del r["q"],r["tape"]
            if "ref" in r:
                del r["ref"]
    return dict(index=sample["index"],n=n,roles=scored,results=y)


def run(panel):
    path=ROOT/"reading.json"
    files={path,MOTION,Path(__file__),*[Path(a.__file__) for a in (
            source,reference,pilot,pilot.shadow,revision,latent,stop)]}
    data=json.loads(path.read_bytes())
    assert data["total"]["passes"] and match.pins(data["pins"])==data["pins"]
    _,(_,_,library,locked)=reference.stock.pressure.load(panel)
    files.update(map(Path,locked))
    rows=[]
    with match.native(files) as court:
        for (case,body,params),sample in zip(reference.inputs(panel,files),
                                           data["groups"][panel]["rows"],strict=True):
            assert sample["index"]==reference.index(case[-1])
            np.testing.assert_array_equal(sample["predictions"]["prior"],params[0])
            y=play(court,case,params,body,library,sample)
            rows.append(y)
            print(panel,len(rows),y["index"]," ".join("".join("W" if g["win"] else
                        "+" if g["hit"] else "-" for g in y["results"][k]["grades"])
                        for k in y["roles"].values()),round(match.env.cpu(),1),flush=True)
        match.store(ROOT/f"motion-{panel}.json.gz",files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    run(sys.argv[1])
