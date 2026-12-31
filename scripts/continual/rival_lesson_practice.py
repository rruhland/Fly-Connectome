"""CL2033. Native substitutions around a guarded, pressure-adjusted motor."""
from pathlib import Path
import sys
import numpy as np

from . import rival_guarded as stock, rival_symmetry_match as match
from . import rival_pressure_live as aim, rival_lattice as latent
from . import rival_floor_live as guarded, rival_floor_pilot as pilot

ROOT=Path("artifacts/cl2033_rival_lesson")
PLAN=ROOT/"PROTOCOL.md"


def proposal(a,f,ref,original,bridge):
    models,practice,mode=a
    assert mode=="learned"
    z=aim.origin(models.wide,f,ref,models.normal,original,bridge)
    w=practice.weight(f)
    return latent.transform(f,z,practice.direction*w),w


def inputs(name,files):
    study=stock
    if name=="carry":
        from . import rival_fresh as study
    with study.court(name) as (_,_,parameters,pins):
        files.update({*map(Path,pins),PLAN,Path(__file__),*[Path(x.__file__) for x in
             (match,aim,latent,guarded,guarded.hold,guarded.hold.first,pilot,stock.proof,study)]})
        if name=="carry":
            parameters=parameters[0]
        for (_,_,cut),point,t,m,obs in stock.proof.cases(name,files):
            b=m["trial"]
            if not b or not aim.candidate(b.get("branch"),b.get("trigger")):
                continue
            f=np.array(m["r"]["choice"]["f"])
            ref=np.array(obs["ref"][:5])
            np.testing.assert_allclose(ref,b["ref"],atol=1.e-9,rtol=0.)
            code,w=proposal(parameters[0],f,ref,b["original"],b["bridge"])
            np.testing.assert_allclose(w,b["pressure"])
            yield (cut,point,t,m),parameters[1],(f,ref,code,w)


def actor(court,body,case,params,d):
    _,p,t,_=case
    f,ref,code,_=params
    tape=latent.issue(d,code,ref,f,court.limits)
    return pilot.Task(body,court.limits,p["obs"][t-1][2],"rim",tape,46,guarded.hold.controller)


def check(y,case):
    _,p,t,m=case
    event=p["placements"]["delivered"][m["j"]]
    g=y["grades"][0]
    n=min(match.check_start(p,m,t),len(y["q"]))
    np.testing.assert_allclose(y["tape"][:n],np.array(p["actions"][t:t+n])[:,:5],
                               atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(y["q"][:n],np.array([a[2][:5] for a in p["obs"][t:t+n]]),
                               atol=1.e-7,rtol=0.)
    return (g["win"],g["hit"])==(bool(event["near_landed"]),bool(event["near_contact"]))


def index(m):
    return [m["i"],m["p"],m["j"]]


def fit(panel,limit=None):
    if panel not in ("earlier","next"):
        raise ValueError(panel)
    files=set()
    rng=np.random.default_rng(203300+(panel=="next"))
    data=[]
    with match.native(files) as court:
        for case,body,params in inputs(panel,files):
            cut,p,t,m=case
            f,ref,code,w=params
            fields=latent.fields(rng)
            y=court.run(cut,{k:actor(court,body,case,params,d) for k,d in enumerate(fields)},(0.,))
            ok=check(y[0],case)
            label=[r["grades"][0] for r in y.values()]
            p0=p["placements"]["delivered"][m["j"]]
            data.append(dict(index=index(m),f=f.tolist(),ref=ref.tolist(),z=code.tolist(),w=w,
                             q=p["obs"][t][2],dq=(np.array(p["obs"][t][2])-p["obs"][t-1][2]).tolist(),
                             offsets=fields.tolist(),grades=label,match=ok,native=bool(p0["near_landed"])))
            print(panel,len(data),index(m),int(ok),int(label[0]["win"]),sum(int(a["win"]) for a in label),
                  round(match.env.cpu(),2),flush=True)
            if limit and len(data)>=limit:
                return
        match.store(ROOT/f"fit-{panel}.json.gz",files,rows=data,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7600)
    fit(sys.argv[1],*(int(k) for k in sys.argv[2:]))
