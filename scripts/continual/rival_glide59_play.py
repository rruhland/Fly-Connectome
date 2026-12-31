"""Adjacent checks for a velocity-preserving joint readout."""
from pathlib import Path
import sys
import json

import numpy as np

from . import rival_glide59 as model, rival_transit53_play as previous
from . import rival_window_blend as acquisition

from .rival_transit53_play import match, reference, pilot, latent, stop

ROOT=Path("artifacts/cl2059_rival_glide")
PLAN=ROOT/"PROTOCOL.md"
ROLES=("warm","frozen","cold","outer","full")


def evaluate(court,case,body,params,library,strike,estimates):
    cut,p,t,m=case
    f,ref,z,_=params
    b=m["trial"]
    decode=lambda a:reference.proposal(library,a,ref,b["original"],b["bridge"])
    old=latent.issue(np.zeros(11),z,ref,f,court.limits)
    np.testing.assert_array_equal(model.read(decode,None,court.limits,b,ref,f)[1],old)
    answers={"base":old}
    for key in ROLES:
        name="warm" if key in ("outer","full") else key
        g=np.asarray(estimates[name])
        answers[key]=model.create(decode,None if key=="outer" else strike,
                 court.limits,b,ref,f,g,key=="full")
    for key in ("frozen","cold","full"):
        np.testing.assert_array_equal(answers[key][:4],answers["warm"][:4])
    tasks={"original":reference.actor(court,body,case,params,np.zeros(11))}
    known={}
    by={}
    for key,v in answers.items():
        factory=stop.Support if key=="base" else model.Floor
        ident=(factory,v.tobytes())
        if ident not in known:
            tasks[key]=pilot.Task(body,court.limits,p["obs"][t-1][2],"rim",v,46,factory)
            known[ident]=key
        by[key]=known[ident]
    y=court.run(cut,tasks)
    assert reference.check(y.pop("original"),case)
    _,n=pilot.tape(p,t,m)
    pilot.shadow.measure(court,cut,{k:y[k] for k in ("base","warm")},n)
    for k,v in y.items():
        if k not in ("base","warm"):
            del v["q"],v["tape"]
    return dict(index=reference.index(m),n=n,roles=by,results=y)


def run(panel):
    path=previous.ROOT/"reading.json"
    files={path,PLAN,Path(__file__),*[Path(m.__file__) for m in (
           model,reference,match,pilot,pilot.shadow,latent,stop,previous)]}
    d=json.loads(path.read_bytes())
    assert match.pins(d["pins"])==d["pins"]
    _,(_,_,library,locked)=reference.stock.pressure.load(panel)
    files.update(map(Path,locked))
    strike=acquisition.prepare(library[1],files)
    rows=[]
    with match.native(files) as court:
        for (case,body,params),sample in zip(reference.inputs(panel,files),
                                           d["groups"][panel]["rows"],strict=True):
            assert sample["index"]==reference.index(case[-1])
            np.testing.assert_array_equal(sample["predictions"]["prior"],params[0])
            row=evaluate(court,case,body,params,library,strike,sample["predictions"])
            assert row["results"]["base"]["grades"][0]["win"]==sample["legal"]
            rows.append(row)
            print(panel,len(rows),row["index"]," ".join("".join("W" if g["win"] else
                        "+" if g["hit"] else "-" for g in row["results"][k]["grades"])
                        for k in row["roles"].values()),
                        round(row["results"]["warm"]["clearance"]["minimum"]*1000,2),
                        round(match.env.cpu(),1),flush=True)
        match.store(ROOT/f"motion-{panel}.json.gz",files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    run(sys.argv[1])
