"""Replay the simpler no-center comparison with an independent sampled geometry check."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from . import rival_glide59_play as job
from .rival_glide59_play import model,match,reference,stop,pilot,latent,ROOT


def outer(court,case,body,params,library,estimates):
    cut,p,t,m=case
    f,ref,z,_=params
    b=m["trial"]
    decode=lambda a:reference.proposal(library,a,ref,b["original"],b["bridge"])
    stock=latent.issue(np.zeros(11),z,ref,f,court.limits)
    def task(v,factory):
        return pilot.Task(body,court.limits,p["obs"][t-1][2],"rim",v,46,factory)
    tasks={"base":task(stock,stop.Support)}
    for name in ("warm","frozen","cold"):
        g=np.array(estimates[name])
        v=model.create(decode,None,court.limits,b,ref,f,g)
        np.testing.assert_array_equal(v[:4],stock[:4])
        tasks[name]=task(v,model.Floor)
    y=court.run(cut,tasks)
    _,n=pilot.tape(p,t,m)
    pilot.shadow.measure(court,cut,{k:y[k] for k in ("base","warm")},n)
    return dict(index=reference.index(m),n=n,results=y)


def run(panel):
    old=ROOT/f"motion-{panel}.json.gz"
    data=json.loads(gzip.decompress(old.read_bytes()))
    assert match.pins(data["pins"])==data["pins"]
    source=job.previous.ROOT/"reading.json"
    files={source,old,Path(__file__),Path(job.__file__),ROOT/"AUDIT.md",Path(model.__file__),
           Path(pilot.shadow.__file__),Path(reference.__file__)}
    samples=json.loads(source.read_bytes())["groups"][panel]["rows"]
    _,(_,_,library,locked)=reference.stock.pressure.load(panel)
    files.update(map(Path,locked))
    rows=[]
    with match.native(files) as court:
        for (case,body,params),sample,prior in zip(reference.inputs(panel,files),
                                                 samples,data["rows"],strict=True):
            assert sample["index"]==reference.index(case[-1])==prior["index"]
            row=outer(court,case,body,params,library,sample["predictions"])
            a=prior["results"]
            b=row["results"]
            assert b["base"]==a["base"]
            assert b["warm"]["grades"]==a[prior["roles"]["outer"]]["grades"]
            rows.append(row)
            print(panel,len(rows),row["index"],b["warm"]["clearance"]["minimum"],
                  round(match.env.cpu(),1),flush=True)
        match.store(ROOT/f"audit-{panel}.json.gz",files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    run(sys.argv[1])
