"""CL1997. Distinguish physical and timing constraints on a finite transient."""
import gzip
import json
import sys
from pathlib import Path
from time import process_time
import numpy as np
from . import weak_room as search

from .weak_room import c, prior, ROOT, SEED

LEVELS=("earlier","centered","taller","firmer","faster","pair")
PLAN=ROOT/"CONTRAST.md"


def scenario(name,p,flags,row):
    if name not in LEVELS:
        raise ValueError(name)
    p=p.copy()
    base=dict(row)
    if name=="earlier" and base["active"]:
        base["start"]-=1
    if name=="centered":
        p=c.stationary(p,(0.,0.,p[117]),(0.,0.,p[120]),(0.,0.,0.),tilt=0.)
    if name=="taller":
        p[117]+=.040
    if name in ("firmer","pair"):
        p[109],p[142],p[143]=prior.audit.law_at(flags["law"],.63)
    if name in ("faster","pair"):
        # Change the time scale of the step response only, holding the
        # measured steady gain and the oscillation component constant.
        revisions=p[144:].reshape(2,3,8)
        for response in (p[31:58].reshape(3,9),revisions[0],revisions[1]):
            last=np.zeros(3) if response.shape[-1]==8 else response[:,-1]
            for i,x in enumerate(response):
                x[:]=np.interp(np.arange(len(x))*1.25,np.arange(len(x)),x,right=last[i])
    return p,base


def run(name):
    t=process_time()
    files={Path(__file__),PLAN}
    output=ROOT/f"probe-{name}.json.gz"
    data=[]
    for i,flags,p,row in search.profiles(files):
        path=ROOT/f"reach-{i}.json.gz"
        files.add(path)
        ref=json.loads(gzip.decompress(path.read_bytes()))
        assert ref["i"]==i
        env,base=scenario(name,p,flags,row)
        start,end=base["start"],base["end"]
        old=search.audit(env,start,end,row["command"])
        fixed=search.audit(env,start,end,ref["teacher"]["command"])
        choices=[old]
        if base["active"]:
            more,_=search.candidates(env,base,SEED+i,60,36)
            choices+=more
        candidate=max(choices,key=search.choose)
        shifts=search.sweep(env,start,end,candidate["command"])
        data.append(dict(i=i,flags=flags,curve=old,prior=fixed,refit=candidate,shift=shifts))
        print(i,name,old["power"],fixed["power"],candidate["power"],
              min(r["power"] for r in shifts),round(process_time()-t,2),flush=True)
    pins={str(p.resolve().relative_to(Path.cwd())):search.sha256(p.read_bytes()).hexdigest() for p in files}
    out=dict(role=name,rows=data,pins=pins,cpu=process_time()-t)
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    for key in sys.argv[1:] or LEVELS:
        run(key)
