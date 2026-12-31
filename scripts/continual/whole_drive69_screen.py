"""Hold the trained motions fixed while varying signed response and launch."""
from pathlib import Path
from time import process_time
import json

import numpy as np
from . import whole_drive69_train as train
from .whole_drive69_train import bank, ROOT, source, screen

N=160
T=6
SEED=209605
MODELS={k:ROOT/(k+".npz") for k in train.ROLES}
OUT=ROOT/"screen.json"


def read():
    z={k:np.load(p,allow_pickle=False)["params"] for k,p in MODELS.items()}
    z["start"]=screen.read()["carry"]
    return z


def assess(r,trace):
    a=screen.stats(r)
    active=trace[...,0]>0.
    v=trace[...,12:15]
    use=(np.abs(v[active])>=34.).mean(axis=0).tolist()
    return dict(**a,limits=use,effort=float(r[...,5].mean()))


def compare(a,b):
    counts=[]
    for t in [1,2,3,4,8]:
        x=(a[...,1]>=t).astype(int)
        y=(b[...,1]>=t).astype(int)
        d=x-y
        counts.append(dict(gain=int((d>0).sum()),lost=int((d<0).sum()),net=int(d.sum()),
                           omit=int(d.sum()-max(0,d.sum(axis=1).max()))))
    return counts


def test(row,base):
    a=row["main"]["counts"]
    b=base["main"]["counts"]
    return bool((a[1]>=b[1]+2 or a[2]>=b[2]+2) and a[0]>=.95*b[0] and row["limits"][0]<base["limits"][0])


def run():
    t=process_time()
    group=bank.generate(SEED,N,T,1.,True)
    weights=read()
    sets={}
    captures={}
    for name,w in weights.items():
        for mode in ("carry","frozen","reset"):
            r,trace,_=bank.run(group,w,mode,True)
            key=name+"-"+mode
            captures[key]=r[0]
            sets[key]=assess(r[0],trace[0])
            print(key,sets[key]["main"],np.round(sets[key]["limits"],3),flush=True)
    paired={}
    for label in MODELS:
        key=label+"-carry"
        paired[label]=dict(advance=test(sets[key],sets["start-carry"]),
                  controls={b:compare(captures[key],v) for b,v in captures.items() if b!=key})
        print(label,paired[label]["advance"])
    path=ROOT/"results.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**captures)
    earlier={source.LOGS,train.ARC,*MODELS.values()}
    cpu=process_time()-t+sum(float(np.load(p)["cpu"]) for p in earlier)
    files=bank.sources()|{path,source.PLAN,Path(__file__),*earlier,*screen.FIT.values(),source.source.DATA,
                    source.source.TEACHER,Path(source.source.__file__),Path(train.__file__),
                    Path(source.__file__),Path(source.fit.__file__),Path(source.control.__file__),
                    Path(screen.__file__),Path(source.source.control.__file__)}
    with OUT.open("x") as f:
        json.dump(dict(grades=sets,comparisons=paired,cpu=cpu,pins=source.delivery.pins(files)),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
