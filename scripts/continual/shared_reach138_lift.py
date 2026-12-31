"""A second public reading during pre-cue preparation for uncertain high replies."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_precuts as archive,shared_reach138_belief as belief
from . import shared_reach138_apprentice as folds,arrival_clock as optics
from .shared_reach138_cases import ROOT,read,write

OUT = ROOT/"incoming.json.gz"


def eligible(f):
    return f[1]>1.10 and abs(f[0])>.085


class Near:
    def __init__(self,f):
        self.f = np.array(f)
        self.x = []

    def observe(self,x):
        if not self.x and (x is None or x[4]>=-.85):
            return None
        self.x.append(x)
        k = len(self.x)-1
        if k not in (2,4,6,8,10) or x is None or x[4]>=-1.2 or x[1]<-.08:
            return None
        sign = -1. if self.f[0]<0. else 1.
        flip = np.array([sign,1.,1.,sign,1.,1.])
        a = np.array(self.x[0])*flip
        b = np.array(x)*flip
        try:
            z,gap = optics.flight(b)
        except ValueError:
            return None
        delta = (b-a)[:3]*(60./k)-b[3:]
        elapsed = z[2]
        f = self.f*flip
        return k,np.r_[f,a,b,z,delta,gap,elapsed*b[4],b[4]**2,b[2]*b[4],gap*b[5]]


def fit(data):
    x = np.array([s[0] for s in data])
    y = np.array([s[1] for s in data])
    center,span = x.mean(0),x.std(0).clip(1.e-7)
    key = np.clip((x-center)/span,-4.,4.)
    w = np.linalg.solve(key.T@key+3.*np.eye(key.shape[1]),key.T@(y-y.mean(0)))
    return center,span,w,y.mean(0)


def predict(model,x):
    center,span,w,y0 = model
    return y0+np.clip((x-center)/span,-4.,4.)@w


def scan(f,series):
    obs = Near(f)
    for i,x in enumerate(series[4:]):
        entry = obs.observe(x)
        if entry is not None:
            yield i,*entry


def run():
    files = {Path(__file__),Path(archive.__file__),Path(optics.__file__)}
    rows = [r for r in belief.flight.practice(files) if belief.acquired(r)]
    guesses = {r["key"]:r["early"] for r in read(folds.OUT,files)["rows"] if not r["front"]}
    training = {}
    for r in rows:
        f = guesses[r["key"]]
        if f[1]<1.05:
            continue
        label = np.array(r["truth"])*[np.sign(f[0]),1.,1.,np.sign(f[0]),1.,1.]
        for i,k,x in scan(f,r["public"]["visible"]):
            training.setdefault(k,[]).append((x,label))
    models = {k:fit(rows) for k,rows in training.items()}
    rows = read(archive.OUT,files)["rows"]
    data = []
    for r in rows:
        if not eligible(r["predicted"]):
            continue
        late = {k:(r["pre"]-i,predict(models[k],x)) for i,k,x in scan(r["predicted"],r["public"]["visible"])}
        data.append(dict(key=r["key"],index=r["index"],truth=r["truth"],predicted=r["predicted"],late=late))
    print(len(data),flush=True)
    for k,model in sorted(models.items()):
        group = [r for r in data if k in r["late"]]
        y = np.array([r["truth"][1] for r in group])
        v = np.array([r["late"][k][1][1] for r in group])
        print(k,len(training[k]),len(y),np.median([r["late"][k][0] for r in group]),
              round(np.mean(abs(y-v)),3),[(cut,int(np.sum(v>=cut)),int(np.sum((y>1.29)&(v<cut))),
              int(np.sum((y<1.21)&(v>=cut)))) for cut in (1.23,1.245,1.26,1.275)],flush=True)
    write(OUT,files,models=models,rows=data,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
