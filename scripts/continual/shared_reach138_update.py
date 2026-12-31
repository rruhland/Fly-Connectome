"""Read a vertical innovation after the observed rebound. No future packets are required."""
from dataclasses import dataclass
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138_flights as history, shared_reach138_geometry as geometry
from . import arrival_clock as camera
from .shared_reach138_cases import ROOT,prior,write,read

OUT = ROOT/"update.json.gz"


def optical(x,k):
    if x is None or len(x)!=6 or not (-7.<x[4]<-1.2 and -1.48<x[1]<-.08
                                        and .785<x[2]<1.58 and x[5]>-.6):
        return None
    f = camera.flight(x,True)[0]
    f[2] += k/60.
    return f


class Evidence:
    def __init__(self,prior):
        self.prior = np.asarray(prior)
        self.first = None

    def read(self,k,x):
        value = optical(x,k)
        if value is None or k<=4:
            return None
        if self.first is None:
            if x[5]<=.2 or x[2]<=.81:
                return None
            self.first = (k,value)
        lag = k-self.first[0]
        if lag not in (0,2,4):
            return None
        f = self.prior
        new = value-f
        last = value-self.first[1]
        span = f[2]*60.-k
        z = f[1]-1.07
        key = np.r_[new[1:3],new[[4,5]],last[[1,2,4,5]],span,x[2],x[5],
                    z,f[2],f[4],f[5],z*new[1],z*new[5],x[2]*new[1],span*new[2],
                    span*new[5],new[1]*new[2],new[1]**2,last[1]*z]
        return lag,key


@dataclass(frozen=True)
class Map:
    center: np.ndarray
    spread: np.ndarray
    coef: np.ndarray

    def evaluate(self,a):
        x = np.clip((a-self.center)/self.spread,-4.,4.)
        return np.clip(self.coef[0]+x@self.coef[1:],-.105,.105)


def fit(x,y):
    center,spread = x.mean(0),x.std(0).clip(1.e-7)
    a = np.column_stack((np.ones(len(x)),np.clip((x-center)/spread,-4.,4.)))
    w = np.ones(len(x))
    for _ in range(6):
        reg = 3.*np.eye(a.shape[1])
        coef = np.linalg.solve(a.T@(a*w[:,None])+reg,a.T@(w*y))
        w = 1./np.sqrt(1.+((y-a@coef)/.016)**2)
    return Map(center,spread,coef)


def run():
    files = {Path(__file__),Path(camera.__file__),Path(geometry.__file__),Path(history.__file__)}
    skill = prior.live.load(files)
    data = {0:[],2:[],4:[]}
    for r in history.practice(files):
        f = geometry.optical(r["public"],skill)
        obs = Evidence(f)
        for k,packet in enumerate(r["public"]["post"][:r["n"]]):
            event = obs.read(k,packet)
            if event is None:
                continue
            lag,x = event
            d = r["truth"][1]-f[1]
            data[lag].append((x,d,geometry.forecast.acquired(r),f[1]>1.16,f[2]*60.-k))
    models,summary = {},{}
    for lag,values in data.items():
        x,y,train,upper,ticks = map(np.asarray,zip(*values))
        model = fit(x[train],y[train])
        entry = []
        for use in (~train,~train & upper,~train & ~upper):
            y0 = y[use]
            y1 = model.evaluate(x[use])
            diff = np.abs(np.column_stack((y0,y0-y1)))
            entry.append(dict(n=len(diff),mae=diff.mean(0),p90=np.quantile(diff,.90,axis=0),
                              ticks=np.quantile(ticks[use],[.1,.5,.9])))
        models[str(lag)] = vars(model)
        summary[str(lag)] = entry
        print(lag,entry,flush=True)
    write(OUT,files,models=models,results=summary,cpu=process_time())


def load(files):
    files.update([Path(__file__),Path(camera.__file__)])
    data = read(OUT,files)["models"]
    return {int(k):Map(**{label:np.array(x) for label,x in params.items()}) for k,params in data.items()}


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
