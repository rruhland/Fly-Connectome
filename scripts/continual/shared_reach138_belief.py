"""Acquire a public forecast of lateral arrival from delayed opponent image and outgoing ball."""
from dataclasses import dataclass
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_flights as flight, shared_reach138_screen as check
from .shared_reach138_cases import ROOT,read,write

OUT = ROOT/"belief.json.gz"
C = np.ones(14)
C[[9,11]] = .3


@dataclass(frozen=True)
class Readout:
    center: np.ndarray
    scale: np.ndarray
    X: np.ndarray
    gram: np.ndarray
    mean: np.ndarray

    def predict(self,ball,blade):
        if len(ball)<5 or ball[4] is None or not any(v is not None for v in blade[:3]):
            return None
        p = check.features(ball,blade)
        x = C*(p-self.center)/self.scale
        return self.mean+check.gram(x[None,:],self.X,4.)[0]@self.gram


def load(files):
    files.update([Path(__file__),Path(check.__file__)])
    return Readout(**{k:np.array(v) for k,v in read(OUT,files)["readout"].items()})


def train(rows):
    a = np.array([check.features(t["public"]["visible"],t["public"]["overhead"]) for t in rows])
    y = np.array([t["truth"] for t in rows])
    x0 = np.vstack((a,a*check.sign))
    target = np.vstack((y,y*check.sy))
    center,scale,mean = x0.mean(0),x0.std(0),target.mean(0)
    X = C*(x0-center)/scale
    w = np.linalg.solve(check.gram(X,X,4.)+.01*np.eye(len(X)),target-mean)
    return Readout(center,scale,X,w,mean)


def acquired(t):
    return t["index"][0] not in ("2077","2095","2100","2109")


def run():
    files = {Path(__file__),Path(check.__file__)}
    rows = flight.practice(files)
    skill = train([r for r in rows if acquired(r)])
    pred = [skill.predict(r["public"]["visible"],r["public"]["overhead"]) for r in rows]
    for group in (True,False):
        selected = np.array([acquired(t)==group for t in rows])
        target = np.array([t["truth"] for t in rows])[selected]
        print(group,len(target),sum(r["source"]!="observed" for r in rows if acquired(r)==group))
        for value in ([t["estimate"] for t in rows],pred):
            f = np.array(value)[selected]
            print(np.abs(target-f).mean(0),np.sum((abs(target[:,0])>.14)&(target[:,0]*f[:,0]<0)))
    write(OUT,files,readout=vars(skill),keys=[r["key"] for r in rows if acquired(r)],cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
