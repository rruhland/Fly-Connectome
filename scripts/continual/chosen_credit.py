"""CL1934. Direct, incremental values of alternative motor responses."""
from dataclasses import dataclass, field
import numpy as np
from . import arc_balance as optical, rebound_curve as material


def evidence(detections,trace):
    readings = [(t["obs"]["now"]*1000,t["encoder"],t["stopped"]) for t in trace]
    result = optical.observe(detections,readings)
    credit = optical.credit(result)
    contrast = material.lesson(material.contacts(detections))
    return dict(credit=int(credit[0]),reason=credit[1],contrast=contrast)


def features(trace,detections):
    first = next((t for t in trace if t.get("choice")),None)
    if first is None:
        return None
    t = first["obs"]["now"]
    held = [d["ball"][2] for d in detections if d["gate"]["read"]<=t and d["ball"]][:5]
    radius = np.median(held) if held else 20.
    x = first["choice"]
    return [x["originalH"],first["rateReadout"]["speed"],t,radius,*x["body"],*first["encoder"]]


def descriptor(inputs,memory,empty=False):
    if inputs is None:
        return None
    low = .6 if empty else memory.predict()["carry"]
    return np.r_[inputs,low]


def fit(x,y):
    """Fit a baseline and a response contrast. Rows are weighted repetitions."""
    x,y = np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),2) or not np.isfinite(y).all():
        raise ValueError("Expected matched public outcomes")
    center = x.mean(0)
    scale = np.maximum(x.std(0),1.e-6)
    x = np.c_[np.ones(len(x)),((x-center)/scale).clip(-3.,3.)]
    target = np.c_[y.mean(1),(y[:,1]-y[:,0])/2.]
    # Four paths per recorded offer, an intercept and a shared penalty.
    penalty = np.diag([0.]+[32.]*(x.shape[1]-1))
    w = np.linalg.solve(x.T@x+penalty,x.T@target)
    return dict(center=center,scale=scale,w=w)


def predict(prior,x):
    if x is None or prior is None:
        return np.ones(2)
    z = np.r_[1.,((x-prior["center"])/prior["scale"]).clip(-3.,3.)]
    base,delta = z@prior["w"]
    return np.array([base-delta,base+delta])


@dataclass
class Update:
    # Independent local intercepts written as mean and signed contrast.
    gram: np.ndarray = field(default_factory=lambda:np.diag([2.,4.]))
    rhs: np.ndarray = field(default_factory=lambda:np.zeros(2))

    def forecast(self):
        mean,difference = np.linalg.solve(self.gram,self.rhs)
        return np.array([mean-difference,mean+difference])

    def learn(self,choice,error,mode):
        if mode=="latest":
            self.gram[:] = np.diag([2.,4.])
            self.rhs[:] = 0.
        sign = 2*choice-1
        x = np.array([1.,0 if mode=="pooled" else -sign if mode=="wrong" else sign])
        self.gram += np.outer(x,x)
        self.rhs += error*x
