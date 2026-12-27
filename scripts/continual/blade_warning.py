"""CL1927. Early optical response to measured motion from the preceding commands."""
from dataclasses import dataclass, field
import numpy as np

from . import contact_response as actor, contact_response_rates as rates
from .depth_practice import target

LIMIT = .15
ALARMS = ("change","frozen","mean","unit","unaligned","encoder","command")
MODELS = ("recall","all","latest","frozen","opposite","rigid","alarm","unaligned","command")


def ratio(visible, reference):
    """Compare at matched progress within the observed first downward motion."""
    x,y = [0.],[0.]
    for a,b in zip(reference,visible,strict=True):
        if np.isfinite([a,b]).all() and a>max(.8,x[-1]):
            x.append(float(a))
            y.append(float(b))
    if x[-1]<4.:
        return None
    samples = np.minimum(x[-1],np.arange(4.,17.))
    return float(np.mean(np.interp(samples,x,y)/samples))


def signature(e):
    clock,q = zip(*e.reads,strict=True)
    rigid = target(q)[:,1]
    down = rigid[0]-rigid
    # Predict a generic trajectory at the same reads from issued changes.
    du = np.diff(e.u,axis=0)
    drive = np.column_stack([np.convolve(v,k)[:len(v)] for v,k in zip(du.T,actor.motor.GENERIC,strict=True)])
    generic = np.zeros(len(clock))
    generic[-len(du):] = -target(actor.TICK*np.cumsum(drive,0))[:,1]
    out = dict(encoder=ratio(down,generic),gain=None,unaligned=None,command=None)
    faces = [(v["gate"]["stamp"],v["face"][1],v["face"][2]) for v in e.views
             if v["face"] and 45.<v["face"][2]<178.]
    if len(faces)<10:
        return out
    stamp,y,r = np.asarray(faces).T
    if stamp.max()>clock[-1] or np.any(np.diff(stamp)<=0):
        raise ValueError("Out-of-order or unavailable face center")
    displacement = (y-np.median(y[:10]))*76./np.median(r[:10])
    for name,origin,age in (("gain",down,e.age),("unaligned",down,.055),("command",generic,.055)):
        z = np.interp(stamp-age,clock,origin)
        out[name] = ratio(displacement,z)
    return out


def changes(current, earlier):
    values = {}
    for k in ALARMS:
        feature = k if k in ("encoder","command","unaligned") else "gain"
        v = current[feature]
        old = [sig[feature] for sig,_ in earlier if sig[feature] is not None]
        d = None
        if v is not None and old:
            expect = {"frozen":old[0],"mean":np.mean(old),"unit":1.}.get(k,old[-1])
            d = float(abs(v-expect))
        values[k] = d
    return values


def select(current, earlier, field, opposite=False):
    v = current[field]
    if v is None:
        return list(range(len(earlier)))
    return [j for j,(s,_) in enumerate(earlier)
            if s[field] is not None and (abs(s[field]-v)<=LIMIT)!=opposite]


@dataclass
class Memory:
    total: actor.Fit = field(default_factory=actor.Fit)
    entries: list = field(default_factory=list)

    def estimate(self,e,ready,offset,weights):
        if e is None:
            return None
        current = signature(e)
        signals = changes(current,self.entries)
        alarm = signals["change"] is not None and signals["change"]>LIMIT
        partial = actor.Fit()
        partial.learn(e)
        merged = self.total.add(partial)
        body = merged.joint.estimate(ready)
        u = rates.extend(e,"rehearsal",weights,body)
        at = e.req.original+.040-e.age+offset
        def forecast(response):
            return rates.predict(e,at,body,response,u)
        rigid = forecast(actor.blade.RIGID)
        base = forecast(merged.face.response())
        speeds = dict(rigid=rigid,all=base,alarm=rigid if alarm else base)
        selected = {}
        for k in ("recall","latest","frozen","opposite","unaligned","command"):
            if k in ("latest","frozen"):
                labels = [len(self.entries)-1 if k=="latest" else 0] if self.entries else []
            else:
                feature = k if k in ("command","unaligned") else "gain"
                labels = select(current,self.entries,feature,k=="opposite")
            selected[k] = labels
            if not labels:
                speeds[k] = rigid
                continue
            fit = partial
            for idx in labels:
                fit = fit.add(self.entries[idx][1])
            speeds[k] = forecast(fit.face.response())
        return dict(now=e.req.at,predicted=at,age=e.age,gain=current,difference=signals,
                    speeds=speeds,selected=selected)

    def learn(self,complete,prediction):
        if complete is None:
            return
        movement = actor.Fit()
        movement.learn(complete)
        self.total = self.total.add(movement)
        if prediction is not None:
            self.entries.append((prediction["gain"],movement))
