"""Compare inverse readouts and forward predictions on identical recorded prefixes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_pitch import PITCH
from scripts.continual.bounce_retain import Retained
from .label_score import exchanges


def project(bank,lag):
    from scripts.continual.shared_moments import Joint, projection
    h = 2*lag
    p = projection(h)
    def moments(role):
        body = Joint(bank,role)
        return p@body.gram[h-1]@p.T,p@body.rhs[h-1]
    return moments("carry"),moments("cold")


class Audit:
    """Learn only from completed within-attempt intervals. All scores in degrees."""
    def __init__(self,bank,lag=3):
        if not 1<=lag<=len(bank.prior[1])//2:
            raise ValueError("Unsupported exchange horizon")
        self.lag = lag
        self.stride = bank.stride
        (g,b),(gc,bc) = project(bank,lag)
        self.g,self.b = g,b
        self.prior = np.linalg.solve(g,b)
        self.cold_g,self.cold_b = gc,bc
        self.xx = np.zeros_like(g)
        self.xy = np.zeros_like(b)
        self.rotated = np.zeros_like(b)
        self.forward = self.seed()
        self.preference = None
        self.errors = []

    @staticmethod
    def seed():
        # Independent pitch-joint fits. Unit ridge in degree coordinates.
        return np.tile(np.eye(4),(3,1,1)),np.zeros((3,4))

    def inverse(self,x,action,local):
        g = self.g+self.xx
        rhs = np.stack((self.b+self.xy,self.b,self.b+self.rotated),axis=1)
        online,exposed,rotated = np.linalg.solve(g,rhs).T
        table = self.prior
        choices = dict(table=table,online=online,precision=exposed,rotated=rotated,
                       signal=table+(online-exposed),
                       fresh=np.linalg.solve(self.g+local[0],self.b+local[1]),
                       cold=np.linalg.solve(self.cold_g+self.xx,self.cold_b+self.xy))
        errors = {k:abs(np.degrees((c@x-action)*self.stride))[PITCH] for k,c in choices.items()}
        xx,xy = x@x.T,x@action
        self.xx += xx
        self.xy += xy
        self.rotated += x@np.roll(action,1)
        local[0] += xx
        local[1] += xy
        return errors

    def drop(self,feedback,*,switch=False,first=False):
        if not len(feedback):
            return
        data = np.asarray(feedback,float)
        if (data.shape!=(len(data),3,5) or not np.isfinite(data).all() or
                not np.allclose(data[1:,1],data[:-1,2],atol=1.e-8,rtol=0.)):
            raise ValueError("Expected continuous acknowledged joint history")
        q,ref,issued = data.transpose(1,0,2)
        actions = (issued-ref)/self.stride
        motion = np.diff(q,axis=0,prepend=q[:1])/(2*self.stride)
        previous = np.vstack((np.zeros(5),actions[:-1]))
        local = [np.zeros_like(self.g),np.zeros_like(self.b)]
        fresh = self.seed()
        travel = Retained(self.preference)
        forecasts = []
        lag = self.lag
        for j in range(len(q)):
            i = j-lag
            if i>=0:
                # Retrospective inverse has both endpoints. No use of action i
                # to fit this horizon until all alternatives have been scored.
                x = np.stack(((q[j]-ref[i])/(2*lag*self.stride),motion[j],
                              (q[i]-ref[i])/self.stride,motion[i],np.zeros(5),previous[i]))
                inv = self.inverse(x,actions[i],local)
                # These predictions were issued at i without seeing q[j].
                features,predicted = forecasts[i]
                measured = np.degrees((q[j]-q[i])[PITCH])
                fwd = {k:abs(v-measured) for k,v in predicted.items()}
                active = abs(np.degrees((issued[i]-ref[i])[PITCH]))>.13
                self.errors.append((i,switch,active,inv,fwd,first))
                for gram,rhs in (self.forward,fresh):
                    gram += features[:,:,None]*features[:,None,:]
                    rhs += features*measured[:,None]
            travel.observe(q[j],ref[j])
            if j+lag<len(q):
                features = np.degrees(np.stack((ref[j]-q[j],2*motion[j]*self.stride,
                                                issued[j]-ref[j],previous[j]*self.stride),axis=1)[PITCH])
                predicted = dict(still=np.zeros(3),velocity=lag*features[:,1],
                                 **travel.forecasts(issued[j],lag))
                for key,(gram,rhs) in (("pooled",self.forward),("fresh",fresh)):
                    coef = np.linalg.solve(gram,rhs[...,None])[...,0]
                    predicted[key] = (features*coef).sum(axis=1)
                forecasts.append((features,predicted))
            travel.acknowledge(issued[j])
        self.preference = travel.export()

    def report(self):
        report = {}
        for name in ("opening","first","switch","active","small","later","all"):
            rows = [(active,inv,fwd) for i,switch,active,inv,fwd,first in self.errors
                    if name=="all" or (i>=5 if name=="later" else i<5 and
                    (name!="switch" or switch) and (name!="first" or first))]
            if not rows:
                continue
            active = np.concatenate([a for a,_,_ in rows])
            mask = active if name=="active" else ~active if name=="small" else np.ones_like(active)
            if mask.any():
                result = report[name] = dict(axes=int(mask.sum()))
                for index,kind in ((1,"inverse"),(2,"forward")):
                    result[kind] = {k:round(float(np.concatenate([r[index][k] for r in rows])[mask].mean()),4)
                                    for k in rows[0][index]}
        return report


def read(audit,path):
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise ValueError("No saved attempts")
        for item in files:
            d = json.loads(item.read_text())
            audit.drop(exchanges(d["exchanges"],d["active"]))
    else:
        d = json.loads(path.read_text())
        for index,case in enumerate(d["cases"].values()):
            for n,row in enumerate(case["rows"]):
                audit.drop(row["prior"]["feedback"],switch=index>0 and n<2,first=index>0 and n==0)


def paired(panels,role,control):
    """Count displaced repeats by the first changed command, keeping drive groups."""
    from .pitch_score import assisted
    from .residual_score import divergence
    def success(r):
        return int(bool(r["settled"]) and len(assisted(r))>=2)
    deltas = []
    totals = dict(before=[0,0,0],later=[0,0,0],same=[0,0,0])
    for panel in panels:
        for case in panel["cases"].values():
            group = 0
            for row in case["rows"]:
                a,b = row[role],row[control]
                change = divergence(a,b)
                early = b["hits"] and change is not None and change<b["hits"][0]["ms"]
                counts = totals["same" if change is None else "before" if early else "later"]
                delta = success(a)-success(b)
                counts[0] += 1
                counts[1] += int(delta>0)
                counts[2] += int(delta<0)
                group += delta
            deltas.append(group)
    return dict(comparison=[role,control],counts_wins_losses=totals,
                net=sum(deltas),without_best=sum(deltas)-max(deltas))


def main():
    from .learner import CL694
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lag",type=int,default=3)
    cli.add_argument("--paired",nargs=2,metavar=("ROLE","CONTROL"))
    cli.add_argument("paths",type=Path,nargs="+")
    a = cli.parse_args()
    if a.paired:
        print(json.dumps(paired((json.loads(p.read_text()) for p in a.paths),*a.paired),indent=2))
        return
    bank = CL694().bank
    combined = Audit(bank,a.lag)
    for path in a.paths:
        audit = Audit(bank,a.lag)
        read(audit,path)
        combined.errors.extend(audit.errors)
    print(json.dumps(combined.report(),allow_nan=False,indent=2))


if __name__=="__main__":
    main()
