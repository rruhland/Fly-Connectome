"""Delay preparation for the high workspace until the inbound optical evidence."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_lift as view,shared_reach138_arc as arc,shared_reach138_geometry as model
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"pending.json.gz"
base = arc.base


def active(pred):
    return abs(pred[0])>.10 and pred[1]>1.135


class Ready(base.Ready):
    def __init__(self,prep,high,models,f,limits,ref,last):
        super().__init__(prep,f,limits,ref,last)
        self.lift = high
        self.models = models
        self.observation = view.Near(f)
        self.regular = self.goal.copy()
        self.decision = None
        if active(f):
            # Both hypotheses are maintained until the incoming flight is clear.
            self.goal = .56*self.goal+.44*arc.posture(high,f)
            self.decision = 0
        self.observed = None

    def prepare(self,x,ref):
        if self.decision is not None:
            event = self.observation.observe(x)
            if event is not None and event[0] in (4,6,8):
                k,a = event
                f = view.predict(self.models[k],a)
                self.observed = (k,f)
                self.front = bool(f[0]>.135 and f[1]>1.245)
                if self.front:
                    u = f.copy()
                    if self.observation.f[0]<0.:
                        u *= base.AIM
                    self.goal = np.clip(arc.posture(self.lift,u),*self.limits[1:])
                else:
                    self.goal = self.regular.copy()
                self.decision = k
        return self.issue(ref)


def models(files):
    files.update([Path(__file__),Path(view.__file__),Path(arc.__file__),Path(model.__file__)])
    incoming = read(view.OUT,files)
    eyes = {int(k):tuple(np.asarray(a) for a in v) for k,v in incoming["models"].items()}
    prep = base.load(files)[1]
    w = np.array(read(arc.OUT,files)["posture"])
    return prep,w,eyes


def prepare(trained,court,r):
    p = r["public"]
    limits = court.limits
    ref = np.array(r["ref"][0])
    actor = Ready(*trained,r["predicted"],limits,ref,p["last"])
    drive = []
    for packet in p["visible"][4:]:
        drive.append(actor.prepare(packet,ref))
        ref = np.clip(ref+drive[-1]*limits[0],*limits[1:])
    assert len(drive)==r["pre"]
    restore = view.belief.flight.state
    cut,reason,q = court.advance(restore(r,"start"),restore(r,"cut"),np.asarray(drive))
    if reason:
        raise ValueError(reason)
    prefix = []
    for _ in range(4):
        prefix.append(actor.issue(ref))
        ref = np.clip(ref+prefix[-1]*limits[0],*limits[1:])
    finish,reason,q = court.advance(cut,cut,np.asarray(prefix))
    if reason:
        raise ValueError(reason)
    np.testing.assert_allclose(finish["ref"][:5],ref,rtol=0.,atol=1.e-8)
    row = dict(index=r["index"],key=r["key"],branch=r["branch"],truth=r["truth"],
               arrival=r["arrival"],prior=r["predicted"],observation=actor.observed,
               front=actor.front,goal=actor.goal,cut=cut,prefix=prefix,ref=ref,prev=q[-2],q=q[-1])
    return row


def inputs(r):
    yield "optical",np.array(r["arrival"])
    yield "oracle",np.array(r["truth"])
    if r["front"]:
        yield "offset",np.array(r["arrival"])+[0.,.027,0.,0.,0.,.076]


def generate(rows,court,files):
    _,high = arc.staff(files,court.limits)
    common,_ = model.teacher(files,court.limits)
    options = [[] for _ in rows]
    for flag in (False,True):
        x,items = [],[]
        for i,r in enumerate(rows):
            if r["front"]!=flag:
                continue
            for name,f in inputs(r):
                a,side = model.keys(f,r["prefix"][-1],r["ref"],r["q"],r["prev"],court.limits[0],flag)
                a[2] -= 4./60.
                x.append(a)
                items.append((i,name,f,side))
        z = high(np.array(x),.86) if flag else common(np.array(x),False)
        for j,(i,name,f,side) in enumerate(items):
            for k,choice in enumerate(z[j]):
                options[i].append(dict(name=name,f=f,dynamic=k,cost=choice[-1],
                                       code=base.restore(choice[:11],side)))
    for flag in (False,True):
        idx = [j for j,r in enumerate(rows) if r["front"]==flag]
        print("class",flag,len(idx),process_time(),flush=True)
        arc.grade(court,files,[rows[i] for i in idx],[options[i] for i in idx])


def run():
    files = {Path(__file__),Path(view.belief.flight.__file__)}
    rows = read(view.archive.OUT,files)["rows"]
    trained = models(files)
    with prior.match.native(files) as court:
        pool = [prepare(trained,court,r) for r in rows if active(r["predicted"])]
        generate(pool,court,files)
    write(OUT,files,rows=pool,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
