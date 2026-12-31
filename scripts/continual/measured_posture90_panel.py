"""Paired responsive offers under different arm and optics histories."""
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import measured_posture90_fit as fit
from .measured_posture90_fit import bank,reader,delivery,ROOT
from .measured_posture90_bank import app,trial,play,queue,c

ROLES=(*reader.ROLES,"previous")
NEW=209090
NAMES=("new",*trial.SETS)


def source(name,i):
    if name=="new":
        return bank.installations(NEW,i,6,True)
    p,camera,k=app.setup("desk",i)
    return p,k,lambda j:queue.Latest(camera(j)),trial.settings(name)


def load():
    practice=json.loads(fit.OUT.read_bytes())
    assert delivery.pins(map(Path,practice["pins"]))==practice["pins"]
    previous,weights=app.weights()
    return practice,previous,weights


class Agent:
    def __init__(self,role,practice,previous):
        self.previous=role=="previous"
        self.pose=app.memory.Memory(previous) if self.previous else reader.Memory(practice,role)
        self.motor=play.live.prior.player("curve")
        self.center=None

    def commit(self,row,received,target):
        if self.center is None:
            # New player keeps the original neutral reference. The comparison
            # begins at +3 and does not consume any measured displacement.
            self.center=np.asarray(row["log"][0][2])-np.r_[0.,target,0.]*c.STEP
        if not self.previous:
            assert np.array_equal(np.rint((np.asarray(row["log"][0][2])-self.center)
                                          /c.STEP)[1:4],target)
        observed=play.deflection(row["log"],received)
        measurement=bank.observations(row,received,self.center)
        self.motor.update(received)
        self.pose.receive(observed if self.previous else measurement,target)
        return dict(measured_lateral=observed,evidence=measurement,after=self.motor.save(),
                    retained=self.pose.save(),initial=play.initialization(target).tolist(),
                    applied=None,error=[])


def execute(name,start,stop):
    t=process_time()
    practice,previous,params=load()
    groups={k:[] for k in ROLES}
    n=0
    files=bank.sources()|{Path(__file__),Path(reader.__file__),Path(fit.__file__),fit.OUT,
                           fit.PLAN,Path(app.memory.__file__)}
    for i in range(start,stop):
        p,k,camera,mechanics=source(name,i)
        agents={r:Agent(r,practice,previous) for r in ROLES}
        with trial.exchange(mechanics["delay"]):
            for j,x in enumerate(p):
                cache={}
                for role,h in agents.items():
                    target=h.pose.propose()
                    before=h.motor.save()
                    trace=h.pose.save()
                    key=tuple(target),json.dumps(before,sort_keys=True)
                    if key not in cache:
                        actor=play.player(h.motor,params,target)
                        cache[key]=trial.play_one(x,k,camera(j),target,mechanics,actor)
                        n+=1
                    row,reading=cache[key]
                    update=h.commit(row,reading,target)
                    groups[role].append(dict(row,**update,i=i,j=j,before=before,trace=trace))
        print(name,i,n,[sum(r["combined"]>=2 for r in rows) for rows in groups.values()],
              round(process_time()-t,1),flush=True)
    data=dict(name=name,start=start,stop=stop,groups=groups,unique=n,cpu=process_time()-t,
              pins=delivery.pins(files))
    delivery.store(ROOT/f"{name}-{start}.json.gz",data)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode.startswith("new-"):
            a=int(mode.split("-")[1])
            assert a in (0,16)
            execute("new",a,a+16)
        elif mode in trial.SETS:
            execute(mode,0,8)
        else:
            raise ValueError(mode)
