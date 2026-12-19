"""CL610. Causal transfer at the quantized joint interface."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import range_cross as trial, local_dynamics as response
from . import issued_action as bus, recursive_encoders_score as prior
from .range_cross import start,panel

ROOT = Path('artifacts/cl610_local_write')
ROLES = ('online','frozen','cold','simple')
DATA = prior.logs.play.ROOT/'center/live-0.json.gz'
FIT = response.ROOT/'results.json.gz'
UNIT = bus.pulses.PERIOD


@lru_cache(maxsize=1)
def trained():
    info = prior.paths.load(set(),FIT)
    model = response.Memory()
    ids = []
    for game in prior.paths.load(set(),DATA)['games']:
        uid = game['points'][0]['card']['id']
        if uid in info['launches']:
            ids.append(uid)
            for p in game['points']:
                q,r = np.array([row[2:4] for row in p['obs']]).transpose(1,0,2)
                for i in range(1,len(q)-1):
                    x = response.keys(q[i],q[i]-q[i-1],r[i],r[i+1]-r[i])
                    model.store(x,q[i+1]-q[i]-np.clip(r[i+1]-q[i],-.045,.045))
    assert ids==info['launches'] and model.n==info['updates']
    return model


class Adapter:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.memory = deepcopy(trained()) if role in ('online','frozen') else response.Memory()
        self.previous = None
        self.changed = []
        self.calls = 0
        self.error = []

    def observe(self,q):
        self.calls += 1
        if self.previous is None:
            v = np.zeros(5)
        else:
            x,base,pred,prev = self.previous
            v = .5*(q-prev)
            if self.role in ('online','cold'):
                self.memory.store(x,q-base)
            self.error.append(float(np.abs(q-pred).mean()))
        self.v,self.q = v,q.copy()

    def predict(self,ref,target):
        x = response.keys(self.q,self.v,ref,target-ref)
        base = self.q+np.clip(target-self.q,-.045,.045)
        if self.role=='simple':
            return x,base,base-.5*(target-ref)
        return x,base,base+self.memory.read(x)

    def register(self,ref,issued):
        self.previous = (*self.predict(ref,issued),self.q)

    def write(self,tick,ref,target,limits):
        _,_,pred = self.predict(ref,target)
        extra = np.clip(target-pred,-2*UNIT,2*UNIT)
        extra[np.abs(target-ref)<.5*UNIT] = 0.
        u,actual = bus.constrain(target+extra,ref,limits)
        if not np.array_equal(actual,target):
            self.changed.append(tick)
        self.register(ref,actual)
        return u,actual


def transform(survey,role,make,*args):
    step = trial.transform(survey,'half',make,*args)
    motor = step.__self__
    assert not motor.issued
    adapt = motor.adapter = Adapter(role)
    def act(x,q):
        tick = motor.tick
        previous = getattr(motor,'sent',None)
        u = step(x,q)
        if tick%2:
            return u
        adapt.observe(motor.sample)
        if previous is None:
            return u
        u,motor.sent = adapt.write(tick,previous,motor.sent,motor.limits)
        return u
    return act


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,int(sys.argv[1]),trial.RIGS,trial.condition,ROLES,transform,
                  (Path(__file__),DATA,FIT,*(Path(m.__file__) for m in (trial,response,bus,prior))))
