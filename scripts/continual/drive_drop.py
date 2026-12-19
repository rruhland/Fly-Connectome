"""CL627. Transfer only the per-axis likelihood from one table encounter."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from . import range_cross as trial, issued_action as bus, group_transfer as table
from .group_transfer import job,cuts,worker,digest
from .joint_recall import GRID
from .range_cross import start

ROOT = Path('artifacts/cl627_drive_drop')
ROLES = ('online','frozen','cold','unchanged')
UNIT = bus.pulses.PERIOD


def learn(ref,limits,encoders,issued):
    """Reconstruct strength evidence without any world mapping or reward labels."""
    stride,lo,hi = limits[:,:5]
    states = np.tile(ref[:5],(len(GRID),1))
    prob = np.ones_like(states)
    previous = None
    for q,u in zip(encoders,issued,strict=True):
        z = bus.pulses.sensor.encoder(q)
        if previous is not None:
            err = z-previous-np.clip(states-previous,-.045,.045)
            prob /= 1.+(err/.006)**2
            prob /= prob.max(0)
        previous = z
        states = np.clip(states+stride*np.clip(GRID[:,None]*u,-.8,.8),lo,hi)
    return prob/prob.sum(0)


@lru_cache(4)
def lesson(slot):
    path = table.ROOT/f'case-{slot}.json.gz'
    files = {path,table.ROOT/'results.json'}
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    r = d['rows'][3]
    assert r['practice'] and r['index']==3
    _,p,t,_,_,_ = next(row for row in cuts.cases(slot,files)
                         if row[1]['card']['id']==r['id'] and not row[3])
    k = 6
    ref = p['obs'][t+k][3]
    limits = job.engine.motor.Motor(False).limits
    obs = np.array(r['q'][0][k:r['steps'][0]])
    sent = np.array([v[0] for v in r['logs'][0]])
    return learn(ref,limits,obs,sent),files


def counts(writes,gain):
    return np.clip(np.rint(writes*gain),-bus.STEPS,bus.STEPS)


class Adapter:
    def __init__(self,role,prior):
        assert role in ROLES
        self.role = role
        uniform = np.full_like(prior,1./len(GRID))
        self.prob = (.9*prior+.1*uniform if role in ('online','frozen') else uniform)
        self.aligned = False

    def start(self,ref):
        self.candidates = np.tile(ref,(len(GRID),1))
        self.previous = self.candidates.copy()
        self.aligned = True

    def command(self,q,desired):
        assert self.aligned
        if self.role in ('online','cold'):
            # The public encoder is one tick old. Model response between
            # the last two held setpoints with a heavy-tailed residual.
            pred = .5*(self.candidates+self.previous)
            self.prob /= 1.+((pred-q)/(2.5*UNIT))**2
            self.prob /= self.prob.sum(0)
        mean = GRID@self.prob
        if self.role=='unchanged':
            mean = np.ones(5)
        request = counts(desired,1./mean)
        self.previous = self.candidates
        self.candidates = self.candidates+UNIT*counts(request,GRID[:,None])
        return request,mean


class Harness:
    """Only this simulated interface knows the true command mapping."""
    def __init__(self,step,adapter,strength):
        self.step,self.motor = step,step.__self__
        self.adapter,self.strength = adapter,strength
        self.trace = []

    def __call__(self,x,q):
        motor = self.motor
        tick = motor.tick
        u = self.step(x,q)
        if tick%2:
            assert not u.any()
            return u
        if not tick:
            self.effect = motor.sent.copy()
            self.adapter.start(self.effect)
            return u
        stride = motor.limits[0,:5]
        desired = np.rint(u*stride/UNIT)
        assert np.max(abs(desired))<=bus.STEPS
        start_ns = perf_counter_ns()
        request,belief = self.adapter.command(motor.sample,desired)
        elapsed = perf_counter_ns()-start_ns
        physical = counts(request,self.strength)
        applied,self.effect = bus.constrain(self.effect+UNIT*physical,self.effect,motor.limits)
        real = np.rint(applied*stride/UNIT)
        self.trace.append(dict(t=tick,desired=desired.tolist(),request=request.tolist(),
            belief=belief.tolist(),real=real.tolist(),elapsed=elapsed))
        return applied


def transform(slot,survey,role,make,*args):
    step = trial.transform(survey,'half',make,*args)
    assert not step.__self__.issued
    prior,_ = lesson(slot)
    return Harness(step,Adapter(role,prior),table.profiles(slot)[3])


def run(slot):
    sys.setrecursionlimit(6000)
    _,files = lesson(slot)
    deps = (Path(__file__),ROOT/'PROTOCOL.md',*files,*(Path(m.__file__) for m in
        (trial,table,job,bus,bus.pulses,bus.pulses.sensor,cuts,worker)))
    def create(*args):
        return transform(slot,*args)
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,slot,trial.RIGS,trial.condition,ROLES,create,deps)


if __name__=='__main__':
    run(int(sys.argv[1]))
