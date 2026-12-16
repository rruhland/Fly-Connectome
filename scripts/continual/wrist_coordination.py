"""CL333. Transfer an acquired command map into wrist-only control."""
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
from functools import partial
import sys
import numpy as np
from . import active_recall as training,apex_memory_trials as job,visible_returns as wrist
from .apex_memory_trials import _read,digest

ROOT = Path('artifacts/cl333_wrist_coordination')
ROLES = ('carry','identity','opposite','supplied')
PROFILES = [dict(gravity=.97,mass=1.15,paddle_mass=1.09,gain=.94,drag=1.16,damping=.79,delay_steps=1),
            dict(gravity=1.04,mass=.90,paddle_mass=1.16,gain=.96,drag=.88,damping=1.37,delay_steps=2)]


def recover(arm,panel):
    path = training.ROOT/f'live-{panel}.json.gz'
    d = _read(path)
    assert d['role']=='recognize' and all(digest(f)==v for f,v in d['pins'].items())
    with patch.object(training.base,'Player',partial(training.Player,role='recognize')):
        _,agent = training.replay.trial.prepare(arm,set(),panel,True)
    for i,g in enumerate(d['games']):
        agent.begin((-1,1)[i%2])
        for p in g['points']:
            agent.point()
            for (paid,x,q,_),sent in zip(p['obs'],p['issued'],strict=True):
                np.testing.assert_array_equal(agent.step(paid,x,q),sent)
        assert agent.requests==g['requests']
    assert agent.estimate.n==d['games'][-1]['history']
    return agent.estimate.memory.read()


def maps(arm,panel):
    actual = training.replay.job.interface((1,-1)[panel])
    return dict(carry=recover(arm,panel),identity=np.eye(5),opposite=recover(arm,1-panel),supplied=actual)


class Player:
    def __init__(self,arm,limits,mapping,factor,offset):
        self.motor = wrist.Player(arm,limits,'steer',factor,offset)
        self.mapping = mapping
        self.inverse = np.linalg.inv(mapping)
        self.stride,self.lo,self.hi = limits[:,:5]
        self.ref = None

    def step(self,x,q):
        if self.ref is None:
            self.ref = q.copy()
        u = self.motor.step(x,q,self.ref)
        sent = np.clip(self.inverse@u,-.8,.8)
        self.ref = np.clip(self.ref+self.stride*np.clip(self.mapping@sent,-.8,.8),self.lo,self.hi)
        return sent


def play(a,arm,role,factor,offset,seed,*,bank):
    seed += 33300000-31817000
    a.reset(seed)
    player = Player(arm,np.asarray(a.limits),bank[role],factor,offset)
    history = []
    for _ in range(wrist.CAP):
        start = perf_counter_ns()
        x,q,_ = a.observe()
        before = perf_counter_ns()
        sent = player.step(x,q[:5])
        stop = perf_counter_ns()
        history.append([None if x is None else x.tolist(),q[:5].tolist(),sent.tolist(),stop-start,stop-before])
        if a.step(np.r_[np.clip(bank['supplied']@sent,-.8,.8),0.]):
            break
    return dict(role=role,history=history,trial=a.record(),limits=np.asarray(a.limits).tolist())


def run(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    bank = maps(body.Arm(),slot//2)
    def save(path,d):
        d['maps'] = {k:v.tolist() for k,v in bank.items()}
        files = [Path(__file__),Path(training.__file__),Path(job.__file__)]
        files.extend(training.ROOT/f'live-{i}.json.gz' for i in range(2))
        d['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
        job.job._write(path,d)
    with (patch.multiple(job,ROOT=ROOT,play=partial(play,bank=bank),_write=save,PROFILES=PROFILES),
          patch.object(job.actor,'ROLES',ROLES)):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
