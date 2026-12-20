"""CL669. Address residual memories by current predictive evidence."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import motion_innovation as prior
from .motion_innovation import warm,stream,center,panel,wrist,worker,digest,frame

ROOT = Path('artifacts/cl669_context_flight')
BLOCKS = ('switch','return')
ROLES = ('aligned','recall','pooled','reset','cold','static')


def condition(i,block):
    tag,angle,(release,(settings,lag)) = prior.condition(i)
    sign = 1 if i%2 else -1
    new = block=='switch'
    drop = ((.004*sign,.003,.273),(-sign*.036,-.019,.007)) if new else (
            (-.003*sign,-.005,.261),(sign*.033,.021,-.012))
    settings.update(gravity=2.-settings['gravity'] if new else settings['gravity'],
                    gain=.941 if new else .969,drag=1.07 if new else .92,
                    mass=1.033 if new else .978,paddle_mass=1.21 if new else 1.14)
    return tag,angle,(drop,(settings,lag))


def combine(records,precision,rhs,pooled):
    memory = [np.mean(records)] if pooled else records
    centers = np.r_[0.,memory]
    variance = np.r_[4.,np.full(len(memory),.4**2)]
    scale = 1.+variance*precision
    # Log probability of the observations under each integrated prior.
    logp = -.5*(np.log(scale)+(precision*centers**2-2*rhs*centers-variance*rhs**2)/scale)
    likelihood = np.exp(logp-logp.max())
    likelihood[1:] /= len(memory)
    attention = likelihood/likelihood.sum()
    means = (centers+variance*rhs)/scale
    return float(means@attention),attention


class Recall(prior.Motion):
    def __init__(self,weights,role,records):
        super().__init__(weights,'online')
        self.records,self.pooled = records,role=='pooled'
        self.attention = []

    def curve(self,x):
        a = super().curve(x)
        z,p = combine(self.records,self.precision-.25,self.rhs,self.pooled)
        self.attention.append([self.recent[-1][0],z,*p.tolist()])
        a[2] += z-self.rhs/self.precision
        return a


def evidence(path,files):
    files.add(path)
    data = worker._read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    learner = prior.Motion(prior.weights(),'online')
    clock = stream.Clock(learner,'keep')
    # Mirror the causal expiry and deferred optical clock without reading events.
    def observe(x,q):
        if x is not None:
            clock.update(bus.tick-2,x,plane)
        return np.zeros(5)
    history = data['record']['history']
    q0 = frame.model.bus.pulses.sensor.encoder(np.array(history[0][1]))
    plane = frame.prior.body.Arm().pose(q0)[0,2]+.026
    bus = wrist.Earlier(observe)
    for x,q,*_ in history:
        bus.step(x,np.array(q))
    return learner.rhs/learner.precision


def history(role,i,block,files):
    if role not in ('recall','pooled'):
        return []
    records = [evidence(prior.ROOT/f'online-{i}.json.gz',files)]
    if block=='return':
        records.append(evidence(ROOT/'switch'/f'{role}-{i}.json.gz',files))
    return records


def build(bank,records,view,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    if role in ('recall','pooled'):
        step = prior.build(bank,view,'online',make,*args)
        step.__self__.player.flight = stream.Clock(Recall(prior.weights(),role,records[role]),'keep')
        return step
    return prior.build(bank,view,'online' if role=='reset' else role,make,*args)


def run(i):
    files = {ROOT/'PROTOCOL.md',panel.SCREEN,prior.DATA,Path(__file__),frame.prior.body.MODEL}
    files.update(Path(m.__file__) for m in (panel,prior,stream,frame,center,prior.prior,prior.prior.trial,
        frame.prior.body,frame.model.bus.pulses.sensor,prior.prior.trial.panel.job.source))
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(center.fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = center.scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with (patch.object(center.start,'Range',prior.prior.trial.camera),patch.object(wrist,'Cameras',stream.Cameras),
          patch.object(center.scatter,'run',left)):
        for block in BLOCKS:
            records = {role:history(role,i,block,files) for role in ROLES}
            center.start.run(ROOT/block,i,rigs,lambda k:condition(k,block),ROLES,
                             lambda *a:build(bank,records,*a),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
