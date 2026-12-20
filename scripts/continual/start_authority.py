"""CL685. Compare physical pre-positioning with changing the requested destination."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import expanded_effects as bank,rolling_teacher as teacher
from .expanded_effects import prior,bridge,job,Follow
from .bridge_trials import fork,cuts,engine

ROOT = Path('artifacts/cl685_start_authority')
H = cuts.LEAD
OFFSETS = .4*np.vstack((np.eye(5),-np.eye(5)))
ROLES = ('rolling','unchanged',*(f'{k}{i}' for k in ('early','late') for i in range(len(OFFSETS))))
BASE = job.decisions


def decisions(slot,files,hand,long,train,practice):
    files.update((Path(__file__),Path(teacher.__file__),bank.ROOT/'results.json'))
    for s,p,t,j,r,h in cuts.cases(slot,files,H):
        if not teacher.eligible(p,t,s):
            continue
        assert not np.any(p['actions'][t:t+H])
        args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
        cut = long.P.cache._Cut(s['state'],False,args)
        key = np.r_[r['choice']['f'],r['choice']['key']]
        tape = cuts.command(train,p,t+H,r)
        onset = first(p,t)
        info = dict(slot=slot,game=int(s['index'][0]),id=p['card']['id'],leg=j,key=key.tolist(),onset=onset)
        yield cut,key,(onset,tape),info,p


def first(p,t):
    return next((j for j,(_,x,*_) in enumerate(p['obs'][t:t+H]) if x is not None and x[4]<-.85),H)


class Start:
    def __init__(self,model,values,ticks,offset,begin):
        self.stride,self.low,self.high = model.limits
        self.actor = Follow(self.stride,model.prior[0],values,ticks)
        self.offset,self.begin = offset,begin

    def __call__(self,t,q,ref):
        if t==0:
            self.start = np.clip(ref+self.stride*self.offset,self.low,self.high)
        if t<self.begin:
            return np.zeros(5)
        if t<H:
            return np.clip((self.start-ref)/self.stride,-.8,.8)
        if t==H:
            # Follow initializes its reference from the actual reading. Translate
            # every remaining effect once so early and late have the same goal.
            self.actor.code = self.actor.code.copy()
            self.actor.code[0] += (self.start-ref)/self.stride
        u = self.actor(t-H,q,ref)
        if t==H:
            self.actor.initial = self.start.copy()
        return u


class Model(bank.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        self.limits = limits.copy()


def actors(model,key,pair):
    onset,tape = pair
    ticks,values = bank.states(prior.Learned.actors(model.models[3],key)[1])
    def rolling(j,q,ref):
        return np.zeros(5) if j<H else tape[j-H]
    return [rolling,Start(model,values,ticks,np.zeros(5),H),
            *[Start(model,values,ticks,d,begin) for begin in (onset,H) for d in OFFSETS]]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES,decisions=decisions,actors=actors),patch.object(
            bridge,'Bank',Model),patch.object(fork,'H',46+H):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
