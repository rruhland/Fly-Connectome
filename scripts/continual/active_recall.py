"""CL330. Remember the changed body without being told when to save it."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import active_switch as base,active_switch_replay as replay,midcourse
from .active_switch_trials import _write,digest

ROOT = Path('artifacts/cl330_active_recall')
ROLES = ('recognize','ordinary','inverse')


def interpolate(before,posterior,w):
    a,p = before
    b,q = posterior
    d = b-a
    return a+w*d, (1-w)*p+w*q+(w*(1-w))*np.outer(d,d)


class Evidence(base.memory.evidence.Evidence):
    def update(self,observed,ref,issued,limits):
        m = self.memory
        old = m.mean.copy(),m.cov.copy()
        errors = super().update(observed,ref,issued,limits)
        self.total = self.last
        m.mean,m.cov = interpolate(old,(m.mean,m.cov),self.weight())
        return errors


class Player(base.Player):
    def __init__(self,arm,models,online,*,role):
        super().__init__(arm,models,True)
        assert role in ROLES
        self.role = role
        self.estimate.compare = Evidence(models)
        self.estimate.memory = self.estimate.compare.memory

    def step(self,paid,x,q):
        if self.active and len(self.obs)==6 and not paid:
            assert len(self.u)==6
            enc = base.memory.sensor.encoder(np.array(q[:5]))
            m = self.estimate.memory
            limits = self.player.limits
            stored = m.read()
            chosen,errors = midcourse.choose(m.model,np.stack([*self.obs,enc]),np.stack(self.u),limits,stored)
            use = 0 if self.role=='ordinary' else chosen
            self.transform = (np.eye(5),stored)[use]
            self.inverse = np.linalg.inv(self.transform)
            revised = midcourse.reset_ref(self.transform,self.u,self.obs[0],limits)
            self.requests[-1].update(chosen=chosen,use=use,errors=errors,
                                     revision=(revised-self.ref).tolist())
            if self.role!='inverse':
                self.ref = revised
        return super().step(paid,x,q)


def run(slot,proof=False):
    # Reuse the historical clocks, opponent, feed witness and scoring unchanged.
    role = ROLES[slot//2]
    trial = replay.trial
    local = slot%4
    def save(path,d):
        d.update(role=role,online=True)
        for f in (__file__,midcourse.__file__,replay.__file__,trial.__file__):
            d['pins'][str(Path(f).resolve().relative_to(Path.cwd()))] = digest(f)
        if slot>=4:
            d['pins'].pop(str(ROOT/'inverse'/'PROTOCOL.md'),None)
            d['pins'][str(ROOT/'PROTOCOL.md')] = digest(ROOT/'PROTOCOL.md')
        _write(path,d)
    with (patch.object(base,'Player',partial(Player,role=role)),
          patch.multiple(trial,ROOT=ROOT,_write=save),patch.multiple(replay,ROOT=ROOT,_write=save)):
        # CPU index and file index coincide in CL328. Store the third pair separately.
        if slot>=4:
            folder = ROOT/'inverse'
            folder.mkdir(exist_ok=True)
            with patch.object(trial,'ROOT',folder),patch.object(replay,'ROOT',folder):
                (replay.run if proof else trial.run)(local)
        else:
            (replay.run if proof else trial.run)(local)


if __name__=='__main__':
    run(int(sys.argv[1]))
