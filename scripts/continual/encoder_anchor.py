"""CL1069. Use a stable discrepancy to update the reference observer."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import response_persistence as prior
from .response_persistence import live,game,motor,PITCH

ROOT = Path('artifacts/cl1069_encoder_anchor')
ROLES = ('current','anchored','recent','remembered')


class Anchor:
    def __init__(self,ready):
        self.home = ready[PITCH].copy()
        self.zero = None
        self.window = deque(maxlen=12)
        self.shift = deque()

    def correction(self,q,desired,u,recovering,center):
        z = live.base.encoder(q[PITCH])
        if self.zero is None:
            self.zero = z.copy()
        if not recovering or np.any(u) or np.max(abs(desired[PITCH]-self.home))>1.e-9:
            self.window.clear()
        elif not self.shift:
            self.window.append(z)
            if (len(self.window)==12 and np.ptp(self.window,axis=0).max()<np.deg2rad(.1)
                    and np.max(abs(center-self.home))<np.deg2rad(.1)
                    and np.max(abs(z-self.zero))>np.deg2rad(1.)):
                self.window.clear()
                self.shift.extend([(z-self.zero)/6]*6)
        return self.shift.popleft() if self.shift else None


@contextmanager
def context():
    training = motor.train.training
    def preload(files):
        files.update([Path(__file__),Path(prior.__file__),prior.ROOT/'PROTOCOL.md'])
        return training(files)

    class Harness(live.Harness):
        def __init__(self,role,train,history):
            super().__init__({'remembered':'recent','anchored':'current'}.get(role,role),train,history)
            if role in ('remembered','anchored'):
                reader = self.policy.reader
                start,act = reader.start,reader.act
                def restart(ready):
                    self.anchor = Anchor(ready)
                    self.center = self.anchor.home
                    start(ready)
                def observe(q,desired,u):
                    delta = self.anchor.correction(q,desired,u,self.policy.skill.recovering,self.center)
                    if delta is not None:
                        reader.refs = np.clip(reader.refs+delta,reader.lo,reader.hi)
                    sent,gain,self.center = act(q,desired,u)
                    return sent,gain,self.center
                reader.start,reader.act = restart,observe

    with (patch.multiple(prior,ROOT=ROOT,ROLES=ROLES),patch.object(live,'Harness',Harness),
          patch.object(motor.train,'training',preload),prior.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.game.run if slot<4 else game.replay.run)(slot%4)
