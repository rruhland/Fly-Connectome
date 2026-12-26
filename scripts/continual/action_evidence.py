"""CL1351. Score compatible memories by their observed effect on the ball."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import hold_success as base
from .hold_success import play

ROOT = Path('artifacts/cl1351_action_evidence')


def utility(arcs):
    return sum(min(1.,arc['rise_mm']/45.) for arc in arcs if arc is not None)


def recall(model,entries,values,x):
    best = None
    for i,((old,angle),score) in enumerate(zip(entries,values,strict=True)):
        if not old or not x or angle is None:
            continue
        d = np.subtract(x,old)
        if play.pivot.fit.probability(model,d)<.5:
            continue
        cost = .5*float(d@model['local']['precision']@d)-score
        if best is None or cost<best[0]:
            best = cost,i,angle+float(d@model['slope'])
    if best is None:
        return dict(estimate=0.,source=None)
    return dict(estimate=best[2],source=best[1])


@contextmanager
def study(key):
    rewards = []
    def learn(arcs):
        rewards.append(utility(arcs))
        return base.retention(arcs)
    with base.study(key,ROOT,learn) as module:
        original = module.setup
        @contextmanager
        def setup(g):
            rewards.clear()
            with original(g):
                class Memory(play.Calibration):
                    def read(self,x):
                        def select(wrist):
                            return recall(self.direct.model,self.direct.entries,rewards,wrist)
                        with patch.object(self.direct,'read',select):
                            return super().read(x)
                with patch.object(play,'Calibration',Memory):
                    yield
        with patch.object(module,'setup',setup):
            yield module


if __name__=='__main__':
    slot = int(sys.argv[1])
    with study(list(base.MODULES)[slot//4]) as module:
        module.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with module.setup(slot%4):
            play.generate(slot%4)
