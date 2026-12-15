"""CL107. Seek the CL089 practice midpoint from the first visible departure."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import live_impulse as live,blade_deck as deck
from .live_impulse import _read,_write,digest

ROOT = Path('artifacts/cl107_live_recovery')
PLAN = ROOT/'PROTOCOL.md'
GOAL = np.array([.03792002791756155,-.7522623556482031,-.6023298930097372,
                 .25691156423810113,-.8744216008139203])
BUILD = live.protocol


def folder(slot):
    return ROOT/f'case-{slot}'/'carry'/'direct'


def recover(ref,stride,goal=GOAL):
    return np.r_[np.clip((goal-ref[:5])/stride[:5],-.8,.8),0.]


def context():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck)


def protocol(slot,role):
    assert role=='carry'
    with context():
        p = BUILD(slot,role)
    p.update(method=str(PLAN),ready=GOAL.tolist(),gate='CL107 direct recovery test.')
    p['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(Path(__file__))
    return p


def player(base,choose=recover):
    class Recovery(base):
        def command(self,x,q,ref,stride,lo,hi):
            u = super().command(x,q,ref,stride,lo,hi)
            if not self.windows or not self.windows[-1].get('outgoing'):
                return u
            w = self.windows[-1]
            w.setdefault('recovery_ref',[]).append([self.tick-1,ref[:5].tolist()])
            return choose(ref,stride)
    return Recovery


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    L = task.F.L.G.L
    with context(),patch.object(live,'protocol',protocol),patch.object(L,'Player',player(L.Player)):
        live.run(slot,'carry')


if __name__=='__main__':
    run(int(sys.argv[1]))
