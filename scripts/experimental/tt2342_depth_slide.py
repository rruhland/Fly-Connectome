"""Use a spare joint direction to move the handle away from a descending ball."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2341_wrist_audit as A
from .tt4_transfer_trial import _read,_write

W,D,E = A.W,A.D,A.E
ROOT = Path('artifacts/tt2342_depth_slide')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    p = _read(W.PLAN)
    files = [Path(__file__),Path(A.__file__),A.ROOT/'summary.json',W.PLAN]
    files += [A.source(k,'cross') for _,k in D.JOBS]
    p['pins'].update(W.pins(files))
    _write(PLAN,dict(p,roles=['slide'],method='Historical TT2340 releases. '
        'If projected ball depth is at least 30 mm behind the encoder blade '
        'for two ticks, translate the blade rearward using a local inverse '
        'that preserves height and normal to first order. Hold the addition '
        'until optical reversal. Return toward home on safe forecasts. '
        'Compare against the identical updated wrist calibration without slide.',
        gate='Recover at least one failed ten-flight run without sacrificing '
        'a previous ten or reducing total survivors to the cap.'))


def install(b):
    advance = b.step
    b.slide = 0.
    b.triggers = []
    warning = 0
    depth = None
    goal = 0.
    def step(x,q,ref):
        nonlocal warning,depth,goal
        u = advance(x,q,ref)
        if depth is None:
            depth = np.linalg.pinv(b.arm.tangent(b.start)[:5])[:,1]
        if b.last is None or len(b.h)<4:
            warning = 0
        else:
            delta = b.last[1][1]-b.memory[-1][1]
            warning = warning+1 if delta<-.030 else 0
            if warning==2:
                goal = max(-.024,b.slide+delta+.015)
                b.triggers.append([b.t,float(delta),float(goal)])
            elif delta>0:
                goal = 0.
        if not b.slide and not goal:
            return u
        b.slide += float(np.clip(goal-b.slide,-.003,.003))
        target = b.drive+b.trim+b.slide*depth
        rate = (np.clip(target,b.lo,b.hi)-ref[:5])/b.stride
        return np.r_[np.clip(rate,-.35,.35),0.]
    b.step = step


def player(nominal,limits,lens,role):
    actor = W.player(nominal,limits,lens,role)
    install(actor.bounce)
    return actor


def run(slot):
    slot = int(slot)
    with (patch.multiple(E,ROOT=ROOT,PLAN=PLAN,PROFILES=D.PROFILES,JOBS=D.JOBS[slot::4],ROLES=['slide']),
          patch.object(D.C.M,'player',player)):
        E.run('slide',slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
