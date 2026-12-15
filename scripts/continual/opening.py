"""CL111. Separate the historical motor from the switched grip on the new deck."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import live_windup as paired
from .live_windup import live,deck,_read,_write,digest

ROOT = Path('artifacts/cl111_opening')
PLAN = ROOT/'PROTOCOL.md'
BUILD = live.protocol


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def protocol(slot,role):
    with patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck):
        p = BUILD(slot,role)
    for f in (Path(__file__),paired.ROOT/'results.json'):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    p.update(gate='CL111 matched fixed-motor diagnosis.',handle=role)
    return p


def geometry(model,role):
    from scipy.spatial.transform import Rotation
    blade = model.geom('learner_racket')
    length = dict(stock=.092,long=.098)[role]
    np.testing.assert_allclose(blade.pos,[0,0,-length])
    n = Rotation.from_quat(np.roll(blade.quat,-1)).as_matrix()[:,2]
    np.testing.assert_allclose(n,np.sqrt(.5)*np.array([1.,1.,0.]),atol=2.e-7)
    np.testing.assert_allclose(model.body('learner_paddle').mass,[.115])
    return dict(normal=n.tolist(),inertia=model.body('learner_paddle').inertia.tolist(),length=length)


def scene(role):
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    return longer_neck() if role=='long' else nullcontext()


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch
    class Fixed(live.Calibration):
        def __init__(self,arm,shift,_):
            super().__init__(arm,shift,'zero')
    with (patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,protocol=protocol,Calibration=Fixed,ROLES=(role,)),
          patch.object(live.base.old.observer.job,'scene',lambda _:scene(role)),
          patch.object(live.base.old.base,'check',lambda m,step:geometry(m,role))):
        live.run(slot,role)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
