"""CL1142. Paired setup and joint-response memory on new simulated desks."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import desk_visibility as panel
from .desk_visibility import play,old,desk

ROOT = Path('artifacts/cl1142_clear_desk')
ROLES = ('texture','carry','startup','generic')
AGES = (33,47,54,39)
BLADES = dict(a=[(13.,2.5,.47),(25.,6.4,.22)],b=[(19.,3.6,.5),(41.,8.1,.22)],
              c=[(10.,2.1,.49),(30.,5.7,.28)],d=[(15.,2.9,.39),(34.,6.9,.34)])


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1142000+g)
    angle = (-3.7,2.7,4.3,-2.1)[g]
    offset = rng.uniform(-1.4,1.4)
    y,z = play.pivot.fit.displacement(angle-offset,.103)
    wrist = ((g+2)%4,y+rng.uniform(-.01,.01),z+rng.uniform(-.007,.007),rng.uniform(-2,2))
    place = ((2-g)%4,21420+g)
    before,after = ((.75,.61),(.63,.79),(.65,.76),(.78,.63))[g]
    for j in range(9):
        key = dict(seed=114201+9*g+j,sign=(1,-1,-1,1)[g],flex=True,
                   mode='slow' if g in (1,3) else 'roll',swap=False)
        level = None if j==8 else after if 1<=j<=4 else before
        yield (key,level,angle,j),place,wrist,offset


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__('original' if role=='texture' else 'light')
        self.method = 'carry' if role=='texture' else role
        self.name = role


@contextmanager
def episode(engine,g,item,last,learner):
    import cv2
    keep = last is None and learner.name in ('texture','carry')
    index = 0
    # Capture only the rendered sensor images. The evaluator can replay without them.
    original = panel.observe
    def snapshot(self,row,wrist,now):
        nonlocal index
        if keep and index<10:
            assert now<0
            folder = ROOT/f'view-{g}-{learner.name}'
            folder.mkdir(exist_ok=True)
            if not cv2.imwrite(str(folder/f'{index:02}.png'),row['image']):
                raise OSError(folder)
            index += 1
        return original(self,row,wrist,now)
    with patch.object(panel,'observe',snapshot),panel.episode(engine,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with (panel.setup(g),patch.object(old.prior.clocks,'AGES',AGES),
          patch.object(old.tools,'TOOLS',tuple(BLADES)),patch.object(old.tools.blades,'BLADES',BLADES),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
