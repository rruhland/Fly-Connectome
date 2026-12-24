"""CL869. Fresh drops with a change of ball, a wait and a return."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import diverse_rooms as prior

ROOT = Path('artifacts/cl869_rebound_power')
CAL = ROOT/'calibration.json.gz'
ROOMS = range(4)
PHASE = ('initial','repeat','change','wait','repeat','restore','repeat')


def offers(g):
    a,b = (.72,.82) if g in (0,3) else (.82,.72)
    for j,level in enumerate((a,a,b,None,b,a,a)):
        key = dict(seed=86901+7*g+j,sign=(-1,0,1)[(g+j)%3],flex=g in (1,3),
                   mode='slow' if g in (0,2) else 'roll',swap=False)
        yield key,level,(-1.5,1.5,0.,0.)[g],j


@contextmanager
def view(g):
    # CL864 used a three-tick-dependent dropout phase. Retain that stress.
    with prior.view(g):
        yield


def jobs(g):
    data = prior.sim.play.read(CAL)
    for key,level,angle,j in offers(g):
        i = 7*g+j
        r = data['records'][i]
        assert r['seed'] == key['seed']
        yield (key,level,angle,j,r['tilt']['estimate']), (r,data['predictions'][i]['local'])


if __name__ == '__main__':
    start = process_time()
    with patch.object(prior,'offers',offers):
        prior.sim.play.save(CAL,prior.collect())
    print('CPU',process_time()-start)
