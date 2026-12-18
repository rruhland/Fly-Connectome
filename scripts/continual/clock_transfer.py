"""CL517. Fresh first drops isolating timestamps, body prior and learning."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import exposure_clock as job
from .exposure_clock import scatter

ROOT = Path('artifacts/cl517_clock_transfer')
ROLES = ('online','internal','frozen','cold','hold')
original = scatter.condition


def condition(i):
    if not 0<=i<4:
        raise ValueError(i)
    release = (((-.012,-.008,.225),(.05,.01,.045)),((.012,.008,.265),(-.05,-.01,-.065)))[i%2]
    return release,original(4*(i//2)+i%2)[1]


def transform(role,make,*args):
    if role in ('internal','hold'):
        return make('online' if role=='internal' else role,*args)
    step = make(role,*args)
    p = step.__self__.player
    p.flight = job.Exposure(p.flight)
    return step


if __name__=='__main__':
    slot = int(sys.argv[1])
    def get(i):
        return condition(i//4*2+i%4)
    with patch.object(scatter,'condition',get):
        scatter.run(slot//2*4+slot%2,ROOT,ROLES,transform,
            (Path(__file__),Path(job.__file__),Path(job.visible_returns.__file__)))
