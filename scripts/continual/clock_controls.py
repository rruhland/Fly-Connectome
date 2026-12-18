"""CL521. Match the exposure clock on both sides of the targeting ablation."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import clock_transfer as job
from .clock_transfer import scatter

ROOT = Path('artifacts/cl521_clock_controls')
ROLES = ('online','frozen','cold','assisted','hold')
original = scatter.condition


def condition(i):
    if i in (3,7):
        return original(i)
    if i not in (0,4):
        raise ValueError(i)
    case = (scatter.Case,scatter.study.Changed)[i//4]('0000',0,32818000+i//4)
    return case.start(),original(i)[1]


def transform(role,make,*args):
    if role!='assisted':
        return job.transform(role,make,*args)
    step = make(role,*args)
    p = step.__self__.player.controller
    p.flight = job.job.Exposure(p.flight)
    return step


if __name__=='__main__':
    slot = int(sys.argv[1])
    rig = slot//2
    roles = (('online','frozen'),('cold','assisted','hold'))[slot%2]
    for release in (3,0):
        i = rig*4+release
        setup = condition(i)
        with patch.object(scatter,'condition',lambda _:setup):
            scatter.run(i,ROOT,roles,transform,(Path(__file__),Path(job.__file__),
                Path(job.job.__file__),Path(job.job.visible_returns.__file__)))
