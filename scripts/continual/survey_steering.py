"""CL638. Change transverse response without changing the mounting correction."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import static_selection as survey, gravity_axis as learned
from .static_selection import fit,trial,start,prior,worker,digest

ROOT = Path('artifacts/cl638_survey_steering')
ROLES = ('aligned','intact','survey','reverse','simple')


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    roll,side = divmod(i,2)
    release = ((0.,0.,.255),((2*side-1)*.04,0.,0.))
    cfg = dict(damping=1.125,paddle_mass=1.16,mass=.991,gain=.953,
               delay_steps=3,drag=1.051,friction=.955)
    return 'high',(2*roll-1)*.92,(release,(cfg,2))


def adjust(role,axis,v,slope):
    part = v-axis*(v@axis)
    multiplier = dict(intact=1.,survey=0.,reverse=-1.,simple=-.5/slope)[role]
    return (multiplier-1.)*part


def transform(view,role,make,*args):
    if role=='aligned':
        return trial.transform(view,role,make,*args)
    step = learned.build(view,'frozen',make,*args)
    p = step.__self__.player
    update = p.update
    def read(packet):
        update(packet)
        p.cue[0] += adjust(role,p.axis,packet[2],p.effect[1,0])
    p.update = read
    prior.install(p,'first',None)
    return step


def run(i):
    screen = worker._read(survey.SCREEN)
    assert all(digest(k)==v for k,v in screen['pins'].items())
    assert screen['reports'][0]['allowed']
    rigs = tuple(fit.adjusted(r,screen['delta']) for r in survey.RIGS)
    files = (Path(__file__),ROOT/'PROTOCOL.md',survey.SCREEN,learned.source.split.DATA,
             *(Path(m.__file__) for m in (survey,fit,trial,learned,prior,learned.prior)))
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,i,rigs,condition,ROLES,transform,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
