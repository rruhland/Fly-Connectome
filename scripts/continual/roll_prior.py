"""CL558. Cross table experience and simple response after surveying a new blade."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import roll_memory as source
from .roll_memory import job,study

ROOT = Path('artifacts/cl558_roll_prior')
ROLES = ('cold','simple','both','frozen')


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = original(survey,'static' if role=='frozen' else 'continue',make,*args)
    p = step.__self__.player
    if role in ('cold','both'):
        p.model = study.snapshot.achieved_motion.Policy(p.stride)
    if role in ('simple','both'):
        p.effect = np.array([[.05],[-.5]])
        p.bias.scale = 2.
    if role=='frozen':
        p.learn = False
    return step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,ROLES,fn,(*extra,Path(__file__)))
    with patch.object(job,'run',compare),patch.object(source,'ROOT',ROOT),patch.object(source,'transform',transform):
        source.run(i)


original = source.transform


if __name__=='__main__':
    run(int(sys.argv[1]))
