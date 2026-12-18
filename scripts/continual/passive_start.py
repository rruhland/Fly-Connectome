"""CL569. Withhold initial ball observations from the motor until a public reversal."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import body_retest as prior
from .body_retest import job,source,study

ROOT = Path('artifacts/cl569_passive_start')
ROLES = ('delayed','empty')


class Mask:
    def __init__(self,step):
        self.motor = step
        self.tick = 0
        self.down = False
        self.seen = None

    def step(self,x,q):
        if x is not None and self.seen is None:
            if self.down and x[5]>.6:
                self.seen = self.tick
            self.down |= bool(x[5]<-.6)
        self.tick += 1
        return self.motor(None if self.seen is None else x,q)


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = prior.transform(survey,'online' if role=='delayed' else 'cold',make,*args)
    return Mask(step).step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,ROLES,fn,(*extra,Path(__file__),Path(prior.__file__),Path(prior.fit.__file__)))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=transform,condition=prior.condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
