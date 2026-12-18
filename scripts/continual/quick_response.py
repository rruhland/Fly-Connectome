"""CL564. Compensate predicted departures from a learned joint response."""
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import body_retest as prior, exchange_lag as model, portable_response_score as archive
from .body_retest import source,job,study
from .exchange_lag import UNIT

ROOT = Path('artifacts/cl564_quick_response')
ROLES = ('adapt','last','reverse')


@lru_cache(maxsize=1)
def fit():
    return model.phase_memory.fit(archive.training())[0]


class Adapter:
    def __init__(self,step,role):
        if role not in ROLES:
            raise ValueError(role)
        self.bus = step.__self__
        self.player = self.bus.player
        self.response = model.Response(fit())
        self.role = role
        self.changed = []
        self.moves = 0

    def step(self,x,q):
        bus = self.bus
        t = bus.tick
        if t%2:
            return bus.step(x,q)
        last = np.zeros(5)
        if t:
            prev = bus.sent.copy()
            error = np.rint(q[:5]/UNIT)-np.rint(prev/UNIT)
            last = error-self.response.pending[0]
            self.response.observe(error)
        u = bus.step(x,q)
        stride = bus.limits[0,:5]
        if t and u.any():
            self.moves += 1
            _,_,delta = self.response.predict(np.rint(u*stride/UNIT))
            if self.role=='last':
                delta = last
            elif self.role=='reverse':
                delta = -delta
            correction = np.where(u!=0,np.clip(delta,-1.,1.),0.)
            v,dest = study.interface.constrain(self.player.ref-UNIT*correction,prev,bus.limits)
            if not np.array_equal(v,u):
                self.changed.append((t,self.moves))
            u,bus.sent = v,dest
        self.response.issue(np.rint(u*stride/UNIT) if t else np.zeros(5))
        return u


def transform(survey,role,make,*args):
    step = prior.transform(survey,'online',make,*args)
    return Adapter(step,role).step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        dependencies = [Path(m.__file__) for m in (prior,prior.fit,model,model.phase_memory,archive)]
        return launch(k,folder,ROLES,fn,(*extra,*dependencies,Path(__file__),archive.TABLE))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=transform,condition=prior.condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
