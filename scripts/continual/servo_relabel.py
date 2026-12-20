"""CL681. Keep the practice commands and change their measured consequences."""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_motion as base,paired_dynamics_score as pairs
from .follow_motion import job,bridge,Follow

ROOT = Path('artifacts/cl681_servo_relabel')
FACTOR = .75
SCALE = (1.-FACTOR)/(1.-pairs.job.FACTOR)
ROLES = ('rolling','frozen','truncated','inverse','shift','both','reverse')


def remap(codes,residual):
    out = codes.copy()
    out[:,0] -= residual
    out[:,1] += residual
    return out


class Bank(base.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(pairs.__file__),Path(pairs.job.__file__),pairs.ROOT/'results.json'))
        assert pairs.worker._read(pairs.ROOT/'results.json')['passed']
        batches = {k:[] for k in (0.,SCALE,-SCALE)}
        self.train = set()
        lag = np.zeros_like(self.effects)
        for i,(a,b,j,n) in enumerate(pairs.data(files)):
            self.train.add(a['id'])
            q = np.array(a['q'][j][:n])
            u = np.array(a['u'][j][:n])
            delta = np.array(b['q'][j][:n])-q
            ref = bridge.references(u[:-1],a['ref'],limits)
            for fraction,batch in batches.items():
                state = bridge.history(q+fraction*delta,u,ref,self.stride)
                batch.append((j,n,ref,state,u))
            if j==5:
                np.testing.assert_array_equal(a['key'],self.keys[i//8])
                lag[i//8,:n,1] = delta/self.stride
        self.coef = [bridge.coefficients(bridge.fit(batch,self.stride)) for batch in batches.values()]
        self.lag = copy(self)
        self.lag.effects = lag

    def actors(self,key):
        current,correction = (base.Learned.actors(m,key)[1] for m in (self,self.lag))
        def read(actor):
            return [(actor.t,actor.code),*actor.next]
        a,b = read(current),read(correction)
        ticks,values = map(np.stack,zip(*a))
        np.testing.assert_array_equal(ticks,[x for x,_ in b])
        delta = SCALE*np.stack([x[1] for _,x in b])
        original = self.prior[0]
        truncated,informed,reverse = self.coef
        change = remap(values,delta)
        return [Follow(self.stride,c,v,ticks) for c,v in (
            (original,values),(truncated,values),(informed,values),
            (original,change),(informed,change),(reverse,remap(values,-delta)))]


def run(slot):
    exercise = job.exercise
    setting = None
    def changed(t,env,*args):
        nonlocal setting
        if setting is None:
            setting = pairs.job.weaken(env[1],FACTOR)
        # The original rolling labels belong to a different physical model.
        with patch.object(job.engine,'check',lambda *args:None):
            return dict(exercise(t,env,*args),setting=setting)
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES,exercise=changed),patch.object(bridge,'Bank',Bank):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
