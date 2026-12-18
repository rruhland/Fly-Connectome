"""CL550. Condition joint feedback on measured object effects and near misses."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import impulse_pairs as data
from .impulse_pairs import trial, worker, engine, flow, digest, sensor

ROOT = Path('artifacts/cl550_effect_credit')
ROLES = ('rolling','feedback','gap','full','shuffled','visible')


def effect(r,c):
    n,v,g = r['n'],r['velocity'],r['offset']
    visible = np.isfinite(r['w']).all()
    w = r['w'] if visible else v+r['X']@c
    return np.r_[(g-n*(g@n))[[0,2]],w,float(visible)]


def label(e,context,role):
    mass = np.exp(-.5*np.sum(context**2,axis=1))*(context[:,-1]==0.)
    if not mass.sum():
        raise ValueError('No local legal returns')
    gap = np.clip(e[:,:2]/.080,-2.,2.)
    if role=='gap':
        return gap
    delta = (e[:,2:5]-np.average(e[:,2:5],axis=0,weights=mass))/[1.3,1.,1.]
    if role=='visible':
        delta[e[:,5]==0] = 0.
    return np.column_stack((gap,np.clip(delta,-2.,2.)))


class Bank:
    def __init__(self,arm,files):
        self.train = worker.training(files)
        self.stride = engine.motor.Motor(False).limits[0,:5]
        files.update([Path(__file__),Path(data.__file__),engine.motor.BANK,sensor.gap.DATA,
                      flow.prior.ALLOCATION])
        files.update(Path(o.__file__) for o in (sensor,sensor.gap,sensor.gap.optical,
                                            sensor.gap.optical.pass_check))
        rows = list(data.collect(arm,flow.SOURCES,files))
        self.ids = {r['id'] for r in rows}
        assert self.ids.isdisjoint(map(int,worker._read(flow.prior.ALLOCATION)['deck']['fingerprints']))
        c = data.fit(rows,False)
        self.effects = np.stack([effect(r,c) for r in rows])
        self.mixed = np.random.default_rng(550).permutation(self.effects)
        self.records = []
        for r in rows:
            # Retrieve cue metadata from the original record via the same
            # ordered, deduplicated CL540 state/action rows.
            z = np.stack([flow.state(*o[1:]) for o in r['obs'][:len(r['rates'])]])
            self.records.append((r['f'],z,r['rates'],r['won']))
        records = flow.practice(engine.motor.Motor(False).observer)
        assert len(records)==len(rows)==593
        for (f,z,u,won),(key,states,rates) in zip(self.records,records,strict=True):
            assert won==key[-1] and np.array_equal(f,key[:6])
            assert np.array_equal(z,states[:len(z)]) and np.array_equal(u,rates[:len(u)])
        self.records = records
        self.keys = np.stack([r[0] for r in records])

    def policies(self,key,h,tape):
        dx = (self.keys-np.r_[key,1.])/np.r_[flow.base.motor.SCALE,1.]
        idx = np.argsort(np.sum(dx**2,axis=1),kind='stable')[:80]
        def actor(role):
            motor = flow.Flow(self.records,key,self.stride)
            if role!='feedback':
                e = self.mixed if role=='shuffled' else self.effects
                motor.context = np.column_stack((motor.context,label(e[idx],motor.context,role)))
            return lambda j,q,r:motor.step(j,flow.state(None,q,r))
        return [lambda j,q,r:tape[j]]+[actor(k) for k in ROLES[1:]]


if __name__=='__main__':
    with patch.multiple(trial,Bank=Bank,ROOT=ROOT):
        trial.run(int(sys.argv[1]))
