"""CL618. Infer the command mapping from a learned distribution of movement."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from . import drive_filter as trial
from .drive_filter import GRID,encoder,source,worker

ROOT = Path('artifacts/cl618_drive_motion')
ROLES = ('original','unchanged','carry','reset','simple','informed')


def key(v,gap,du):
    return np.stack((v/.025,np.tanh(gap/.07),du/.04,2*np.tanh((gap+du)/.045)),axis=-1)


class Model:
    def __init__(self,files):
        files.add(Path(__file__))
        trial.calibration(files)
        ids = worker._read(source.FIT)['launches']
        features,offsets = [],[]
        for g in worker._read(source.DATA)['games']:
            if g['points'][0]['card']['id'] in ids:
                for p in g['points']:
                    q,ref = np.asarray([o[2:4] for o in p['obs']]).transpose(1,0,2)
                    q = encoder(q)
                    gap = ref[1:-1]-q[1:-1]
                    du = ref[2:]-ref[1:-1]
                    features.append(key(q[1:-1]-q[:-2],gap,du))
                    offsets.append(q[2:]-q[1:-1]-np.clip(gap+du,-.045,.045))
        self.y = np.vstack(offsets)
        assert len(self.y)==worker._read(source.FIT)['updates']
        self.index = [cKDTree(x) for x in np.vstack(features).transpose(1,0,2)]

    def estimate(self,v,gap,du):
        x = key(np.broadcast_to(v,gap.shape),gap,du)
        queries = [tree.query(z,k=16) for tree,z in zip(self.index,x.transpose(1,0,2))]
        dist,ix = (np.stack(z,axis=1) for z in zip(*queries))
        y = self.y[ix,np.arange(5)[None,:,None]]
        w = np.exp(-2.*dist**2)/(.02+dist**2)
        w /= 1.+w.sum(2,keepdims=True)
        offset = (w*y).sum(2)
        var = np.maximum(0.,(w*y*y).sum(2)-offset**2)
        return offset,np.sqrt(.003**2+var)


class Filter(trial.Filter):
    def __init__(self,limits,cal,ref,memory):
        super().__init__(limits,(None,None),ref,memory)
        self.model = cal

    def act(self,q,intended):
        z = encoder(q)
        if not self.fresh:
            gap = self.before-self.last
            du = self.refs-self.before
            prediction = np.clip(gap+du,-.045,.045)
            if self.model is None:
                scale = .006
            else:
                offset,scale = self.model.estimate(self.velocity,gap,du)
                prediction += offset
            e = (z-self.last-prediction)/scale
            likelihood = -(np.log1p(e*e)+np.log(scale)).sum(axis=1)
            self.weights *= np.exp(likelihood-likelihood.max())
            self.weights /= self.weights.sum()
        self.velocity = np.zeros(5) if self.fresh else z-self.last
        self.last = z
        self.before = self.refs.copy()
        # Use the identical inverse mapping, bypassing CL617's error update.
        self.fresh = True
        return super().act(q,intended)


def prepare(files):
    return Model(files),worker.training(files),{k:trial.prior() for k in ROLES}


def attempts(prepared,p,t,r,limits,strength):
    model,train,memory = prepared
    tape = trial.cuts.command(train,p,t,r)
    return [trial.Attempt(k,tape,limits,None if k=='simple' else model,p['obs'][t+trial.K][3],memory,strength)
            for k in ROLES]


def context():
    return patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,Filter=Filter,prepare=prepare,attempts=attempts)


if __name__=='__main__':
    with context():
        trial.run(int(sys.argv[1]))
