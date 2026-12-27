"""CL1675. Label learned joint effort with the lower envelope in time."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import motor_recourse as prior, drop_timing as timing
from .motor_recourse import train, motor, run, ref, src, law, fork

ROOT = Path('artifacts/cl1675_contact_span')
BASE = prior.ROOT/'fit.json.gz'
TIMES = (-12,0,12)
FITS = ('mean','span','motion')


def risk(scores):
    # Keep CL1667 aggregation between arm models, then aggregate timing.
    u = .68*scores.mean(0)+.32*scores.min(0)
    return u.mean(0),.5*(u.mean(0)+u.min(0))


def cost(e,q):
    # Include settling over whatever held suffix is in this practice clip.
    k,t = e['r']['start'],e['stop']
    a = np.diff(q[:,k-1:t+1],n=2,axis=1)
    d = np.diff(q[:,t:t+16],axis=1)
    tail = np.linalg.norm(d,axis=2).sum(1)
    return 7.*np.mean(a*a,axis=(1,2))+.13*tail+.25*np.maximum(tail-1.,0.)**2


def collect(play,sim,files,base):
    early,late = prior.repertoire()
    batch = len(early)*len(late)
    a = np.repeat(early,len(late),axis=0)
    b = np.tile(late,(len(early),1))
    labels = []
    for history in train.histories(files,False):
        memories = [run.start(1) for _ in range(2)]
        for e in history:
            inputs = prior.rates(e,a,b)
            arms = []
            costs = []
            j = len(labels)
            assert base['seeds'][j]==e['r']['seed']
            for i,m in enumerate(memories):
                p = motor.response(e,i)
                local = np.repeat(m,batch,axis=0)
                u,q = play(p,e,inputs,local)
                m[:] = local[:1]
                motor.check_commands(e,u)
                values = []
                for k in TIMES:
                    trial = timing.desynchronize(p,k)
                    v,n = prior.value(e,sim(trial,u,e['setup']),u)
                    if k==0:
                        np.testing.assert_array_equal(n.reshape(prior.A,prior.B),base['hits'][j][i])
                    values.append(v)
                arms.append(values)
                costs.append(cost(e,q))
            arms = np.stack(arms)
            nominal = .68*arms[:,1].mean(0)+.32*arms[:,1].min(0)
            np.testing.assert_array_equal(np.round(nominal-nominal[0],4).reshape(prior.A,prior.B),base['credit'][j])
            mean,span = risk(arms)
            smooth = span-np.mean(costs,axis=0)
            data = np.stack((mean,span,smooth))
            labels.append((data-data[:,:1]).reshape(len(FITS),prior.A,prior.B))
        print(len(labels),ref.job.cpu(),flush=True)
    assert len(labels)==56
    return np.stack(labels,axis=1).round(4)


def practice():
    files = [Path(__file__),BASE,Path(prior.__file__),Path(timing.__file__),ROOT/'PROTOCOL.md',
             Path(train.__file__),Path(train.alt.__file__),Path(motor.__file__),*run.sources()]
    base = json.loads(gzip.decompress(BASE.read_bytes()))
    assert src.pins(list(map(Path,base['pins'])))==base['pins']
    with patch.object(law,'source',lambda _:motor.source()),run.runtime() as play,law.runtime(fork) as sim:
        values = collect(play,sim,files,base)
    fits = {}
    for label,v in zip(FITS,values,strict=True):
        a = prior.backwards(base['seeds'],base['revision'],v)
        fits[label] = dict(credit=v.tolist(),backed=a.round(5).tolist())
    with (ROOT/'fit.json.gz').open('xb') as f:
        d = dict(fits=fits,pins=src.pins(files),cpu=ref.job.cpu())
        f.write(gzip.compress(json.dumps(d,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    practice()
