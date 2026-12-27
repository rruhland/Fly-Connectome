"""CL1667. Learn the value of having a choice later, via matched motor outcomes."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import departure_motion as motor
from .departure_motion import run, train, src, ref, law, fork

ROOT = Path("artifacts/cl1667_motor_recourse")
A, B = 21, 101
EARLY = [8., 5., 2.]
LATE = [3., 0., -3., -6., -9., -12.]
MODES = ('carrier','flex','commit','early','late','reset','fixed')


def repertoire():
    """Antithetic perturbations in direct rate space. No motion templates."""
    rng = np.random.default_rng(166700)
    def draw(n,k):
        x = rng.normal(size=((n-1)//2,k))
        d = ((x + .65*rng.normal(size=(len(x),1))) *
             rng.uniform(2.,8.,size=(len(x),1)))
        return np.vstack([np.zeros(k),d,-d])
    return draw(A,len(EARLY)),draw(B,len(LATE))


def basis(h,times):
    b = np.exp(-.5*((np.array(h)[:,None]-times)/1.6)**2)
    return b/np.maximum(1.,b.sum(1,keepdims=True))


def cues(e,body):
    """Body at permission and only the marks available by revision."""
    if not e['frames']:
        return None,None
    t = e['frames'][0]
    o = t['opening']
    first = np.array([np.mean(e['origin'])/7., t['choice']['originalH']/1.15,
                      (o['rise']/o['ratio'])/.29, np.mean(body)/.18])
    if e['cut']==e['stop']:
        return first,None
    track = []
    for t in e['frames'][:e['cut']-e['r']['start']+1]:
        side = motor.lateral(track,t['obs'],o['time']-2*o['rise']/motor.G)
    c = t['choice']
    return first,np.r_[first*.8,c['ratio']/.091,c['originalH']/1.65,side[:2]*.86]


def kernel(obs,target):
    d = np.sum((np.asarray(obs)-target)**2,axis=-1)
    return np.exp(-.5*(d-d.min()))


def rates(e,a,b):
    x = np.broadcast_to(e['x'],(len(a),*e['x'].shape)).copy()
    if len(e['frames']):
        h = [f['choice']['originalH'] for f in e['frames']]
        k = e['cut']-e['r']['start']
        x[:,:k,2::11] += (a@basis(h[:k],EARLY).T)[:,:,None]
        x[:,k:,2::11] += (b@basis(h[k:],LATE).T)[:,:,None]
    return x


def value(e,y,u):
    n = run.fit.prev.count(y,e['deadline'])
    v,z,d,t = np.moveaxis(y[:,1:4,:4],-1,0)
    valid = (t>0)&(t<e['deadline'])
    lift = np.minimum((v-.05)/.10,(z-.045)/.030)
    reach = np.clip(1.-d/.076,-1.,1.)
    m = np.where(valid,.55*np.clip(lift,-1.,1.)+.4*reach,
                 -.6+np.where(d>0,.6*reach,-.6))
    acc = np.diff(u[:,e['r']['start']-2:e['stop']+1,1:4],n=2,axis=1)
    reward = (3.8*n-.95*np.maximum(0,n[0]-n)-1.8*((n[0]>0)&(n==0))
              +.7*m[:,0]+1.4*(n>0)*m[:,1]+.7*(n>=2)*m[:,2]
              -.036*np.mean(acc*acc,axis=(1,2)))
    return reward,n


def backwards(seeds,x,values):
    # Cross-fit the achievable continuation. Max inside the expectation over
    # later observations is the change relative to commitment at activation.
    seeds = np.asarray(seeds)
    cv = []
    for seed,t in zip(seeds,x,strict=True):
        w = kernel(x,t)*(seeds!=seed)
        cv.append(np.einsum("i,ijk->jk",w/w.sum(),values))
    cv = np.array(cv)
    best = np.argmax(cv,axis=-1)
    realized = np.take_along_axis(values,best[:,:,None],axis=-1)[:,:,0]
    return .5*realized+.5*cv.max(-1)


def practice(play,sim,files):
    early,late = repertoire()
    batch = A*B
    x,y,seeds,labels,hits = [],[],[],[],[]
    for history in train.histories(files,False):
        memories = [run.start(1),run.start(1)]
        for e in history:
            # Retain a paired, representative incoming memory (carrier history).
            # Every counterfactual updates its own response during the drop.
            a = np.repeat(early,B,axis=0)
            b = np.tile(late,(A,1))
            inputs = rates(e,a,b)
            estimates,counts,prior = [],[],[]
            for arm,m in enumerate(memories):
                p = motor.response(e,arm)
                prior.append(m[0,:24].reshape(3,8)[:,:3].sum(1))
                local = np.repeat(m,batch,axis=0)
                u,_ = play(p,e,inputs,local)
                m[:] = local[:1]
                motor.check_commands(e,u)
                v,n = value(e,sim(p,u,e['setup']),u)
                estimates.append(v)
                counts.append(n)
            t,r = cues(e,np.mean(prior,axis=0))
            assert t is not None and r is not None
            x.append(t)
            y.append(r)
            seeds.append(e['r']['seed'])
            v = .68*np.mean(estimates,axis=0)+.32*np.min(estimates,axis=0)
            labels.append((v-v[0]).reshape(A,B))
            hits.append(np.array(counts).reshape(2,A,B))
        print(len(x),ref.job.cpu(),flush=True)
    assert len(x)==56
    v = np.round(labels,4)
    backed = backwards(seeds,y,v)
    return dict(early=early.tolist(),late=late.tolist(),start=np.array(x).tolist(),
        revision=np.array(y).tolist(),credit=v.tolist(),backed=np.round(backed,5).tolist(),
        seeds=seeds,hits=np.array(hits).tolist())


def fit():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(motor.__file__),motor.GFILE,
          Path(train.__file__),Path(train.alt.__file__),Path(motor.check_commands.__code__.co_filename),
          *run.sources()]
    with patch.object(law,'source',lambda _:motor.source()),run.runtime() as play,law.runtime(fork) as sim:
        model = practice(play,sim,files)
    with (ROOT/'fit.json.gz').open('xb') as f:
        result = dict(model,pins=src.pins(files),cpu=ref.job.cpu())
        f.write(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    fit()
