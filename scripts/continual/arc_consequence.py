"""CL1663. Learn the pitch consequences of a forecast before renewed contact."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import arc_belief_score as eye, departure_motion as motor
from .departure_motion import src, train, run, ref, law, fork

ROOT = Path('artifacts/cl1663_arc_consequence')
MODES = ('none','reset','carry','axes','wrong','frozen','mean')
WIDTH = 4*4
CENTERS = np.array([5.,2.,-1.,-4.])


def attach(e,case,mode):
    z = np.zeros((len(e['frames']),WIDTH))
    e['features'][mode] = z
    if mode=='none' or 'decisions' not in case:
        return
    t0 = e['frames'][0]['obs']['now']
    for i,t in enumerate(e['frames']):
        ms = 1000*(t['obs']['now']-t0)
        k = sum(dt<=ms+1.e-7 for dt in case['receipts'])-1
        if k<0:
            continue
        h = t['choice']['originalH']
        b = np.exp(-.5*((h-CENTERS)/1.55)**2)
        d,y = case['decisions'][k][mode]
        a = np.clip(d/1.6,-1.5,1.5)
        v = np.clip((y-5.)/2.,-1.5,1.5)
        z[i] = (b[:,None]*[a,v,abs(a),a*v]).ravel()


def vision(episode,rows,prior):
    cases = []
    for e,r in zip(episode,rows,strict=True):
        assert r['seed']==e['r']['seed']
        marks,origin = eye.view.frames(r)
        c = eye.case(r['seed'],marks)
        if 'x' in c:
            assert abs(e['frames'][0]['obs']['now']-origin)<1.e-8
            j,_ = eye.model.anchor(marks)
            c['receipts'] = [m.read for m in marks[j:j+3]]
        cases.append(c)
    for e,c in zip(episode,eye.stream(cases,prior),strict=True):
        e['features'] = {}
        for mode in MODES:
            attach(e,c,mode)


def histories(files,prior,kind):
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    if kind=='switch':
        from . import delayed_reach as past
        files.extend((Path(past.__file__),Path(past.exchange.__file__),Path(past.src.__file__)))
        for g in range(4):
            path = past.src.path(g,'carry')
            files.append(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
            batch = [run.example(r,z,kind,True,w) for r,z in zip(past.capture(g),rows,strict=True)]
            for e in batch:
                p = np.array(e['r']['params'])
                e.update(p=[p],setup=law.calibration('constant',p[109],2.,0.))
            vision(batch,rows,prior)
            yield batch
        return
    screen = kind!='practice'
    for e,(panel,_,path) in zip(train.histories(files,screen),run.fit.prev.batches(files,screen),strict=True):
        assert panel==e[0]['panel']
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        vision(e,rows,prior)
        yield e


def adjust(e,w,modes):
    x = np.broadcast_to(e['x'],(len(w),*e['x'].shape)).copy()
    if len(modes)==1:
        value = w@e['features'][modes[0]].T
    else:
        value = np.stack([e['features'][k]@v for k,v in zip(modes,w,strict=True)])
    x[:,:,2::11] += np.clip(value[:,:,None],-6.,6.)
    return x


def trial(play,sim,data,w):
    reward,totals = [],[]
    for hist in data:
        states = [run.start(len(w)) for _ in range(4)]
        for e in hist:
            x = adjust(e,w,['carry'])
            responses = []
            for j,m in enumerate(states):
                p = motor.response(e,j)
                u,_ = play(p,e,x,m)
                responses.append(motor.reward(e,sim(p,u,e['setup']),u))
            v,n = map(np.stack,zip(*responses))
            reward.append(.7*v.mean(0)+.3*v.min(0)-.9*((n[:,:1]>0)&(n==0)).sum(0))
            totals.append(n)
    return np.mean(reward,axis=0),np.stack(totals)


def search(play,sim,data):
    best = center = np.zeros(WIDTH)
    scale = np.tile([2.5,2.,1.,1.],4)
    rng = np.random.default_rng(166300)
    trace = []
    for epoch in range(24):
        d = rng.normal(size=(10,WIDTH))*scale
        w = np.vstack([np.zeros(WIDTH),best,center,center+d,center-d])
        v,n = trial(play,sim,data,w)
        elites = np.argsort(-v,kind='stable')[:5]
        best = w[elites[0]].copy()
        center = .2*center+.8*w[elites].mean(0)
        scale = np.maximum(.22,.56*scale+.44*w[elites].std(0))
        j = elites[0]
        trace.append(dict(epoch=epoch,score=v[j],old=v[0],hits=n.sum((0,1))[[0,j]].tolist(),
            pairs=(n>=2).sum((0,1))[[0,j]].tolist(),lost=int(np.maximum(0,n[:,:,0]-n[:,:,j]).sum()),
            cpu=ref.job.cpu()))
        if epoch%6==5:
            print(trace[-1],flush=True)
    return dict(w=best.tolist(),trace=trace)


def setup():
    f = eye.ROOT/'fit.json'
    files = [f,Path(eye.__file__),Path(eye.model.__file__),Path(__file__),ROOT/'PROTOCOL.md',
             Path(train.__file__),Path(train.alt.__file__),Path(motor.__file__),*run.sources()]
    prior = eye.model.Prior(*(np.array(v) for v in json.loads(f.read_bytes())['prior'].values()))
    return files,prior


def practice():
    files,prior = setup()
    data = list(histories(files,prior,'practice'))
    assert sum(map(len,data))==56
    with patch.object(law,'source',lambda _:motor.source()),run.runtime() as play,law.runtime(fork) as sim:
        result = search(play,sim,data)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(result,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    practice()
