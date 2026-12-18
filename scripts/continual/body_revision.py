"""CL470. A public mid-movement readout from other launches' teaching corrections."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import effect_cloud as teacher
from .effect_cloud import worker,digest,_read,_write

ROOT = Path('artifacts/cl470_body_revision')
ROLES = ('original','sense','cue','mean','shuffled')


def feature(f,choice,u,history,limits):
    """Use only packets up to and including the tick preceding altered motion."""
    stop = round(60*f[2])-14
    assert len(history)==stop+1 and stop>0
    stride,lo,hi = limits[:,:5]
    start = np.asarray(history[0][3])[:5]
    target = start.copy()
    for row in u[:stop+14]:
        target = np.clip(target+stride*row,lo,hi)
    cue = np.r_[f,choice,target,u[stop+10:stop+14].mean(0)]
    _,_,q,ref = history[-1]
    q = np.asarray(q)[:5]
    age,x = next((i,v[1]) for i,v in enumerate(reversed(history)) if v[1] is not None)
    tracking = q-np.asarray(ref)[:5]
    delta = q-np.asarray(history[-2][2])[:5]
    return cue,np.r_[cue,x,age,tracking,delta]


class Ridge:
    def __init__(self,X,Y):
        self.center = X.mean(0)
        self.scale = np.maximum(.005,X.std(0))
        self.x = (X-self.center)/self.scale
        self.mean = Y.mean(0)
        self.weights = np.linalg.solve(self.kernel(self.x)+.5*np.eye(len(X)),Y-self.mean)

    def kernel(self,x):
        return np.exp(-.5*np.square(x[:,None]-self.x).mean(2))+x@self.x.T/x.shape[1]

    def read(self,x):
        z = self.mean+self.kernel(((x-self.center)/self.scale)[None])[0]@self.weights
        return z/max(1.,np.linalg.norm(z)/2.)


def fit(samples,omit):
    groups = [s for s in samples if s['row']['id']!=omit]
    anchors = [(s['row']['id'],s['row']['outcomes'][0]) for s in groups if s['row']['outcomes'][0]['stable']]
    y = np.stack([teacher.solve(s['row']['outcomes'],anchors,s['row']['id'])[0] for s in groups])
    cue,sense = (np.stack(v) for v in zip(*(s['features'] for s in groups),strict=True))
    return (Ridge(sense,y),Ridge(cue,y),Ridge(sense,np.random.default_rng(470).permutation(y)))


def features(r,u,obs,t,limits):
    stop = round(r['clock'])-14
    return feature(r['choice']['f'],r['choice']['key'],u,obs[t:t+stop+1],limits)


def prepare(files):
    # Never use online counterfactual labels. Restrict warmup to the fixed player.
    rows = []
    limits = worker.native.motor.Motor(False).limits
    for i in (2,3):
        path = worker.ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==h for k,h in d['pins'].items())
        for s,row in zip(worker.replay.cases(i,files),d['rows'],strict=True):
            cut,p,t,j,r,h = s
            assert p['card']['id']==row['id'] and row['leg']==j
            x = features(r,np.asarray(row['u'][0]),p['obs'],t,limits)
            rows.append(dict(features=x,row=row))
    assert len(rows)==84
    return rows


def revise(models,feature_pair):
    sense,cue,shuffled = models
    a,b = feature_pair
    return np.stack((sense.read(b),cue.read(a),sense.mean,shuffled.read(b)))


def run(slot):
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(teacher.__file__)}
    rows = prepare(files)
    log = []
    banks = {}
    def generate(u,player,p,t,r):
        uid = p['card']['id']
        if uid not in banks:
            banks[uid] = fit(rows,uid)
        x = features(r,u,p['obs'],t,player.limits)
        z = revise(banks[uid],x)
        log.append(z.tolist())
        return teacher.movement(u,r['clock'],player.limits[0,:5],z)
    write = worker._write
    def save(path,data):
        for p in files:
            data['pins'][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
        assert len(log)==len(data['rows'])
        write(path,dict(**data,coefficients=log))
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
