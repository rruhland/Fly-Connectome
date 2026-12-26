"""CL1397. Estimate the value of using a further flight of feedback."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import flight_drive_score as study
from .flight_drive import model, timing, fork, data

ROOT = Path('artifacts/cl1397_follow_value')
MODEL = ROOT/'policy.json'


def context(r,tape,start):
    j,t = start
    o = np.array(r['params'][111:114])
    old = tape[j-1,1:4] if j else o
    prev = tape[j-2,1:4] if j>=2 else o
    a = (model.body.feedback(r)-.45)/.32
    s = (r['update'][2]-.64)/.10
    x = (t-r['update'][1]-7.)/2.
    p = (old-o).mean()/24
    d = (old-prev).mean()/8
    b = a[1]-a[0]
    return np.array([1.,s,x,x*x,s*s,x*s,p,d,b,x*p,x*d,x*b,s*b,p*b,a[2]])


def pair(test,case,w):
    r,tape,start,strength = case
    p = r['params']
    u = np.concatenate([tape[None],study.fit.drive(w,r,tape,start)])
    out = test(p,study.fit.PRESSURE.internal(u,p[111],strength))
    v,z,x,t,_ = out[:,1:4].transpose(2,0,1)
    wins = np.cumprod((v>.05)&(z>=.045),axis=1)
    quality = (t>0)*(.10+np.clip(z/.06,0,1.7)-.19*x/.076)
    quality *= np.c_[np.ones(len(u)),.3+.7*wins[:,0],.2+.8*wins[:,1]]
    cost = model.costs(u,(r,p))
    score = wins@[1.,1.5,2.3]+quality.sum(axis=1)-cost@[.014,.0025,.004]
    return context(r,tape,start),score[1:]-score[0]


def main():
    started = process_time()
    rng = np.random.default_rng(139700)
    fit = json.loads(study.MODEL.read_text())
    w = np.array([study.fit.INITIAL,fit['w']])
    rows = model.motor.practice()
    with fork.runtime() as test:
        pairs = [pair(test,c,w) for _ in range(18) for r in rows if (c:=study.fit.sample(r,rng))]
    x,y = map(np.array,zip(*pairs))
    g = np.linalg.solve(x.T@x+np.diag([0.]+[32.]*(x.shape[1]-1)),x.T@y)
    p = x@g
    values = np.c_[np.zeros(len(y)),y]
    select = np.c_[np.zeros(len(y)),p].argmax(1)
    src = study.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    d = dict(training=fit['training'],period=fit['clock'],motor=fit['w'],decision=g.tolist(),
             n=len(pairs),outcomes=values.mean(0).tolist(),selected=float(values[np.arange(len(y)),select].mean()),
             decisions=np.bincount(select,minlength=3).tolist(),cpu=process_time()-started,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['n'],d['outcomes'],d['selected'],d['decisions'],d['cpu'])


if __name__=='__main__':
    main()
