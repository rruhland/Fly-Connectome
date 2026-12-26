"""CL1398. Learn how to follow through while limiting changes of velocity."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import flight_drive as fit, flight_drive_score as screen

ROOT = Path('artifacts/cl1398_gradual_drive')
MODEL = ROOT/'fit.json'
base = fit.model.demand


def gradual(w,h,ratio,incoming,prior,u,v,d):
    step = base(w,h,ratio,incoming,prior,u,v,d)
    return np.clip(step,v-4,v+4)


def drive(w,r,tape,start):
    with patch.object(fit.model,'demand',gradual):
        return original(w,r,tape,start)


original = fit.drive

from .flight_drive import fork, model, INITIAL, CLOCK, PRESSURE, timing
from time import process_time
from hashlib import sha256
import json


def sample(r,rng):
    item,p,_,time,update,strength = model.body.practice.example(r,rng,'lively' if rng.random()<.76 else 'weak')
    if update is None:
        return
    length = min(len(item['commands'][0]),int(rng.integers(24,47)))
    a = model.body.feedback(item)+rng.normal(0,.04,3)
    if rng.random()<.17:
        a = np.array([.64,.64,.68])
    row = dict(item,params=p,lock=0,time=time,update=update,length=length,response=a)
    tape = timing.play(row)
    start = fit.prepare(row,tape)
    if start:
        return row,tape,start,strength


def evaluate(test,w,examples):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),3),int)
    quality = np.zeros((len(w),3))
    for r,tape,start,strength in examples:
        p = r['params']
        u = drive(w,r,tape,start)
        v,z,x,t,_ = test(p,PRESSURE.internal(u,p[111],strength))[:,1:4].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        reward = (t>0)*(.22+np.clip(z/.060,0,1.8)+.28*np.clip(v/.24,-.6,1.)-.27*x/.076)
        cost = model.costs(u,(r,p))
        total += wins@[1.,1.6,2.7]+reward[:,0]+reward[:,1]*(.5+.8*wins[:,0])
        total += reward[:,2]*(.1+.25*wins[:,0]+.95*wins[:,1])-cost@[.030,.003,.006]
        hits += wins
        quality += z
    return total/len(examples),hits,quality*1000/len(examples)


def train():
    start = process_time()
    rows = model.motor.practice()
    rng = np.random.default_rng(139800)
    bank = [INITIAL]
    center = INITIAL.copy()
    best = center
    scale = np.r_[np.full(10,3.8),np.full(30,1.6),1.5,1.,1.2,0.]
    def batch(indices):
        return [item for i in indices if (item:=sample(rows[i],rng))]
    with fork.runtime() as test:
        for _ in range(45):
            cases = batch(rng.choice(len(rows),28,replace=False))
            w = center+scale*rng.normal(size=(88,len(center)))
            w[0],w[1] = best,center
            score,n,q = evaluate(test,w,cases)
            elite = w[np.argsort(-score,kind='stable')[:11]]
            best = elite[0]
            center = .25*center+.75*elite.mean(axis=0)
            scale = np.maximum(.13,.5*scale+.5*elite.std(axis=0))
            scale[-1] = 0.
            bank.extend([best,center])
        rng = np.random.default_rng(139801)
        cases = batch(np.tile(np.arange(len(rows)),6))
        score,n,q = evaluate(test,np.array(bank),cases)
        j = int(score.argmax())
    files = {ROOT/'PROTOCOL.md',Path(__file__),(screen.ROOT/'results.json'),*map(Path,json.loads((screen.ROOT/'results.json').read_text())['pins'])}
    result = dict(w=bank[j].tolist(),clock=CLOCK,index=j,n=len(cases),counts=n[[0,j]].tolist(),rise=q[[0,j]].tolist(),
                  score=score[[0,j]].tolist(),training=[r['seed'] for r in rows],cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['index'],result['counts'],result['rise'],result['cpu'])



if __name__=='__main__':
    train()
    with patch.multiple(screen,ROOT=ROOT,MODEL=MODEL),patch.object(fit,'drive',drive):
        screen.main()
