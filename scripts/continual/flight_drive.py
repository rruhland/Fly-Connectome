"""CL1396. Use a predicted subsequent impact for direct joint credit."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import return_time as timing
from .return_time import model,data,fork

ROOT = Path('artifacts/cl1396_flight_drive')
MODEL = ROOT/'fit.json'
CLOCK = json.loads(timing.FILE.read_text())['weights']['eyes']
INITIAL = model.W[0].copy()
INITIAL[43] = 0.
PRESSURE = model.body.practice.pressure


def prepare(r,tape):
    row = timing.features(r,tape)
    if row is None:
        return
    j,x = row
    period = timing.predict(CLOCK,x)
    return j,r['update'][1]+period


def drive(w,r,tape,start):
    out = np.tile(tape,(len(w),1,1)).astype(float)
    if start is None:
        return out
    o = np.array(r['params'][111:114])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    j,t = start
    ratio = r['update'][2]
    origin = np.zeros(3)
    until = r['length']
    body = model.body.feedback(r)
    last = tape[j-1,1:4] if j>0 else o
    prev = tape[j-2,1:4] if j>1 else o
    u = np.tile(last-o,(len(w),1))
    v = np.tile(last-prev,(len(w),1))
    for i in range(j,until):
        h = t-i
        d = model.motor.change(w,h,ratio,r['incoming'],body,origin,u,v) if h>=-10 else np.zeros_like(u)
        step = model.demand(data.W,h,ratio,r['incoming'],.62,u,v,d)
        y = np.clip(u+step,lo,hi)
        out[:,i,1:4] = y+o
        u,v = y,y-u
    out[:,until:,1:4] = (o+u)[:,None]
    return out


def sample(r,rng):
    item,p,_,time,update,strength = model.body.practice.example(r,rng,'lively' if rng.random()<.76 else 'weak')
    if update is None:
        return
    length = min(len(item['commands'][0]),int(rng.integers(23,36)))
    a = model.body.feedback(item)+rng.normal(0,.04,3)
    if rng.random()<.17:
        a = np.array([.64,.64,.68])
    row = dict(item,params=p,lock=0,time=time,update=update,length=length,response=a)
    tape = timing.play(row)
    start = prepare(row,tape)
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
        total += reward[:,2]*(.1+.25*wins[:,0]+.95*wins[:,1])-cost@[.009,.001,.002]
        hits += wins
        quality += z
    return total/len(examples),hits,quality*1000/len(examples)


def train():
    start = process_time()
    rows = model.motor.practice()
    rng = np.random.default_rng(139600)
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
        rng = np.random.default_rng(139601)
        cases = batch(np.tile(np.arange(len(rows)),6))
        score,n,q = evaluate(test,np.array(bank),cases)
        j = int(score.argmax())
    files = {ROOT/'PROTOCOL.md',Path(__file__),timing.FILE,*map(Path,json.loads(timing.FILE.read_text())['pins'])}
    result = dict(w=bank[j].tolist(),clock=CLOCK,index=j,n=len(cases),counts=n[[0,j]].tolist(),rise=q[[0,j]].tolist(),
                  score=score[[0,j]].tolist(),training=[r['seed'] for r in rows],cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['index'],result['counts'],result['rise'],result['cpu'])


if __name__=='__main__':
    train()
