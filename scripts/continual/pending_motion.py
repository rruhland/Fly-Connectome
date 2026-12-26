"""CL1403. Learn direct pre-impact corrections from incoming joint motion."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import gradual_drive as base, strike_forecast_error as source
from .gradual_drive import model, timing, fork, fit, PRESSURE

ROOT = Path('artifacts/cl1403_pending_motion')
MODEL = ROOT/'fit.json'
PRIOR = source.arm.Profile().model.w.reshape(3,8)
NEXT = np.array(json.loads(base.MODEL.read_text())['w'])[None]
ZERO = np.zeros(3)
N = 18


def practice():
    desk = model.motor.desk
    more = {}
    for g in range(4):
        for r in desk.run.play.sim.play.read(desk.run.path(g)):
            if r['role']=='nearest' and r['offer']<8:
                t = next(t for t in r['trace'] if t['started'])
                more[r['seed']] = np.array(t['readout']['weights'])[:,:8]
    rows = model.motor.practice()
    for r in rows:
        kernel = more.get(r['seed'],np.array(r['response']))
        assert kernel.shape==(3,8)
        np.testing.assert_allclose(kernel[:,:3].sum(1),model.body.feedback(r))
        r['kernel'] = kernel
    return rows


def sample(r,rng):
    item,p,_,time,update,pressure = model.body.practice.example(r,rng,'mixed')
    length = min(len(item['commands'][0]),int(rng.integers(19,39)))
    kernel = PRIOR if rng.random()<.17 else r['kernel']+rng.normal(0,.018,(3,8))
    return dict(item,params=p,lock=0,time=time,update=update,length=length,kernel=kernel,
                response=kernel[:,:3].sum(1),pressure=pressure)


def adjust(w,h,ratio,speed,a,u,v,pending):
    """The same weights apply to each axis. No input for the true setup."""
    joint = np.clip((a-.45)/.32,-1.5,1.5)
    t = np.tanh((h-3)/2.5)
    s = np.clip((ratio-.61)/.09,-2.,2.)
    f = np.clip((speed-2.1)/.35,-2.,2.)
    q = pending/12
    b = q.mean(axis=1,keepdims=True)
    p = u.mean(axis=1,keepdims=True)
    x = (1.,s,f,t,t*s,t*f,joint,joint*t,v/8,p/18,(u-p)/10,t*v/8,q,b,q*t,b*t,q*joint,b*s)
    return np.clip(sum(w[:,i:i+1]*z for i,z in enumerate(x)),-3.,3.)


def play(w,r,prediction):
    tape = np.array(r['commands'][0],float)
    out = np.broadcast_to(tape,(len(w),*tape.shape)).copy()
    o = np.array(r['params'][111:114])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    u = v = np.zeros((len(w),3))
    recent = np.zeros((len(w),7,3))
    response = prediction[:,1:]+np.pad(prediction[:,2:],((0,0),(0,1)))
    time,ratio,update = r['time'],.55,r['update']
    start = fit.prepare(r,tape)
    a = model.body.feedback(r)
    for j in range(r['lock'],r['length']):
        follow = start and j>=start[0]
        if update and j==update[0]:
            _,time,ratio = update
        h = (start[1] if follow else time)-j
        if h>=-10:
            d = model.motor.change(NEXT if follow else model.W,h,ratio,r['incoming'],a,ZERO,u,v)
            if not follow:
                pending = (recent*response.T).sum(1)
                correction = adjust(w,h,ratio,r['incoming'],a,u,v,pending)
                d = np.clip(np.floor(d+correction+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        else:
            d = np.zeros_like(u)
        step = (base.gradual if follow else base.base)(fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
        y = np.clip(u+step,lo,hi)
        out[:,j,1:4] = y+o
        u,v = y,y-u
        recent[:,1:] = recent[:,:-1].copy()
        recent[:,0] = v
    out[:,r['length']:,1:4] = (u+o)[:,None]
    return out


def evaluate(test,w,examples):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),3),int)
    for r in examples:
        p = r['params']
        u = play(w,r,r['kernel'])
        v,z,x,t,_ = test(p,PRESSURE.internal(u,p[111],r['pressure']))[:,1:4].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        reward = (t>0)*(.2+np.clip(z/.06,0,1.5)+.22*np.clip(v/.24,-.5,1.)-.26*x/.076)
        total += wins@[1.5,1.8,2.4]+reward[:,0]+reward[:,1]*(.5+.7*wins[:,0])+reward[:,2]*(.2+wins[:,1])
        total -= model.costs(u,(r,p))@[.023,.002,.004]
        hits += wins
    return total/len(examples),hits


def train(label):
    t = process_time()
    rows = practice()
    rng = np.random.default_rng(140300)
    center = best = np.zeros(N)
    bank = [center]
    scale = np.full(N,.62)
    with fork.runtime() as test:
        for _ in range(30):
            batch = [sample(rows[i],rng) for i in rng.choice(len(rows),26,replace=False)]
            w = center+scale*rng.normal(size=(72,N))
            w[0],w[1],w[2] = center,best,bank[0]
            if label=='direct':
                w[:,12:] = 0.
            score,_ = evaluate(test,w,batch)
            elite = w[np.argsort(-score,kind='stable')[:10]]
            center = .25*center+.75*elite.mean(0)
            best = elite[0]
            scale = np.maximum(.10,.5*scale+.5*elite.std(0))
            bank.extend([center,best])
        rng = np.random.default_rng(140301)
        cases = [sample(r,rng) for _ in range(5) for r in rows]
        score,hits = evaluate(test,np.array(bank),cases)
        j = int(score.argmax())
        print(label,j,score[[0,j]],hits[[0,j]],flush=True)
    return dict(w=bank[j].tolist(),index=j,score=score[[0,j]].tolist(),
                hits=hits[[0,j]].tolist(),cpu=process_time()-t)


def main():
    t = process_time()
    src = source.ROOT/'results.json'
    files = {src,Path(__file__),ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    rows = practice()
    names = ('direct','pending')
    with ProcessPoolExecutor(2) as pool:
        trained = dict(zip(names,pool.map(train,names),strict=True))
    result = dict(trained=trained,training=[r['seed'] for r in rows],
                  cpu=sum(q['cpu'] for q in trained.values())+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
