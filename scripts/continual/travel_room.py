"""CL1405. Learn a preferred workspace for the existing joint readout."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import reference_room as room
from .reference_room import train,model,source,fork,PRIOR

ROOT = Path('artifacts/cl1405_travel_room')
MODEL = ROOT/'fit.json'
N = 16


def interval(w,a,speed,ratio,lo,hi):
    x = np.clip((a-.45)/.32,-1.5,1.5)
    s = np.clip((ratio-.61)/.09,-2.,2.)
    f = np.clip((speed-2.1)/.35,-2.,2.)
    def side(b,extent):
        signal = b[:,0:1]+s*b[:,1:2]+f*b[:,2:3]+x*(b[:,3:4]+s*b[:,4:5])
        signal += b[:,5:6]*(x[0]-x[1])+b[:,6:7]*(extent-25)/9
        # Continuous desired travel and braking slope for each direction.
        return np.clip(signal,8.,42.),np.clip(b[:,7:8],.35,2.)
    return side(w[:,:8],-lo),side(w[:,8:],hi)


def direct(w,r,limits,known=True):
    p = np.array(r['params'])
    o = p[111:114]
    tape = np.array(r['commands'][0],float)
    out = np.broadcast_to(tape,(len(w),*tape.shape)).copy()
    lo,hi = limits
    time,ratio = r['time'],.55
    start = train.fit.prepare(r,tape)
    a = model.body.feedback(r)
    def ranges():
        return interval(w,a,r['incoming'],ratio,*(limits if known else (-25.,25.)))
    (left,lrate),(right,rrate) = ranges()
    u = v = np.zeros((len(w),3))
    for j in range(r['lock'],r['length']):
        if r['update'] and j==r['update'][0]:
            _,time,ratio = r['update']
            (left,lrate),(right,rrate) = ranges()
        later = start and j>=start[0]
        h = (start[1] if later else time)-j
        d = model.motor.change(train.NEXT if later else model.W,h,ratio,r['incoming'],a,
                               train.ZERO,u,v) if h>=-10 else np.zeros_like(u)
        step = (train.base.gradual if later else train.base.base)(train.fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
        accel = 4 if later else 7
        step = np.clip(step,-np.maximum(0.,(left+u)*lrate),np.maximum(0.,(right-u)*rrate))
        step = np.clip(np.floor(step+.5),np.maximum(-8,v-accel),np.minimum(8,v+accel))
        y = np.clip(u+step,lo,hi)
        out[:,j,1:4] = y+o
        u,v = y,y-u
    out[:,r['length']:,1:4] = (u+o)[:,None]
    return out


def sample(r,rng):
    row = train.sample(r,rng)
    o = row['params'][111:114]
    k = rng.choice(['original','original','center','random'])
    if k=='random':
        low,high = rng.integers(14,35,size=(2,1))
        limits = (-low,high)
    else:
        limits = room.edges(o,k)
    return row,limits


def grade(test,w,examples,known):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),3),int)
    for r,limits in examples:
        p = r['params']
        u = direct(w,r,limits,known)
        v,z,x,t,_ = test(p,train.PRESSURE.internal(u,p[111],r['pressure']))[:,1:4].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        quality = (t>0)*(.18+np.clip(z/.06,0,1.5)+.22*np.clip(v/.24,-.5,1.)-.26*x/.076)
        total += wins@[1.5,1.8,2.4]+quality[:,0]+quality[:,1]*(.5+.7*wins[:,0])+quality[:,2]*(.2+wins[:,1])
        total -= model.costs(u,(r,p))@[.023,.002,.004]
        hits += wins
    return total/len(examples),hits


BASE = np.tile([42.,0.,0.,0.,0.,0.,0.,1.],2)


def optimize(known):
    t = process_time()
    rng = np.random.default_rng(140500)
    rows = train.practice()
    center = np.tile([23.,0.,0.,0.,0.,0.,0.,1.],2)
    scale = np.tile([5.,3.,2.,3.,1.5,2.,3.,.35],2)
    bank = [BASE]
    best = center
    with fork.runtime() as test:
        for _ in range(28):
            cases = [sample(rows[i],rng) for i in rng.choice(len(rows),28,replace=False)]
            w = center+scale*rng.normal(size=(80,N))
            w[0],w[1],w[2] = BASE,center,best
            score,_ = grade(test,w,cases,known)
            elite = w[np.argsort(-score,kind='stable')[:10]]
            center = .25*center+.75*elite.mean(0)
            scale = np.maximum(.10,.45*scale+.55*elite.std(0))
            best = elite[0]
            bank.extend([center,best])
        rng = np.random.default_rng(140501)
        y,h = grade(test,np.array(bank),[sample(r,rng) for _ in range(5) for r in rows],known)
        j = int(y.argmax())
    print(known,j,h[[0,j]].tolist(),flush=True)
    return dict(w=bank[j].tolist(),index=j,hits=h[[0,j]].tolist(),scores=y[[0,j]].tolist(),cpu=process_time()-t)


def main():
    t = process_time()
    src = room.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins'])}
    with ProcessPoolExecutor(2) as pool:
        policies = dict(zip(('known','blind'),pool.map(optimize,[True,False]),strict=True))
    data = dict(policies=policies,training=[r['seed'] for r in train.practice()],
                cpu=process_time()-t+sum(p['cpu'] for p in policies.values()),
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
