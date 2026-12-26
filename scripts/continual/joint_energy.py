"""CL1329. One shared, response-conditioned joint motor, learned from hit energy."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import low_starts as data

ROOT = Path('artifacts/cl1329_joint_energy')
MODEL = ROOT/'fit.json'
GRAVITY = Path('artifacts/cl666_motion_frame/results.json')
G = -json.loads(GRAVITY.read_text())['symmetric'][0][3]


def change(w,h,ratio,incoming,body,origin,u,v):
    """No label for joint identity. All command features are in counts."""
    a = np.clip((body-.45)/.32,-1.5,1.5)
    p = u.mean(axis=1,keepdims=True)
    t = (h-4)/3
    b = np.tanh(1.8*t)
    r = (ratio-.57)/.1
    f = (incoming-2.)/.3
    x = (1.,t,b,r,f,p/18,(u-p)/10,v/8,a,a*b,a*t,origin/18,origin*b/18,r*b,f*b)
    desired = sum(w[:,i:i+1]*z for i,z in enumerate(x))
    return np.clip(np.floor(desired+.5),np.maximum(-8,v-7),np.minimum(8,v+7))


def act(r,w,ratio,shift=0.,mode='online'):
    p = np.array(r['params'])
    origin = p[111:114]
    time = r['h']+60*r['incoming']*(.57-r['ratio'])/G+shift
    body = np.array(r['response'])
    if body.ndim==2:
        body = body[:,:3].sum(axis=1)
    if mode=='crossed':
        body = body[[1,0,2]]
    if mode=='pooled':
        body = np.full(3,body.mean())
    if mode=='fixed':
        ratio = .55
    tape = np.asarray(r['commands'][0])
    out = np.broadcast_to(tape,(len(w),*tape.shape)).copy()
    u = np.zeros((len(w),3))
    v = u.copy()
    lo,hi = np.maximum(-34,-34-origin),np.minimum(34,34-origin)
    for i in range(r['length']):
        if time-i<-.5:
            break
        d = change(w,time-i,ratio,r['incoming'],body,origin,u,v)
        y = np.clip(u+d,lo,hi)
        out[:,i,1:4] = y+origin
        v,u = y-u,y
    out[:,i+int(time-i>=-.5):,1:4] = (u+origin)[:,None]
    return out


def reward(test,r,u,level):
    p = np.array(r['params'])
    p[109] = level
    hit = test(p,u)[:,1]
    v,z,x,t,_ = hit.T
    win = (v>.05)&(z>=.045)
    rough = np.diff(u[:,:12,1:4],n=2,axis=1,prepend=np.broadcast_to(p[111:114],(len(u),2,3)))
    y = (.30*win+(t>0)*(.27+np.clip(z/.065,0,1.3)+.16*np.clip(v/.28,-.25,1)
                         -.11*x/.076)-.004*(rough**2).mean(axis=(1,2)))
    return y,hit,win


def task(r,rng):
    e = rng.uniform(.49,.635)
    prior = e if rng.random()<.55 else rng.uniform(.48,.64)
    return r,e,float(np.clip(prior+rng.normal(0,.016),.42,.69)),rng.uniform(-.4,.4)


def evaluate(test,examples,w):
    scores,hits,ok = map(np.array,zip(*(reward(test,r,act(r,w,ratio,shift),level)
                                      for r,level,ratio,shift in examples)))
    return scores.mean(axis=0),hits[:,:,1].mean(axis=0),ok.sum(axis=0)


def main():
    start = process_time()
    rng = np.random.default_rng(132900)
    raw = json.loads(data.DATA.read_text())
    rows = [r for r in raw['rows'] if r['panel']=='original']
    mean = np.array([-5.,6.,5.,0.,0.,-7.,0.,4.,0.,0.,0.,0.,0.,0.,0.])
    sd = np.array([3.,3.,3.,2.,2.,3.,2.,2.,3.,3.,2.,2.,2.,2.,2.])
    best = mean.copy()
    bank = [best]
    with data.fork.runtime() as test:
        for i in range(32):
            w = mean+sd*rng.normal(size=(128,len(mean)))
            w[0],w[1] = best,mean
            y,_,_ = evaluate(test,[task(r,rng) for r in rows],w)
            elite = np.argsort(-y,kind='stable')[:14]
            best = w[elite[0]]
            mean = .20*mean+.80*w[elite].mean(axis=0)
            sd = np.maximum(.18,.30*sd+.70*w[elite].std(axis=0))
            bank.extend([mean,best])
        w = np.asarray(bank)
        y,z,n = evaluate(test,[task(r,rng) for _ in range(5) for r in rows],w)
        j = int(y.argmax())
    src = data.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',GRAVITY,src,*map(Path,json.loads(src.read_text())['pins'])}
    out = dict(w=w[j].tolist(),index=j,score=y.tolist(),rise=z.tolist(),wins=n.tolist(),
               training=[r['seed'] for r in rows],cpu=process_time()-start,pins={
               str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(out,allow_nan=False)+'\n')
    print(j,n[0],n[j],z[0],z[j],out['cpu'],w[j])


if __name__=='__main__':
    main()
