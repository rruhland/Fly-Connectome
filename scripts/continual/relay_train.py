"""CL1325. Derivative-free fit of a two-hit feedback law from measured flight revisions."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import pair_window as win

ROOT = Path('artifacts/cl1325_relay_lift')
MODEL = ROOT/'fit.json'


def features(h,prior,pos,v):
    centers = np.arange(-10,5,2)
    phase = np.exp(-.5*((h-centers)/1.7)**2)
    return (phase,(prior-.65)/.10,pos.mean(axis=1,keepdims=True),v.mean(axis=1,keepdims=True))


def change(w,h,prior,pos,v):
    bell,a,p,b = features(h,prior,pos,v)
    shared = (w[:,:8]@bell+a*(w[:,8:16]@bell))[:,None]
    raw = (shared+w[:,16:17]*p/20+w[:,17:18]*b/8+w[:,18:19]*(pos-p)/8+
           w[:,19:20]*(v-b)/5+w[:,20:23])
    return np.clip(np.floor(raw+.5),np.maximum(-8,v-7),np.minimum(8,v+7))


def actions(r,w):
    o = np.array(r['params'][111:114],int)
    u = np.broadcast_to(r['commands'][0],(len(w),len(r['commands'][0]),5)).copy()
    k = r['start']
    pos = u[:,k-1,1:4]-o
    v = pos+o-u[:,k-2,1:4]
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    for j in range(k,r['length']):
        h = r['time']-j
        if h < -9:
            break
        d = change(w,h,r['ratio'],pos,v)
        z = np.clip(pos+d,lo,hi)
        u[:,j,1:4] = z+o
        v,pos = z-pos,z
    u[:,j+int(h>=-9):,1:4] = o+pos[:,None]
    return u


def evaluate(tests,r,u):
    score,count = [],[]
    for test in tests:
        v,z,x,t,_ = test(r['params'],u)[:,1:3].transpose(2,0,1)
        n = np.cumprod((v>.05)&(z>=.045),axis=1)
        quality = (t>0)*(.16+.2*np.clip(z/.06,0,1)+.25*np.clip(v/.20,-.5,1)-.18*x/.076)
        score.append(1.1*n[:,0]+n[:,1]+quality.sum(axis=1))
        count.append(n.sum(axis=1))
    smooth = np.diff(u[:,r['start']-2:r['length'],1:4],n=2,axis=1)
    reward = .5*np.mean(score,axis=0)+.5*np.min(score,axis=0)-.008*(smooth*smooth).mean(axis=(1,2))
    return reward,np.array(count).T


def rows(d):
    for r in d['rows']:
        k,e = next((k,t) for k,t in enumerate(r['effects']) if t['n'])
        if e['ratio']<=.65:
            continue
        assert k>=2 and e['n']==1
        yield dict(r,start=k,time=e['request']['time']*30-15-r['params'][107])


def main():
    start = process_time()
    d = json.loads(win.DATA.read_text())
    training = list(rows(d))
    rng = np.random.default_rng(1325001)
    # Exploration centered on limited oscillation and zero differential effort.
    mean = np.r_[-3,-6,-4,4,6,3,-5,-4,np.zeros(8),-1,1,-1,0,0,0,0]
    scale = np.r_[np.full(8,4.),np.full(8,2.),2.,2.,1.,1.,1.,1.,1.]
    top,best,history = -np.inf,mean.copy(),[]
    with ExitStack() as stack:
        tests = win.shocks(stack)
        for epoch in range(28):
            w = mean+scale*rng.normal(size=(96,len(mean)))
            w[0],w[1] = best,mean
            scores,counts = map(np.array,zip(*(evaluate(tests,r,actions(r,w)) for r in training)))
            y = scores.mean(axis=0)
            elite = np.argsort(-y,kind='stable')[:12]
            j = elite[0]
            if y[j]>top:
                top,best = float(y[j]),w[j].copy()
            mean = .25*mean+.75*w[elite].mean(axis=0)
            scale = np.maximum(.17,.35*scale+.65*w[elite].std(axis=0))
            history.append([top,int((counts[:,j,0]==2).sum()),int((counts[:,j].min(axis=1)==2).sum())])
        details = []
        for r in training:
            u = np.concatenate([r['commands'][:1],actions(r,best[None])])
            score,n = evaluate(tests,r,u)
            details.append(dict(seed=r['seed'],score=score.tolist(),runs=n.tolist()))
    files = {Path(__file__),ROOT/'PROTOCOL.md',win.DATA,win.ROOT/'results.json',Path(win.__file__),
             *map(Path,d['pins'])}
    result = dict(weights=best.tolist(),history=history,training=details,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(history[-1],result['cpu'])


if __name__=='__main__':
    main()
