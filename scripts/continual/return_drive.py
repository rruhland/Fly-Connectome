"""CL1385. Learn a smooth transition between joint motion and recovery."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import response_choice as base
from .response_choice import fit
from . import group_response as body

ROOT = Path('artifacts/cl1385_return_drive')
MODEL = ROOT/'fit.json'
W = np.array(base.run.policy()['motor']['one'])[None]
motor = body.practice.parent.prior


def demand(w,h,ratio,incoming,prior,u,v,d,cut=None):
    # u and v are displacement and last increment from the public reference.
    memory = np.clip((prior-.62)/.11,-1.,1.)
    z = w[:,0]+w[:,1]*h+w[:,2]*np.clip((ratio-.61)/.09,-2,2)
    z += w[:,3]*(incoming-2.1)/.35+w[:,4]*memory
    blend = 1/(1+np.exp(-np.clip(z,-35.,35.)))[:,None]
    if cut is not None:
        blend = np.where(np.isnan(cut[:,None]),blend,cut[:,None])
    recovery = -w[:,5:6]*u+w[:,6:7]*v-w[:,7:8]*u.mean(1,keepdims=True)
    desired = blend*d+(1-blend)*recovery
    return np.clip(np.floor(desired+.5),np.maximum(-8,v-7),np.minimum(8,v+7))


def act(w,case,prior,control=False):
    r,p,ratio,time,update,_ = case
    o = np.array(p[111:114])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    tape = r['commands'][0]
    result = np.broadcast_to(tape,(len(w),len(tape),5)).copy()
    u = v = np.zeros((len(w),3))
    lock = r.get('lock',0)
    a = body.feedback(r)
    for j in range(lock,r['length']):
        if update and j==update[0]:
            _,time,ratio = update
        h = time-j
        d = motor.change(W,h,ratio,r['incoming'],a,o,u,v) if h>=-10 else np.zeros_like(u)
        cut = np.array([1.,np.nan,np.nan,np.nan,float(j-lock<8)]) if control else None
        y = np.clip(u+demand(w,h,ratio,r['incoming'],prior,u,v,d,cut),lo,hi)
        result[:,j,1:4] = y+o
        v,u = y-u,y
    result[:,r['length']:,1:4] = (u+o)[:,None]
    return result


def example(r,rng):
    k,cue,case = fit.example(r,rng)
    if rng.random()<.18:
        cue = 1.24-cue
    return k,cue,case


def costs(u,case):
    r,p,*_ = case
    j = r.get('lock',0)
    q = u[:,j:r['length'],1:4]-p[111:114]
    v = np.diff(q,axis=1,prepend=np.zeros((len(q),1,3)))
    a = np.diff(v,axis=1,prepend=np.zeros((len(q),1,3)))
    return np.column_stack([(a*a).mean((1,2)),abs(v[:,8:]).sum((1,2))/3.,abs(q[:,-1]).mean(1)])


def evaluate(w,tests,cases):
    total = np.zeros(len(w))
    counts = np.zeros((len(w),3),int)
    motion = np.zeros_like(counts,float)
    for k,cue,case in cases:
        r,p,_,_,_,shoulder = case
        u = act(w,case,cue)
        out = tests[k](p,body.practice.pressure.internal(u,p[111],shoulder))
        runs = base.power(out)
        wins = runs[:,None]>np.arange(3)
        cost = costs(u,case)
        v,z,x,t,_ = out[:,1:4].transpose(2,0,1)
        quality = (t>0)*(.24+.65*np.clip(z/.055,0.,1.25)+.19*np.clip(v/.25,-.4,1.)-.28*x/.076)
        total += wins@[1.25,1.65,2.]+quality[:,0]+quality[:,1]*(.2+.8*wins[:,0])+quality[:,2]*wins[:,1]
        total -= cost@[.014,.0025,.005]
        counts += wins
        motion += cost
    return total/len(cases),counts,motion/len(cases)


def main():
    start = process_time()
    rows = motor.practice()
    rng = np.random.default_rng(138500)
    center = np.array([5.,1.,.5,.3,.5,.13,.42,0.])
    scale = np.array([3.,.65,1.,.8,1.8,.075,.22,.07])
    bank = [center]
    best = center
    with ExitStack() as stack:
        tests = fit.study.plants(stack,fit.LAWS)
        for _ in range(24):
            cases = [example(rows[i],rng) for i in rng.choice(len(rows),24,replace=False)]
            w = center+scale*rng.normal(size=(56,8))
            w[0],w[1] = best,center
            w = np.clip(w,[-4.,.2,-6,-6,-6,.025,0,-.01],[19.,4.,6,6,6,.4,.9,.2])
            y,_,_ = evaluate(w,tests,cases)
            elite = w[np.argsort(-y,kind='stable')[:8]]
            best = elite[0]
            center = .25*center+.75*elite.mean(0)
            scale = np.maximum([.18,.08,.1,.08,.14,.006,.025,.006],.45*scale+.55*elite.std(0))
            bank.extend([center,best])
        rng = np.random.default_rng(138501)
        y,n,c = evaluate(np.array(bank),tests,[example(r,rng) for _ in range(4) for r in rows])
        j = int(y.argmax())
    src = ROOT.parent/'cl1384_active_span/results.json'
    files = {Path(__file__),Path(body.__file__),ROOT/'PROTOCOL.md',src,base.run.MODEL,
             *map(Path,json.loads(src.read_text())['pins'])}
    result = dict(w=bank[j].tolist(),index=j,initial=n[0].tolist(),wins=n[j].tolist(),costs=c[j].tolist(),
                  training=base.run.policy()['training'],cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k not in ('training','pins')})


if __name__=='__main__':
    main()
