"""CL1334. Shared joint feedback with immediate or delayed credit."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import joint_energy as early, desk_motion as desk

ROOT = Path('artifacts/cl1334_follow_energy')
MODEL = ROOT/'fit.json'
G = early.G


def change(w,h,ratio,incoming,body,o,u,v):
    # Phase relative to the estimated second encounter in exchange intervals.
    a = np.clip((body-.45)/.32,-1.5,1.5)
    t = np.clip((ratio-.61)/.09,-2.,2.)
    f = np.clip((incoming-2.1)/.35,-2.,2.)
    x = np.exp(-.5*((np.arange(-9,10,2)-h)/1.75)**2)
    p = u.mean(axis=1,keepdims=True)
    drive = (w[:,:10]@x+t*(w[:,10:20]@x)+f*(w[:,20:30]@x))[:,None]
    z = drive+a*(w[:,30:40]@x)[:,None]
    y = z+w[:,40:41]*p/18+w[:,41:42]*(u-p)/12+w[:,42:43]*v/8+w[:,43:44]*o/18
    return np.clip(np.floor(y+.5),np.maximum(-8,v-7),np.minimum(8,v+7))


def act(r,w,prior,timing,update,body=None):
    p = np.asarray(r['params'])
    o = p[111:114]
    a = np.asarray(r['response']) if body is None else body
    if a.ndim==2:
        a = a[:,:3].sum(axis=1)
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    tape = r['commands'][0]
    out = np.broadcast_to(tape,(len(w),len(tape),5)).copy()
    u = np.zeros((len(w),3))
    v = u.copy()
    for j in range(r.get('lock',0),r['length']):
        if update and j==update[0]:
            _,timing,prior = update
        h = timing-j
        if h< -10:
            break
        d = change(w,h,prior,r['incoming'],a,o,u,v)
        y = np.clip(u+d,lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
    out[:,j+int(h>=-10):,1:4] = (u+o)[:,None]
    return out


def sample(r,rng):
    level = rng.uniform(.525,.75)
    prev = level if rng.random()<.62 else rng.uniform(.51,.74)
    prior = np.clip(prev+rng.normal(0,.022),.46,.80)
    incoming = r['incoming']
    first = r['h']-60*incoming*r['ratio']/G+rng.normal(0,.23)
    guess = first+60*incoming*prior/G
    update = None
    if rng.random()<.94:
        observed = np.clip(level+rng.normal(-.009,.025),.46,.80)
        tick = max(1,round(first+rng.normal(5.25,1.)))
        update = (tick,first+60*incoming*observed/G+rng.normal(0,.24),observed)
    return r,level,prior,guess,update


def score(test,w,example,delayed):
    r,level,prior,time,update = example
    u = act(r,w,prior,time,update)
    p = np.array(r['params'])
    p[109] = level
    v,z,x,t,_ = test(p,u)[:,1:3].transpose(2,0,1)
    win = np.cumprod((v>.05)&(z>=.045),axis=1)
    quality = (t>0)*(.26+.57*np.clip(z/.055,0,1.35)+.27*np.clip(v/.23,-.4,1.)-.22*x/.076)
    rough = np.diff(u[:,:21,1:4],n=2,axis=1,prepend=np.broadcast_to(p[111:114],(len(w),2,3)))
    y = .85*win[:,0]+quality[:,0]-.005*(rough**2).mean(axis=(1,2))
    if delayed:
        y += 1.35*win[:,1]+quality[:,1]*(.55+.55*win[:,0])
    return y,win


def evaluate(test,w,examples,delayed):
    scores,wins = map(np.array,zip(*(score(test,w,r,delayed) for r in examples)))
    return scores.mean(axis=0),wins.sum(axis=0)


def practice():
    rows = [r for r in json.loads(early.data.DATA.read_text())['rows'] if r['panel']=='original']
    for r in json.loads(desk.DATA.read_text())['rows']:
        rows.append(dict(r,incoming=-r['effects'][0]['request']['incoming']))
    return rows


def fit(job):
    start = process_time()
    delayed,seed = job
    rows = practice()
    rng = np.random.default_rng(1334000+seed)
    # Initial means explore either a continuous lift or partial recovery.
    mean = np.r_[[-1,-6,-6,5,1,-6,-7,2,7,6] if seed else
                 [-2,-4,-5,-4,-3,-4,-6,1,7,6],np.zeros(30),-4,-1,2,1]
    scale = np.r_[np.full(10,4.),np.full(30,2.),3,2,2,2]
    best = mean.copy()
    bank = [best]
    with early.data.fork.runtime() as test:
        for i in range(42):
            examples = [sample(rows[k],rng) for k in rng.choice(len(rows),28,replace=False)]
            w = mean+scale*rng.normal(size=(104,len(mean)))
            w[0],w[1] = best,mean
            y,n = evaluate(test,w,examples,delayed)
            elite = np.argsort(-y,kind='stable')[:12]
            best = w[elite[0]]
            mean = .20*mean+.8*w[elite].mean(axis=0)
            scale = np.maximum(.22,.35*scale+.65*w[elite].std(axis=0))
            bank.extend([mean,best])
        rng = np.random.default_rng(1334011)
        examples = [sample(r,rng) for _ in range(4) for r in rows]
        y,n = evaluate(test,np.array(bank),examples,delayed)
        i = int(y.argmax())
    return dict(delayed=delayed,seed=seed,w=bank[i].tolist(),initial=n[0].tolist(),wins=n[i].tolist(),
                index=i,score=float(y[i]),cpu=process_time()-start)


def main():
    jobs = [(d,s) for d in (True,False) for s in (0,1)]
    with ProcessPoolExecutor(4) as pool:
        result = list(pool.map(fit,jobs))
    best = {k:max([r for r in result if r['delayed']==d],key=lambda r:r['score'])['w']
            for k,d in [('pair',True),('one',False)]}
    sources = [early.data.DATA,desk.DATA]
    files = {Path(__file__),Path(early.__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(p) for src in sources for p in json.loads(src.read_text())['pins'])}
    out = dict(training=[r['seed'] for r in practice()],result=result,best=best,cpu=sum(r['cpu'] for r in result),
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(out,allow_nan=False)+'\n')
    for r in result:
        print(r['delayed'],r['seed'],r['initial'],r['wins'],r['score'],r['cpu'])


if __name__=='__main__':
    main()
