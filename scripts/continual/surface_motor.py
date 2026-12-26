"""CL1367. Train for energy under different distributions of effective rebound."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import travel_practice as pressure
from .travel_practice import parent

ROOT = Path('artifacts/cl1367_surface_motor')
MODEL = ROOT/'fit.json'
NAMES = ('weak','lively','mixed')


def example(r,rng,mode):
    row,level,initial,time,update = parent.example(r,rng)
    quantile = rng.random()
    shoulder = rng.choice([0.,.5,1.])
    name = mode if mode!='mixed' else ('weak' if quantile<.5 else 'lively')
    a,b = dict(weak=(.515,.63),lively=(.65,.75))[name]
    target = rng.uniform(a,b)
    if update is not None:
        j,t,ratio = update
        moved = np.clip(ratio+target-level,.46,.8)
        update = (j,t+60*r['incoming']*(moved-ratio)/parent.prior.G,moved)
    p = row['params'].copy()
    p[109] = target
    return row,p,initial,time,update,shoulder


def evaluate(test,w,examples):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),3),int)
    for r,p,initial,time,update,shoulder in examples:
        u = parent.prior.act(r,w,initial,time,update)
        v,z,x,t,_ = test(p,pressure.internal(u,p[111],shoulder))[:,1:4].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        quality = (t>0)*(.24+.65*np.clip(z/.055,0.,1.25)+.19*np.clip(v/.25,-.4,1.)-.28*x/.076)
        rough = np.diff(u[:,:21,1:4],n=2,axis=1,prepend=np.broadcast_to(p[111:114],(len(w),2,3)))
        total += 1.25*wins[:,0]+quality[:,0]+1.65*wins[:,1]+quality[:,1]*(.2+.8*wins[:,0])
        total += 2*wins[:,2]+quality[:,2]*wins[:,1]-.009*(rough**2).mean(axis=(1,2))
        hits += wins
    return total/len(examples),hits


def train(mode):
    start = process_time()
    rng = np.random.default_rng(136700)
    rows = parent.prior.practice()
    center = np.array(json.loads(pressure.previous.MODEL.read_text())['fit']['w'])
    bank = [center]
    best = center
    scale = np.r_[np.full(10,1.6),np.full(30,1.),1.2,1.,1.,1.1]
    with parent.prior.early.data.fork.runtime() as test:
        for _ in range(40):
            cases = [example(rows[i],rng,mode) for i in rng.choice(len(rows),32,replace=False)]
            w = center+scale*rng.normal(size=(80,len(center)))
            w[0],w[1] = best,center
            y,_ = evaluate(test,w,cases)
            elite = w[np.argsort(-y,kind='stable')[:10]]
            best = elite[0]
            center = .25*center+.75*elite.mean(axis=0)
            scale = np.maximum(.12,.45*scale+.55*elite.std(axis=0))
            bank.extend([center,best])
        rng = np.random.default_rng(136701)
        y,n = evaluate(test,np.array(bank),[example(r,rng,mode) for _ in range(5) for r in rows])
        i = int(y.argmax())
    return dict(w=bank[i].tolist(),initial=n[0].tolist(),wins=n[i].tolist(),score=float(y[i]),index=i,
                cpu=process_time()-start)


def main():
    start = process_time()
    src = pressure.MODEL
    baseline = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(pressure.__file__),src,*map(Path,baseline['pins'])}
    with ProcessPoolExecutor(3) as pool:
        models = dict(zip(NAMES,pool.map(train,NAMES),strict=True))
    d = dict(models=models,training=baseline['training'],cpu=process_time()-start+sum(v['cpu'] for v in models.values()),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print({k:(v['initial'],v['wins']) for k,v in models.items()},d['cpu'])


if __name__=='__main__':
    main()
