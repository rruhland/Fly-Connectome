"""CL1345. Practice with the same public opening estimate used in deployment."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import follow_energy as prior

ROOT = Path('artifacts/cl1345_drop_practice')
MODEL = ROOT/'fit.json'


def example(r,rng):
    p = np.array(r['params'])
    if rng.random()<.48:
        sign = -1 if rng.random()<.75 else 1
        p[119] = sign*rng.uniform(.03,.115)
        p[138] = sign*rng.uniform(16.,36.)
        p[116] = rng.uniform(-.013,.013)+p[119]*rng.uniform(.05,.14)
    level = rng.uniform(.515,.615) if rng.random()<.68 else rng.uniform(.61,.745)
    approach = r['incoming']
    first = r['h']-60*approach*r['ratio']/prior.G+rng.normal(0,.19)
    opening = first+60*approach*.55/prior.G
    update = None
    if rng.random()<.94:
        ratio = np.clip(level+rng.normal(-.009,.03),.46,.8)
        tick = max(1,round(first+rng.normal(5.25,1.)))
        update = (tick,first+60*approach*ratio/prior.G+rng.normal(0,.21),ratio)
    return dict(r,params=p),level,.55,opening,update


def evaluate(test,w,examples):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),2),int)
    for r,level,opening,time,update in examples:
        u = prior.act(r,w,opening,time,update)
        p = r['params'].copy()
        p[109] = level
        v,z,x,t,_ = test(p,u)[:,1:3].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        quality = (t>0)*(.25+.60*np.clip(z/.055,0,1.3)+.24*np.clip(v/.23,-.4,1.)-.22*x/.076)
        rough = np.diff(u[:,:21,1:4],n=2,axis=1,prepend=np.broadcast_to(p[111:114],(len(w),2,3)))
        total += 1.15*wins[:,0]+quality[:,0]+1.55*wins[:,1]+quality[:,1]*(.4+.6*wins[:,0])
        total -= .009*(rough**2).mean(axis=(1,2))
        hits += wins
    return total/len(examples),hits


def train(key):
    start = process_time()
    rng = np.random.default_rng(134500)
    rows = prior.practice()
    center = np.array(json.loads(prior.MODEL.read_text())['best'][key])
    bank = [center]
    best = center
    scale = np.r_[np.full(10,2.),np.full(30,1.1),1.3,1.,1.,1.2]
    with prior.early.data.fork.runtime() as test:
        for _ in range(35):
            samples = [example(rows[i],rng) for i in rng.choice(len(rows),28,replace=False)]
            w = center+scale*rng.normal(size=(88,len(center)))
            w[0],w[1] = best,center
            y,_ = evaluate(test,w,samples)
            elite = w[np.argsort(-y,kind='stable')[:10]]
            best = elite[0]
            center = .25*center+.75*elite.mean(axis=0)
            scale = np.maximum(.13,.45*scale+.55*elite.std(axis=0))
            bank.extend([center,best])
        rng = np.random.default_rng(134501)
        y,n = evaluate(test,np.array(bank),[example(r,rng) for _ in range(5) for r in rows])
        i = int(y.argmax())
    return dict(key=key,w=bank[i].tolist(),initial=n[0].tolist(),wins=n[i].tolist(),score=float(y[i]),
                index=i,cpu=process_time()-start)


def main():
    with ProcessPoolExecutor(2) as pool:
        trained = list(pool.map(train,['one','pair']))
    selected = max(trained,key=lambda t:t['score'])
    # Identical output on either side of CL1335's allocation interface.
    motor = {k:selected['w'] for k in ('one','pair')}
    old = json.loads(prior.MODEL.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',prior.MODEL,*map(Path,old['pins'])}
    result = dict(training=old['training'],trials=trained,motor=motor,best=motor,w=[0.]*6,
                  cpu=sum(s['cpu'] for s in trained),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print([(r['key'],r['initial'],r['wins'],r['score']) for r in trained],selected['key'],result['cpu'])


if __name__=='__main__':
    main()
