"""CL1283. Compare sharing pitch actions by actuator response versus joint identity."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import range_library as library
from .range_library import prior,sim,teacher

ROOT = Path('artifacts/cl1283_motor_order')
SOURCE = library.ROOT/'results.json'


def load():
    arms = {}
    for g in range(4):
        with gzip.open(sim.shaped.path(g)) as f:
            for r in json.load(f):
                if r['role']!='online':
                    continue
                for t in r['trace']:
                    e,n = t['effect'],t['readout']
                    if e and n and e['ratio'] is not None:
                        arms[r['seed']] = np.array(n['weights'])[:,:3].sum(axis=1).tolist()
                        break
    data = prior.load()
    for r in data:
        r['early'] = arms[r['seed']]
        r['swap'] = r['early'][0]>r['early'][1]
        r['conditions'] = list(teacher.conditions(r))[:6:3]
    return data


def mapped(w,swap):
    return w[..., [1,0,2],:] if swap else w


def assess(test,r,w):
    u = library.commands(r,w)
    hits = [test(p,u) for p in r['conditions']]
    scores = []
    for h in hits:
        base,n = library.score(h,u)
        # Reward usable energy on the following contact too, including
        # improvements below the fixed 45 mm threshold.
        potential = np.minimum(h[:,3,1]/.045,1.25)
        scores.append(base+.75*(n>=2)+.6*(n>=3)+.48*potential)
    return np.mean(scores,axis=0)*.6+np.min(scores,axis=0)*.4


def optimize(g,test,train,bank,ordered):
    rng = np.random.default_rng(128300+g)
    # Only single-source skills acquired outside the held room are eligible.
    rows = {r['seed']:r for r in train}
    pool = np.array([mapped(np.array(x['w']),ordered and rows[x['seed']]['swap']) for x in bank])
    history = []
    for j in range(24):
        n = 80
        a,b = rng.integers(len(pool),size=(2,n))
        mix = rng.choice([0.,0.,0.,.25,.5],(n,1,1))
        w = pool[a]*(1-mix)+pool[b]*mix
        change = rng.normal(size=w.shape)+rng.normal(size=(n,1,library.WIDTH))
        change[:,:,-3:] *= .35
        w += change*rng.choice([.15,.4,.8,1.7],(n,1,1))
        w[:len(pool)] = pool
        scores = np.array([assess(test,r,mapped(w,ordered and r['swap'])) for r in train])
        quality = scores.mean(axis=0)
        rank = np.argsort(-quality,kind='stable')
        distinct = np.unique(quality[rank],return_index=True)[1]
        pool = w[rank[np.sort(distinct)[:10]]]
        history.append(float(quality[rank[0]]))
    return dict(w=pool[0].tolist(),history=history)


def fold(g):
    start = process_time()
    dataset = load()
    train = [r for r in dataset if r['group']!=g]
    by_id = {r['seed']:r for r in train}
    bank = [x for x in json.loads(SOURCE.read_text())['bank'] if x['g']!=g]
    rows = []
    with sim.runtime() as test:
        both = [optimize(g,test,train,bank,b) for b in (False,True)]
        fixed,ordered = (np.array(d['w']) for d in both)
        for r in dataset:
            if r['group']!=g:
                continue
            swap = r['swap']
            nearest = bank[library.choose(library.features(r),bank)['close'][0]]
            changed = by_id[nearest['seed']]['swap']!=swap
            keys = ['fixed','ordered','reverse','nearest','ordinary']
            weights = np.array([fixed,mapped(ordered,swap),mapped(ordered,not swap),mapped(np.array(nearest['w']),changed)])
            commands = library.commands(r,weights)
            tape = np.concatenate([commands,[r['commands'][0]]])
            results = {}
            for name,p in zip(('current','original'),r['conditions'],strict=True):
                hits = test(p,tape)
                _,n = library.score(hits,tape)
                results[name] = {k:dict(n=int(v),hits=h[1:4].tolist()) for k,v,h in zip(keys,n,hits,strict=True)}
            rows.append(dict(seed=r['seed'],swap=swap,early=r['early'],results=results))
    return dict(g=g,models=both,train=list(by_id),rows=rows,cpu=process_time()-start)


def summary(folds):
    rows = [r for f in folds for r in f['rows']]
    def report(k,name):
        def length(r,mode):
            return r['results'][name][mode]['n']
        return dict(reach=[sum(length(r,k)>=j for r in rows) for j in (1,2,3)],
                    losses=[[r['seed'] for r in rows if length(r,'ordinary')>=j>length(r,k)] for j in (1,2)])
    return {name:{k:report(k,name) for k in rows[0]['results'][name]} for name in ('current','original')}


def main():
    with ProcessPoolExecutor(4) as pool:
        folds = list(pool.map(fold,range(4)))
    files = {Path(__file__),SOURCE,ROOT/'PROTOCOL.md',*map(Path,json.loads(SOURCE.read_text())['pins'])}
    result = dict(folds=folds,stats=summary(folds),cpu=sum(d['cpu'] for d in folds),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['stats'],result['cpu'])


if __name__=='__main__':
    main()
