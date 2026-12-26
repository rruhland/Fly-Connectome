"""Learn a small feedback policy on camera-initiated movement forks, offline."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import fast_impact as sim,energy_paths as energy,tolerant_motion as teacher

ROOT = Path('artifacts/cl1281_range_policy')
SOURCE = teacher.ROOT/'results.json'
BANK = ROOT.parent/'cl1232_response_blend/optics.json'
CENTERS = np.arange(-4,15,2)
SIZE = len(CENTERS)+3


def basis(phase):
    return np.exp(-.5*((phase-CENTERS)/1.55)**2)


def gate(trace):
    threshold = np.mean(json.loads(BANK.read_text())['mu'])
    for j,t in enumerate(trace):
        n,e = t['readout'],t['effect']
        if not n or e['ratio'] is None:
            continue
        if e['n']!=1 or e['cue'] or e['ratio']>=threshold:
            return None
        return dict(start=j,h=n['h'],speed=-e['request']['incoming'])


def load():
    data = json.loads(energy.SOURCE.read_text())['rows']
    examples = {r['seed']:r for r in json.loads(SOURCE.read_text())['rows']}
    rows = []
    for g in range(4):
        with gzip.open(sim.shaped.path(g)) as f:
            records = {r['seed']:r for r in json.load(f) if r['role']=='online' and r['level']}
        for r in data:
            if r['panel']!='online' or r['group']!=g or 'params' not in r:
                continue
            trace = records[r['seed']]['trace']
            trigger = gate(trace)
            if not trigger:
                continue
            r['trigger'] = dict(trigger,start=trigger['start']-r['cut'])
            assert r['trigger']['start']>=2
            if r['seed'] in examples:
                r['teacher'] = examples[r['seed']]['first']
            rows.append(r)
    return rows


def phases(r):
    t = r['trigger']
    for j in range(t['start'],r['length']):
        phase = j-t['start']-t['h']
        if phase>14:
            break
        yield j,phase


def fit(rows):
    # Shared features for each axis. Only successful teaching histories
    # supply direction labels. Every training start enters the later search.
    x,y,cost = [],[],[]
    for r in rows:
        a = r['teacher']
        if min(a['train'])<2:
            continue
        inputs = np.array(a['commands'])[:,1:4]-np.array(r['params'][111:114])
        for i,t in phases(r):
            u = inputs[i-1]
            for j in range(3):
                x.append(np.r_[basis(t),u[j]/16,(u[j]-inputs[i-2,j])/8,(r['trigger']['speed']-1.5)/.3])
                y.append(inputs[i,j]-u[j])
                cost.append(1. if min(a['train'])>=3 else .12)
    x,y,w = np.array(x),np.array(y),np.array(cost)
    return np.linalg.solve(x.T@(w[:,None]*x)+2*np.eye(SIZE),x.T@(w*y))


def commands(r,weights):
    tape = np.asarray(r['commands'][0])
    out = np.broadcast_to(tape,(len(weights),*tape.shape)).copy()
    origin = np.array(r['params'][111:114],int)
    lo,hi = np.maximum(-34,origin-34),np.minimum(34,origin+34)
    fixed = (r['trigger']['speed']-1.5)/.3
    last = None
    for j,t in phases(r):
        last = j
        u = out[:,j-1,1:4]
        v = u-out[:,j-2,1:4]
        bias = weights[:,:-3]@basis(t)+weights[:,-1]*fixed
        a = bias[:,None]+weights[:,[-3]]*(u-origin)/16+weights[:,[-2]]*v/8
        du = np.clip(np.floor(a+.5),np.maximum(-8,v-8),np.minimum(8,v+8))
        out[:,j,1:4] = np.clip(u+du,lo,hi)
    if last is not None:
        # A stopped controller holds its final reference. For the screen
        # approach the archived commands at a bounded rate after handoff.
        for j in range(last+1,r['length']):
            u = out[:,j-1,1:4]
            out[:,j,1:4] = np.clip(tape[j,1:4],u-8,u+8)
        out[:,r['length']:,1:4] = out[:,r['length']-1:r['length'],1:4]
    return out


def reward(hits,cmd,origin):
    values,n,rough = energy.score(hits,cmd,origin)
    second = (n>=1).astype(float)
    pair = (n>=2).astype(float)
    # Favor keeping the existing lift while learning the next one.
    return values+second*.5+pair*.5,n,rough


def optimize(train,simulate,w,g):
    rng = np.random.default_rng(128100+g)
    pool = w[None]
    log = []
    for epoch in range(28):
        n = 96
        batch = pool[rng.integers(len(pool),size=n)].copy()
        noise = rng.normal(size=batch.shape)
        noise[:,-3:] *= .5
        scale = rng.choice([.2,.5,1.,2.],(n,1))
        batch += noise*scale
        batch[:len(pool)] = pool
        scores = []
        counts = []
        for r in train:
            cmd = commands(r,batch)
            scores_one = []
            for p in list(teacher.conditions(r))[:6:3]:
                hits = simulate(p,cmd)
                values,active,_ = reward(hits,cmd,p[110:115])
                counts.append(active)
                scores_one.append(values)
            scores.append(.5*(np.mean(scores_one,axis=0)+np.min(scores_one,axis=0)))
        value = np.mean(scores,axis=0)-.0005*np.sum((batch-w)**2,axis=1)
        rank = np.argsort(-value,kind='stable')
        distinct = np.unique(value[rank],return_index=True)[1]
        pool = batch[rank[np.sort(distinct)[:10]]]
        log.append(dict(mean=float(value[rank[0]]),hits=np.array(counts)[:,rank[0]].tolist()))
    return pool[0],log


def evaluate(r,simulate,w):
    p = np.array(r['params'])
    cmd = commands(r,w)
    cmd = np.concatenate([np.array(r['commands'][:1]),cmd])
    hit = simulate(p,cmd)
    _,n,rough = reward(hit,cmd,p[110:115])
    orig = np.array(r['params'][111:114])
    out = {}
    for k,c,h,a,b in zip(('ordinary','imitation','search'),cmd,hit,n,rough,strict=True):
        at = int(np.ceil(h[2,3]*30-p[107]))-1 if h[2,3]>0 else None
        out[k] = dict(run=int(a),rough=float(b),hits=h[h[:,3]>0].tolist(),
                      third=float(np.mean(c[at,1:4]-orig)) if at is not None else None)
    return dict(seed=r['seed'],g=r['group'],level=r['level'],trigger=r['trigger'],results=out)


def fold(g):
    start = process_time()
    data = load()
    train = [r for r in data if r['group']!=g and 'teacher' in r]
    test = [r for r in data if r['group']==g]
    first = fit(train)
    with sim.runtime() as simulate:
        final,log = optimize(train,simulate,first,g)
        rows = [evaluate(r,simulate,np.array([first,final])) for r in test]
    return dict(train=[r['seed'] for r in train],rows=rows,initial=first.tolist(),weights=final.tolist(),
                log=log,cpu=process_time()-start)


def summary(folds):
    rows = [r for f in folds for r in f['rows']]
    def report(k):
        cases = [r['results'][k] for r in rows]
        return dict(reach=[sum(c['run']>=j for c in cases) for j in range(1,5)],
                    losses=[[r['seed'] for r,c in zip(rows,cases) if r['results']['ordinary']['run']>=j>c['run']]
                            for j in (1,2,3)],rough=float(np.mean([c['rough'] for c in cases])))
    return {k:report(k) for k in ('ordinary','imitation','search')}


def main():
    with ProcessPoolExecutor(4) as pool:
        folds = list(pool.map(fold,range(4)))
    files = {Path(__file__),SOURCE,BANK,ROOT/'PROTOCOL.md',*map(Path,json.loads(SOURCE.read_text())['pins'])}
    d = dict(folds=folds,stats=summary(folds),cpu=sum(f['cpu'] for f in folds),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['stats'],d['cpu'])


if __name__=='__main__':
    main()
