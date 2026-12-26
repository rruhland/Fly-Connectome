"""CL1297. Search balanced rise across two lifts. Offline physics diagnosis only."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import sliding_impact as sim
from .energy_paths import smooth

ROOT = Path('artifacts/cl1297_pair_lift')
SOURCE = sim.ROOT/'results.json'
CASES = ('previous','late','early','free')
SIZE = 144


def viable(tape,origin,stop,demand):
    # An arbitrary velocity in [-8,8] can stop in one tick.
    out = np.empty((len(demand),*tape.shape),dtype=int)
    lo,hi = np.maximum(origin-34,-34),np.minimum(origin+34,34)
    last,v = origin,np.zeros_like(origin)
    for j in range(stop):
        v = np.clip(np.rint(demand[:,j]).astype(int),np.maximum(-8,v-8),np.minimum(8,v+8))
        p = np.clip(last+v,lo,hi)
        out[:,j] = p
        v,last = p-last,p
    out[:,stop:] = last[:,None]
    return out


def evaluate(out,u,origin):
    v,r,d,t,_ = out[:,1:3].transpose(2,0,1)
    speed = np.clip(v/.05,0,1)
    height = np.minimum(1.6,r/.045)*speed
    n = np.cumprod((v>.05)&(r>=.045),axis=1).sum(axis=1)
    rough = np.square(np.diff(u,n=2,axis=1,prepend=np.broadcast_to(origin,(len(u),2,5)))).mean(axis=(1,2))
    score = (height.min(axis=1)+.16*height.sum(axis=1)+.08*(t>0).sum(axis=1)
             +.12*(n>=1)+1.*(n==2)-.06*d.sum(axis=1)/.076-.0015*rough)
    return score,n,rough


def search(test,r,mode):
    tape = np.array(r['free']['commands'])
    p = np.array(r['params'])
    o,stop = p[110:115].astype(int),r['length']
    lock = 0
    if mode=='late':
        if len(r['free']['hits'])<2 or not r['free']['run']:
            return tape,stop
        lock = int(np.ceil(30*r['free']['hits'][1][3]-p[107]-1.e-8))
    if mode=='previous' or lock>=stop:
        return tape,lock
    rng = np.random.default_rng(r['seed']+1297000)
    bank = np.diff(tape,axis=0,prepend=o[None])[None].astype(float)
    for _ in range(28):
        x = bank[rng.integers(len(bank),size=SIZE)].astype(float)
        z = rng.normal(size=(SIZE,len(tape),6))
        z[:,1:-1] = .4*(z[:,:-2]+2*z[:,1:-1]+z[:,2:])
        edits = z[:,:,:5]*[.4,.8,.8,.8,.5]
        edits[:,:,1:4] += z[:,:,5:]
        begin = rng.integers(lock,stop,(SIZE,1,1))
        t = np.arange(len(tape))[None,:,None]
        window = (begin<=t)&(t<begin+rng.integers(2,12,(SIZE,1,1)))
        window[:SIZE//3] = True
        x += rng.choice([.6,1.5,3.,5.],(SIZE,1,1))*edits*window
        x[:len(bank)] = bank
        u = viable(tape,o,stop,x) if mode=='free' else smooth(tape,o,lock,stop,x)
        metrics = evaluate(test(p,u),u,o)[0]
        order = np.argsort(-metrics,kind='stable')
        distinct = np.unique(metrics[order],return_index=True)[1]
        winners = u[order[np.sort(distinct)[:14]]]
        bank = np.diff(winners,axis=1,prepend=np.broadcast_to(o,(len(winners),1,5)))
    return winners[0],lock


def measure(test,r,mode):
    u,lock = search(test,r,mode)
    p = np.array(r['params'])
    o,stop = p[110:115].astype(int),r['length']
    tape = np.array(r['free']['commands'])
    assert np.all(tape[:lock]==u[:lock]) and np.all(u[stop:]==u[stop-1])
    assert mode=='free' or np.array_equal(u[stop:],tape[stop:])
    assert abs(u).max()<=34 and abs(u-o).max()<=34
    v = np.diff(u,axis=0,prepend=o[None])
    assert abs(v).max()<=8 and abs(np.diff(v,axis=0,prepend=np.zeros((1,5)))).max()<=8
    a = dict(commands=u.tolist(),lock=lock,changes={})
    for scenario in ('same','quiet','reverse','less_spin'):
        q = p.copy()
        if scenario=='quiet':
            q[106] = 0
        elif scenario=='reverse':
            q[106] *= -1
        elif scenario=='less_spin':
            q[-4:-1] *= .85
        out = test(q,u[None])
        score,n,rough = evaluate(out,u[None],o)
        a['changes'][scenario] = int(n[0])
        if scenario=='same':
            a.update(hits=out[0,out[0,:,3]>0].tolist(),rough=float(rough[0]),score=float(score[0]))
            if mode=='previous':
                assert n[0]==r['free']['run']
            if mode=='late' and r['free']['run']:
                np.testing.assert_allclose(out[0,1,[0,2,3,4]],np.array(r['free']['hits'][1])[[0,2,3,4]],atol=1.e-9)
    return a


def worker(g):
    start = process_time()
    rows = []
    with sim.runtime() as test:
        for r in json.loads(SOURCE.read_text())['rows']:
            if r['group']!=g or 'params' not in r:
                continue
            data = {k:measure(test,r,k) for k in CASES}
            rows.append(dict(seed=r['seed'],level=r['level'],**data))
            print(r['seed'],[a['changes']['same'] for a in data.values()],flush=True)
    return rows,process_time()-start


def summary(rows,k):
    a = [r[k] for r in rows]
    ok = [r for r in rows if r[k]['changes']['same']==2]
    both = [r for r in ok if min(r[k]['changes'][v] for v in ('quiet','reverse'))==2]
    good = [v for v in a if v['changes']['same']>=1]
    return dict(second=len(good),third=sum(len(v['hits'])>=3 for v in good),
                pairs=[r['seed'] for r in ok],stable=[r['seed'] for r in both],
                rough=float(np.mean([v['rough'] for v in a])),
                margin=[min(h[1] for h in v['hits'][1:3])-.045 if len(v['hits'])>=3 else None for v in a])


def main():
    with ProcessPoolExecutor(4) as pool:
        batches,cpu = zip(*pool.map(worker,range(4)))
    rows = sum(batches,[])
    files = {Path(__file__),ROOT/'PROTOCOL.md',SOURCE,*map(Path,json.loads(SOURCE.read_text())['pins'])}
    data = dict(rows=rows,stats={k:summary(rows,k) for k in CASES},cpu=sum(cpu),
                pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
