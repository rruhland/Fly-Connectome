"""CL1328. Privileged one-lift search for weak simulated impacts."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .low_starts import DATA,ROOT,fork
from . import pair_window as pitch, pair_lift as full

CASES = ('actual','revision','after','hold','start','all')
BATCH = 72


def variants(p):
    yield 'actual',p
    for dt in (.010,-.010):
        q = p.copy()
        q[115:118] += p[118:121]*dt
        q[117] -= 4.905*dt**2
        q[120] -= 9.81*dt
        yield 'early' if dt>0 else 'late',q
    q = p.copy()
    w = q[31:58].reshape(3,9)
    w[:,:-1] = .74*w[:,:-1]+.26*np.column_stack([np.zeros(3),w[:,:-2]])
    yield 'lag',q
    q = p.copy()
    q[106] *= -1
    yield 'opposite',q
    q = p.copy()
    q[[130,135]] *= .5
    yield 'stiffer',q


def optimize(test,r,case):
    p = np.array(r['params'])
    u = np.array(r['commands'][0])
    o = p[110:115].astype(int)
    stop = r['length']
    if case=='actual':
        return u,stop
    first = max(0,int(np.ceil(30*r['checks'][0][0][3]-p[107]-1.e-8)))
    start = dict(revision=r['revision'],after=first,hold=first,start=0,all=0)[case]
    if case=='hold':
        u[:first] = o
    rng = np.random.default_rng(r['seed']+132800)
    elite = u[None]
    for i in range(14):
        pool = np.diff(elite,axis=1,prepend=np.broadcast_to(o,(len(elite),1,5)))
        v = pool[rng.integers(len(pool),size=BATCH)].astype(float)
        z = rng.normal(size=(BATCH,len(u),6))
        noise = z[:,:,:5].copy()
        noise[:,:,1:4] += z[:,:,5:]
        noise[:,1:-1] = .4*(noise[:,:-2]+2*noise[:,1:-1]+noise[:,2:])
        v += noise*rng.choice([1.,2.5,6.],(BATCH,1,1))
        v[:len(pool)] = pool
        if case=='all':
            batch = full.viable(u,o,stop,v)
        else:
            batch = pitch.propose(v,u,o,start,stop)
        speed,rise,radius,t,_ = test(p,batch)[:,1].T
        a = np.diff(batch,axis=1,n=2,prepend=np.broadcast_to(o,(BATCH,2,5)))
        score = ((t>0)*(.03+rise+.006*(speed>.05)-.02*radius)
                 -.00005*np.square(a).mean(axis=(1,2)))
        order = np.argsort(-score,kind='stable')
        selected = np.unique(score[order],return_index=True)[1]
        elite = batch[order[np.sort(selected)[:9]]]
    x = elite[0]
    assert np.array_equal(x[:start],u[:start]) and np.all(x[stop:]==x[stop-1])
    assert abs(x).max()<=34 and abs(x-o).max()<=34
    d = np.diff(x,axis=0,prepend=o[None])
    a = np.diff(d,axis=0,prepend=np.zeros((1,5)))
    assert abs(d).max()<=8 and abs(a[start:,1:4]).max()<=8
    if case=='all':
        assert abs(a).max()<=8
    return x,start


def worker(rows):
    start = process_time()
    results = []
    with fork.runtime() as test:
        for r in rows:
            p = np.array(r['params'])
            u,lock = zip(*(optimize(test,r,k) for k in CASES))
            out = {k:test(q,u) for k,q in variants(p)}
            nominal = out['actual']
            np.testing.assert_allclose(nominal[0,:2],r['checks'][0][:2],rtol=0,atol=1.e-7)
            np.testing.assert_allclose(nominal[CASES.index('after'),0,[0,2,3,4]],nominal[0,0,[0,2,3,4]],atol=1.e-9)
            result = dict(seed=r['seed'],panel=r['panel'],origin=p[111],at=p[107],revision_tick=r['revision'])
            for i,k in enumerate(CASES):
                result[k] = dict(commands=u[i].tolist(),lock=lock[i],hits=nominal[i,:3].tolist(),
                        rises={name:float(h[i,1,1]) if h[i,1,0]>.05 else 0. for name,h in out.items()})
            results.append(result)
    return results,process_time()-start


def summarize(rows):
    out = {}
    for k in CASES:
        first,second = np.array([r[k]['hits'][:2] for r in rows]).transpose(1,0,2)
        accepted = np.array([list(r[k]['rises'].values()) for r in rows])>=.045
        out[k] = dict(rise=float(np.median(second[:,1])),speed=float(np.median(second[:,0])),
                      initial=float(np.median(first[:,0])),interval=float(np.median(second[:,3]-first[:,3])),
                      powered=accepted.sum(axis=0).tolist(),robust=int(accepted.all(axis=1).sum()))
    return out


def main():
    start = process_time()
    d = json.loads(DATA.read_text())
    weak = [r for r in d['rows'] if r['level']==.5]
    with ProcessPoolExecutor(4) as pool:
        output,cpu = zip(*pool.map(worker,[weak[i::4] for i in range(4)]))
    rows = sorted(sum(output,[]),key=lambda r:(r['panel'],r['seed']))
    stats = {mode:summarize([r for r in rows if r['panel']==mode]) for mode in ('original','learned')}
    files = {Path(__file__),DATA,Path(full.__file__),Path(pitch.__file__),*map(Path,d['pins'])}
    record = dict(stats=stats,rows=rows,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(record,allow_nan=False)+'\n')
    for panel,s in stats.items():
        for k,v in s.items():
            print(panel,k,round(1000*v['rise'],1),round(1000*v['speed']),v['powered'],v['robust'])
    print(record['cpu'])


if __name__=='__main__':
    main()
