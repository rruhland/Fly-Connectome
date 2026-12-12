"""Does experience from TT1550 buy more successes than equal cold practice?"""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1550_departure as B, tt1155_practice_archive as A
from .tt4_transfer_trial import _hash, _read, _write

P,D,H = B.P,B.D,B.H
ROOT = Path("artifacts/tt1551_transfer")
N = 16


def proposals(t,train,coef,rng):
    center = np.pi/2-np.arctan2(*coef[-2:,1][::-1])
    key = H.C.A.key(t,center)
    ranked = sorted(train,key=lambda v:np.linalg.norm(key-H.C.A.key(v,center)))
    noise = rng.normal(size=(N,10))
    cold = noise.copy()
    cold[0] = 0.
    warm = np.stack([ranked[i%len(ranked)]['chosen'] for i in range(N)])
    warm[len(ranked):] += .35*noise[len(ranked):]
    return np.vstack([cold,warm]),[r['launch'] for r in ranked]


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor("prior"), P.cache._env(a).engine.predict
    coef = H.C.S.R.Arm().coef
    rows = []
    lessons = _read(B.ROOT/'summary.json')['rows']
    with np.load(B.DATA) as data:
        releases = {r['prefix']:A.finger(pt['shot']) for r,pt,w,c,latch in B.cases(m)}
        bank = [dict(launch=r['launch'],release=releases[r['prefix']],
                     **{k:data[k][i] for k in ('x','q','chosen')})
                for i,r in enumerate(lessons) if r['legal'] and not r['offset']]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for name,load in [('tt1508',B.cases),('tt1473',H.C.C.load)]:
            for r,pt,w,c,latch in load(m):
                if name=='tt1473' and r['paid']:
                    continue
                H.C.C.check(a,sim,r,pt,w,c,latch)
                t = w['ticks'][0]
                release = A.finger(pt['shot'])
                train = [v for v in bank if r['launch']!=v['launch'] and release!=v['release']]
                z,ids = proposals(t,train,coef,np.random.default_rng(1551000+len(rows)))
                u = B.motion(t['x'],t['ref'],m.limits,coef,z)
                q = D.score(a,sim,c,latch,u)
                y = q['legal'].reshape(2,N)
                rows.append(dict(panel=name,launch=r['launch'],prefix=r['prefix'],prior=r['paid'],
                                 gap=name=='tt1508' and B.gap(r),sources=ids,legal=y.tolist(),
                                 direct=bool(y[1,0]),cross=bool(y[1,:len(ids)].any()),
                                 cold=bool(y[0].any()),warm=bool(y[1].any())))
                if len(rows)%10==0:
                    print(len(rows),round(process_time()-start,2),flush=True)
    files = [Path(__file__),Path(B.__file__),B.ROOT/'summary.json',B.DATA,H.C.C.ROOT/'summary.json']
    _write(ROOT/'summary.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))
    for g in ([r for r in rows if r['panel']=='tt1508'],[r for r in rows if r['gap']],
              [r for r in rows if r['panel']=='tt1473']):
        print(len(g),{k:sum(r[k] for r in g) for k in ['prior','direct','cross','cold','warm']})


if __name__=='__main__':
    run()
