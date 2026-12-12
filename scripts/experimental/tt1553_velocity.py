"""Rank the remaining difficult arrivals by velocity instead of estimated landing."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1550_departure as B
from .tt4_transfer_trial import _hash, _read, _write

P,D,H = B.P,B.D,B.H
ROOT = Path("artifacts/tt1553_velocity")
DATA = ROOT / "lessons.npz"


def loss(z):
    f = z['exit']
    target = (np.array([0.,.70,.78])-f[:,5:8])/.6
    target[:,1] *= 1.16
    target[:,2] += 3.
    err = np.linalg.norm((f[:,2:5]-target)*[1.,1.,.82],axis=1)
    return np.where(f[:,1]>0,err,9.+20.*f[:,0])-z['legal']*20


def search(score,rng):
    # Focus the initial population on maximum reach. Keep both knots free.
    mean = np.array([.9,-.6,-.6,.0,.0,.4,-.4,-.4,.0,.0])
    cov = np.eye(10)
    elite = np.empty((0,10))
    rows = []
    for j in range(16):
        z = rng.multivariate_normal(mean,cov,48)
        z[:len(elite)] = elite
        result = score(z)
        v = loss(result)
        ix = np.argsort(v)
        elite = z[ix[:8]]
        rows.append([int(result['legal'].sum()),float(v.min()),result['exit'][ix[0],2:5].tolist()])
        mean = elite.mean(0)
        cov = .25*cov+.75*np.cov(elite.T)+.014**2*np.eye(10)
        if rows[-1][0]>=8:
            break
    return elite,rows


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor("prior"), P.cache._env(a).engine.predict
    coef = H.C.S.R.Arm().coef
    rows,bank = [],[]
    tried = _read(B.ROOT/'summary.json')['rows']
    solved = {s['prefix'] for s in tried if s['legal']}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),H.C.L.O.S.enabled(a):
        for r,pt,w,cut,flag in B.cases(m):
            if not B.gap(r) or r['prefix'] in solved:
                continue
            for offset in [0,-10,-5,-12]:
                end = w['t']+offset
                if offset:
                    H.C.C.B.L.prefix(a,pt,r['k'],offset)
                    c = P.cache._Cut.capture(a,D.args(w,m,offset))
                    latch = P.V.table_contact(pt['events'],end)
                    t = w['pre'][offset]
                else:
                    c,latch,t = cut,flag,w['ticks'][0]
                H.C.C.check(a,sim,r,pt,dict(w,t=end),c,latch)
                def score(z):
                    return D.score(a,sim,c,latch,B.motion(t['x'],t['ref'],m.limits,coef,z))
                rng = np.random.default_rng(1553000+r['launch'])
                elite,trials = search(score,rng)
                held = elite[0]+np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
                test = score(held)
                rows.append(dict(launch=r['launch'],k=r['k'],prefix=r['prefix'],offset=offset,
                                 trials=trials,legal=bool(test['legal'][0]),jitter=int(sum(test['legal'][1:]))))
                bank.append(dict(x=t['x'],ref=t['ref'],q=t['q'],chosen=elite[0],
                                 drives=B.motion(t['x'],t['ref'],m.limits,coef,elite[0])[0]))
                print(r['launch'],offset,round(process_time()-start,2),trials[-1],flush=True)
                if rows[-1]['legal']:
                    break
    np.savez_compressed(DATA,coef=coef,limits=m.limits,**{k:np.array([v[k] for v in bank]) for k in bank[0]})
    files = [Path(__file__),Path(B.__file__),B.ROOT/'summary.json',DATA]
    _write(ROOT/'summary.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    run()
