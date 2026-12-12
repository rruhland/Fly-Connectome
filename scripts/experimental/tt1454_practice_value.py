"""Does knowing which public movements worked improve the first few retries?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1453_motion_prior as A, tt1450_wing_lessons as U
from .tt4_transfer_trial import _hash,_read,_write
D,M,P = A.D,A.M,A.P
ROOT = Path('artifacts/tt1454_practice_value')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'examples.npz'
ROLES = ['successful','all','failed','shuffled','blind']
N = 8


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(A.PLAN)
    center = p['center']
    data = []
    for r in _read(M.PLAN)['train']:
        if r['source'] not in p['pins'] or r['launch'] not in p['launches']:
            continue
        doc = D.read(Path(r['source']))
        pt = doc.get('points',[doc.get('point')])[r['point']]
        assert M.A.finger(pt['shot'])==r['fingerprint']
        for w,c in zip(pt['windows'],pt['credit'],strict=True):
            t = w['ticks']
            x = t[0]['x']
            if x is None or x[4]>-2. or len(t)<21:
                continue
            path = A.fold([h['ref'] for h in t[1:21]],A.side(x),center)
            data.append((A.key(t[0],center),path,c['legal'],r['launch']))
    x,path,y,ids = map(np.array,zip(*data))
    with np.load(A.BANK) as b:
        np.testing.assert_array_equal(path[y],b['path'])
        np.testing.assert_array_equal(x[y],b['x'])
    np.savez_compressed(BANK,x=x,path=path,legal=y,ids=ids)
    files = [Path(__file__),BANK,A.PLAN,A.BANK,A.ROOT/'summary.json',Path(A.__file__),U.ROOT/'summary.json',
             A.S.ROOT/'summary.json',D.ROOT/'summary.json',D.DATA]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,won=int(y.sum()),failed=int((~y).sum()),n=N,center=center,
        method='After an actual missed return in historical practice, restore that physical '
        'approach, retry with each of the nearest earlier public target sequences, stop '
        'on first legal award. Deduplicate launches within a list. Compare successful, all, '
        'failed, shuffled outcomes and blind earlier wins. Use the same onset-only motor '
        'commands as TT1453. Suppress baseline successes in retry counts. Preserve all 31 '
        'cases for retention cost on first use. The evaluator alone branches from snapshots. '
        'TT1453 nearest earlier success already examined. Remaining ranks and controls new. '
        'No new selector fit, no assumption of recurrence in live play.',
        gate='At three trials seek at least two extra solved faults over unfiltered, shuffled '
        'and blind each, and no loss by eight. Otherwise do not require a win for practice.'))
    print(y.sum(),(~y).sum(),flush=True)


def unique(order,ids):
    used = set()
    take = []
    for i in order:
        if ids[i] in used:
            continue
        take.append(int(i))
        used.add(ids[i])
        if len(take)==N:
            return take
    raise ValueError('not enough distinct earlier launches')


def choose(bank,t,center,i):
    y = bank['legal']
    d = np.sum((bank['x']-A.key(t,center))**2,axis=1)
    order = np.argsort(d,kind='stable')
    shuffle = np.random.default_rng(14541212).permutation(y)
    candidates = [order[y[order]],order,order[~y[order]],order[shuffle[order]],
                  np.random.default_rng([14541212,i]).permutation(np.flatnonzero(y))]
    return np.array([unique(a,bank['ids']) for a in candidates])


def score(rows):
    v = np.array([r['paid'] for r in rows])
    y = np.array([r['legal'] for r in rows])
    z = y[~v].astype(int)
    solved = np.maximum.accumulate(z,axis=2).sum(0)
    first = y[v,:,0].sum(0)
    return dict(solved=solved.tolist(),kept=first.tolist(),prior=int(v.sum()),
        passed=bool(all(solved[0,2]>=solved[i,2]+2 and solved[0,-1]>=solved[i,-1]
                        for i in [1,3,4])))


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for src in (cfg,_read(A.PLAN)) for f,h in src['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    with np.load(BANK) as f:
        bank = dict(f)
    start = process_time()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m):
            if r['family']=='other':
                continue
            assert r['launch'] not in bank['ids']
            t = w['ticks'][0]
            idx = choose(bank,t,cfg['center'],len(rows))
            indices,rev = np.unique(idx.ravel(),return_inverse=True)
            paths = A.fold(bank['path'][indices],A.side(t['x']),cfg['center'])
            u = A.drive(t,paths,m.limits)
            z = D.score(a,sim,c,latch,np.concatenate([D.tape(pt,w['t'])[None],u]))
            assert z['legal'][0]==r['paid']
            y = z['legal'][1:][rev].reshape(idx.shape)
            earlier = _read(A.ROOT/'summary.json')['rows'][len(rows)]
            assert r['prefix']==earlier['prefix'] and y[0,0]==earlier['legal'][2]
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],paid=r['paid'],idx=idx.tolist(),
                             legal=y.tolist()))
    s = score(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,rows=rows,cpu=process_time()-start))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
