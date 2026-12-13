"""Recompute practice and test movement transfer, excluding own-case credit."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2310_rapid_practice as S
from .tt4_transfer_trial import _read,_write,_hash

ROOT,N = S.ROOT,S.N


def choose(train,y,test):
    assert y.shape==(N,N+1)
    dist = np.square(test[:,None]-train).sum(2)
    allowed = np.ones_like(y,dtype=bool)
    idx = np.arange(N)
    allowed[idx,idx+1] = False
    # Reduce the influence of near ties with two pseudo-observations.
    def score(w):
        w = w/w.mean(1,keepdims=True)
        return (w@(y*allowed)+.5)/(w@allowed+2.)
    weight = np.exp(-.125*dist)
    success = y[idx,idx+1]
    best = np.argmin(np.where(success,dist,np.inf),axis=1)+1 if success.any() else np.zeros(len(test),int)
    return dict(local=score(weight).argmax(1),global_best=score(np.ones_like(weight)).argmax(1),
                nearest=best,baseline=np.zeros(len(test),int))


def check(role):
    f = ROOT/f'{role}.npz'
    assert _read(f.with_suffix('.json'))==dict(plan=_hash(S.PLAN),data=_hash(f))
    with np.load(f) as pack:
        d = dict(pack)
    y = d['legal'].astype(bool)
    np.testing.assert_array_equal(d['delta'][0],np.zeros(10))
    assert y.shape==(34,15)
    assert not (d['shifts']&~y[:,:,None]).any()
    for i,c in enumerate(d['curves']):
        stream = iter(c)
        delta,_ = S.teach(i,lambda _:next(stream))
        np.testing.assert_allclose(delta,d['delta'][i+1],atol=1.e-10)
        assert c[0,0,0]==y[i,0] and c[:,0].any()==y[i,i+1]
    return d


def report():
    S.X.verify()
    assert all(_hash(Path(f))==h for f,h in _read(S.PLAN)['pins'].items())
    files = [S.PLAN,Path(__file__),S.X.ROOT/'summary.json']
    rows = []
    for folder in S.X.PANELS.values():
        files.append(folder/'summary.json')
        rows.extend(r for r in _read(files[-1])['panels']['online']['rows'] if r['optical_height']<=S.P.LIMIT)
    original = np.array([r['paid'] for r in rows])
    drops = np.array([r['drop']>=1. for r in rows])
    original_ids = [r['prefix'] for r in _read(S.X.ROOT/'summary.json')['rows']
                    if (r['launch'],r['leg']) in {(v['launch'],v['leg']) for v in rows}]
    result = {}
    overall = []
    for role in S.ROLES:
        files.extend(ROOT/f'{role}.{ext}' for ext in ('npz','json'))
        d = check(role)
        if role=='carry':
            first = d
            np.testing.assert_array_equal(d['prefix'][N:],original_ids)
            with np.load(S.R.DATA) as old:
                np.testing.assert_allclose(d['z'][:N],old['base'][-N:])
                np.testing.assert_allclose(d['approach'][:N,0],old['initial_approach'][-N:],atol=1.e-9)
            for i,r in enumerate(rows,N):
                if r['action']==1:
                    assert r['paid']==d['legal'][i,0]
        for k in ('prefix','keys','features'):
            np.testing.assert_array_equal(first[k],d[k])
        curve = d['curves'][:,:,0].reshape(N,-1)
        y = d['legal'].astype(bool)
        stable = d['shifts'].all(2)
        face = S.B.features(d['approach'],d['motion'])['face']
        own = (np.arange(N),np.arange(N)+1)
        choices = choose(d['features'][:N],y[:N],d['features'][N:])
        def totals(win):
            return [int(win[:10].sum()),int(win[10:].sum())]
        def score(a):
            ids = (np.arange(N,len(y)),a)
            v = y[ids]
            return dict(actions=a.tolist(),won=totals(v),robust=totals(stable[ids]),
                        drops=int(v[drops].sum()),saved=int((v&~original).sum()),
                        lost=int((~v&original).sum()))
        result[role] = dict(curve={str(k):int(curve[:,:k].any(1).sum()) for k in (1,6,24,48,96)},
            robust=int(stable[own].sum()),face_wins=int((y[own]&face[own]).sum()),
            cross_wins=(y[:N,1:].sum(0)-y[own].astype(int)).tolist(),
            available=totals(y[N:].any(1)),survival=totals(stable[N:].any(1)),
            face=totals((y&face)[N:].any(1)),transferred=totals(y[N:,1:].any(1)),
            transfer_stable=totals(stable[N:,1:].any(1)),choices={k:score(a) for k,a in choices.items()})
        overall.append(np.stack([y[N:].any(1),stable[N:].any(1)]))
    c = result['carry']
    reuse = all(c['curve']['24']>=v['curve']['24']+2 and c['curve']['96']>=v['curve']['96']
                for k,v in result.items() if k!='carry')
    potential = sum(c['transferred'])>=8 and sum(c['transfer_stable'])>=5
    local,base = [c['choices'][k] for k in ('local','baseline')]
    passed = (sum(local['won'])>=2+max(sum(base['won']),int(original.sum())) and
              sum(local['robust'])>=sum(base['robust']) and
              all(a>=max(b,c0) for a,b,c0 in zip(local['won'],base['won'],totals(original),strict=True)))
    return dict(pins=S.W.T.G.B.A.pins(files),original=totals(original),drops=int(drops.sum()),roles=result,
                union=np.any(overall,axis=0).sum(1).tolist(),reuse=reuse,potential=potential,passed=passed)


if __name__=='__main__':
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['roles'].items():
        print(k,v['curve'],v['robust'],v['face_wins'],v['cross_wins'],v['transferred'],v['transfer_stable'],
              {q:[r['won'],r['robust']] for q,r in v['choices'].items()})
    print(s['original'],s['union'],s['reuse'],s['potential'],s['passed'])
