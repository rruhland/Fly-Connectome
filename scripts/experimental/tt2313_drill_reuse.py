"""Out-of-roster replication of rapid practice, with a success-only control."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2312_reuse_budget as Q, tt2104_depth_practice as D
from .tt4_transfer_trial import _read,_write,_hash

S = Q.S
ROOT = Path('artifacts/tt2313_drill_reuse')
PLAN = ROOT/'protocol.json'
MODES = Q.MODES+['wins']
SEED = 23131213


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(Q.__file__),Path(D.__file__),D.PLAN,Q.PLAN,Q.DATA,Q.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(Q.PLAN)['pins'],**_read(D.PLAN)['pins'],
                           **S.W.T.G.B.A.pins(files)},seed=SEED,modes=MODES,
        method='Unchanged TT2312 search on all 43 earlier TT2102 optically '
        'detected deep shots. Launches disjoint from TT2260 rehearsal. Keep '
        'orders frozen from TT2260 and use independent shared innovations. '
        'Wins control starts with same coverage batch but treats all misses '
        'as tied. Reissue every legal trial with both +/-1 mm height shifts '
        'to check whether a more robust solution was sampled but discarded. '
        'Native teacher only. These are historical, mostly difficult deep '
        'approaches. No new games and no adjustments from the drill.',
        gate='Require four extra coverage solves by six and no deficit by 24 '
        'or in selected paired survival versus local and posture. Credit '
        'graded failures with three extra by 24 and no paired deficit vs wins. '
        'Investigate selection only if coverage has at least six cases with '
        'a paired survivor that did not survive in the chosen action.'))


def sources(m):
    earlier = _read(S.P.B.ROOT/'summary.json')['rows']
    items = [row for k in range(4) for row in D.C.samples(m,k)]
    assert len(items)==43 and {v[0]['launch'] for v in items}.isdisjoint(r['launch'] for r in earlier)
    return items


def actions(key):
    with np.load(S.P.F.BANK) as b:
        primary = S.L.infer(key,{k:b['motor_'+k] for k in ('base','x','coef')})[0]
        base = [primary,b['start'],np.zeros(10)]
    return np.vstack([v+S0['delta'] for v,S0 in zip(base,banks(),strict=True)])


def banks():
    if not hasattr(banks,'saved'):
        banks.saved = [Q.J.check(k) for k in S.ROLES]
    return banks.saved


def innovations(i):
    return np.random.default_rng(SEED+i).normal(size=(4,6,10))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    order = _read(Q.ROOT/'summary.json')['order']
    a,m,sim = S.L.setup(slot)
    items = sources(m)
    optics = D.Z.E.bank()[2]
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,len(items),3):
            r,p,w,c,latch = items[i]
            t = w['ticks'][0]
            key = S.W.key([t],None,0)
            q,eta = S.P.K.predict(t['x'],optics)
            z = actions(key)
            def motion(v):
                return S.P.T.motion(t['ref'],m.limits,q,eta,v)
            def measure(v):
                s = S.D.score(a,sim,c,latch,motion(v))
                score = S.P.T.C.F.B.cost(s)
                if mode=='wins':
                    score = np.where(s['legal'],score,0.)
                return np.stack([s['legal'],score],1)
            noise = innovations(i)
            variants = []
            for mode in MODES:
                init = 'coverage' if mode=='wins' else mode
                start = Q.initial(init,z,order.get(init),noise[0])
                moves,out,ids = Q.practice(start,noise,measure)
                variants.append((moves,out,ids))
            moves,out,ids = map(np.stack,zip(*variants))
            won = out[:,:,0].astype(bool)
            shifts = np.zeros((len(MODES),24,2),bool)
            if won.any():
                unique,inverse = np.unique(moves[won],axis=0,return_inverse=True)
                u = motion(unique)
                np.testing.assert_array_equal(S.D.score(a,sim,c,latch,u)['legal'],np.ones(len(u)))
                for j,dz in enumerate([-.001,.001]):
                    cut = S.A.shifted(a,c,dz)
                    shifted = S.D.score(a,sim,cut,latch,u)['legal']
                    shifts[:,:,j][won] = shifted[inverse]
            rows.append(dict(i=i,prefix=r['prefix'],key=key,moves=moves,out=out,ids=ids,shifts=shifts))
            print(i,won.any(1).astype(int),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def report():
    parts = []
    files = [Path(__file__),PLAN]
    for j in range(3):
        f = ROOT/f'part-{j}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as g:
            parts.append(dict(g))
    take = np.argsort(np.concatenate([d['i'] for d in parts]))
    d = {k:np.concatenate([a[k] for a in parts])[take] for k in parts[0]}
    np.testing.assert_array_equal(d['i'],np.arange(43))
    assert len(set(d['prefix']))==43
    y = d['out'][:,:,:,0].astype(bool)
    stable = d['shifts'].all(3)
    assert not (stable&~y).any()
    order = Q.load()[2]
    for i in range(43):
        z = actions(d['key'][i])
        noise = innovations(i)
        for j,mode in enumerate(MODES):
            init = 'coverage' if mode=='wins' else mode
            start = Q.initial(init,z,order.get(init),noise[0])
            stream = iter(d['out'][i,j].reshape(4,6,2))
            moves,out,ids = Q.practice(start,noise,lambda _:next(stream))
            np.testing.assert_allclose(d['moves'][i,j],moves,atol=1.e-11)
            np.testing.assert_array_equal(d['ids'][i,j],ids)
            assert y[i,j,ids[-1]]==y[i,j].any()
    np.testing.assert_array_equal(y[:,0,:6],y[:,-1,:6])
    np.testing.assert_array_equal(stable[:,0,:6],stable[:,-1,:6])
    assert (d['out'][:,-1,:,1][~y[:,-1]]==0).all()
    results = {}
    for j,mode in enumerate(MODES):
        ids = d['ids'][:,j,-1]
        selected = stable[np.arange(43),j,ids]
        results[mode] = dict(curve=[int(y[:,j,:k].any(1).sum()) for k in (1,6,12,18,24)],
                             paired=int(selected.sum()),available=int(stable[:,j].any(1).sum()))
    c,w = results['coverage'],results['wins']
    better = all(c['curve'][1]>=b['curve'][1]+4 and c['curve'][-1]>=b['curve'][-1]
                 and c['paired']>=b['paired'] for b in [results[n] for n in ('local','posture')])
    errors = c['curve'][-1]>=w['curve'][-1]+3 and c['paired']>=w['paired']
    return dict(pins=S.W.T.G.B.A.pins(files),results=results,passed=better,errors=errors,
                selection=c['available']>=c['paired']+6)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['results'],s['passed'],s['errors'],s['selection'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
