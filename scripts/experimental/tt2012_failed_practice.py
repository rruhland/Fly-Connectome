"""Does the type of failure inform practice on uncovered arrivals?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2010_earlier_window as E
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2012_failed_practice')
PLAN = ROOT/'protocol.json'
W,D,P = E.W,E.D,E.P
B = W.T.B
ROLES = ['feedback','permuted','cold']


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (E,B,W,W.T,D,P.E)]
    paths += [Path(__file__),E.PLAN,E.H.L.BANK,W.PLAN]
    paths += [W.ROOT/f'part-{i}.{k}' for i in range(3) for k in ('json','npz')]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),roles=ROLES,
        method='Practice the 37 earlier TT1950 arrivals with zero wins among ordinary '
        'and 13 strokes. Perturb the four lowest-cost failures using TT1550 exit and '
        'approach errors. Compare to random order of the 13 and cold draws. Four '
        'batches of 16 then 16 new perturbations of best. Both seeded arms use 13 '
        'sunk trials each beyond the cold cost. Teacher only. No practice labels '
        'or simulator access at deployment.',
        gate='Seek three extra solutions by 16 vs each control and no fewer robust '
        'solutions than cold. Separately test reuse on the later 87 arrivals.'))


def practice(score,z,seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(z))
    noise = rng.normal(size=(4,16,10))
    verify = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
    out = {}
    for role in ROLES:
        trials = []
        cov = np.eye(10)
        for j,n in enumerate(noise):
            if not j:
                if role=='cold':
                    batch = n.copy()
                    batch[0] = 0.
                else:
                    top = (z if role=='feedback' else z[order])[:4]
                    batch = np.tile(top,(4,1))+np.repeat([.08,.2,.4,.7],4)[:,None]*n
            else:
                batch = avg+n@np.linalg.cholesky(cov).T
                batch[:4] = elite
            d = score(batch)
            trials.append(d['legal'].tolist())
            elite = batch[np.argsort(B.cost(d))[:4]]
            avg = elite.mean(0)
            cov = .22*cov+.78*np.cov(elite.T)+.0004*np.eye(10)
        test = score(elite[0]+verify)
        first = np.flatnonzero(trials)
        assert bool(test['legal'][0])==bool(len(first))
        out[role] = dict(first=int(first[0])+1 if len(first) else None,
                chosen=elite[0].tolist(),exit=test['exit'][0,2:5].tolist(),
                stable=int(test['legal'][1:].sum()),trials=trials)
    return out


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows,data = W.load()
    with np.load(E.H.L.BANK) as bank:
        z,coef = bank['z'],bank['coef']
    ids = np.flatnonzero(~data['legal'][:W.N,0].any(1))
    assert len(ids)==37
    results = []
    i = -1
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for group in W.GROUPS[:3]:
            for r,pt,w,c,latch in list(group.load(m,0)):
                i += 1
                if i not in ids[slot::4]:
                    continue
                assert rows[i]['prefix']==r['prefix']
                t = w['ticks'][0]
                def score(params):
                    u = B.motion(t['x'],t['ref'],m.limits,coef,params)
                    return D.score(a,sim,c,latch,u)
                old = {k:data[k][i,0,1:] for k in ('legal','approach','exit')}
                rank = np.argsort(B.cost(old))
                result = practice(score,z[rank],20121212+i)
                results.append(dict(i=i,prefix=r['prefix'],rank=rank.tolist(),**result))
                print(i,[result[k]['first'] for k in ROLES],flush=True)
    assert i==W.N-1
    _write(ROOT/f'part-{slot}.json',dict(rows=results,plan=_hash(PLAN)))


def report():
    parts = [_read(ROOT/f'part-{i}.json') for i in range(4)]
    assert all(p['plan']==_hash(PLAN) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['i'])
    assert len({r['i'] for r in rows})==len(rows)==37
    scores = {k:[sum((v[k]['first'] or 65)<=b for v in rows) for b in (16,32,48,64)]
              +[sum(v[k]['first'] is not None and v[k]['stable']>=12 for v in rows)] for k in ROLES}
    a,b,c = scores.values()
    return dict(scores=scores,passed=a[0]>=max(b[0],c[0])+3 and a[-1]>=c[-1],
            pins=W.T.G.B.A.pins([PLAN]+[ROOT/f'part-{i}.json' for i in range(4)]),rows=rows)


if __name__=='__main__':
    if sys.argv[1]=='report':
        r = report()
        print(r['scores'],r['passed'])
        _write(ROOT/'summary.json',r)
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
