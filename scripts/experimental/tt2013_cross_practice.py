"""Do the new strokes solve other failures without displacing older wins?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2012_failed_practice as F
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2013_cross_practice')
PLAN = ROOT/'protocol.json'
E,W,P,D = F.E,F.W,F.P,F.D
H,S = E.H,E.H.L.S


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(F.__file__),Path(S.__file__),F.PLAN,F.ROOT/'summary.json',E.PLAN]
    s = F.report()
    assert _read(F.ROOT/'summary.json')==s
    choices = []
    for r in s['rows']:
        ok = [k for k in F.ROLES if r[k]['first']]
        if ok:
            k = max(ok,key=lambda name:r[name]['stable'])
            choices.append(dict(source=r['i'],mode=k,stable=r[k]['stable'],chosen=r[k]['chosen']))
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),choices=choices,
        method='Retain one legal program per solved earlier gap, highest stability '
        'across 16 probes, ties prefer feedback then permuted. Cross-apply to '
        'all 220 arrivals at onset. Check all sources and baseline awards. '
        'Practice on first 133 only. Evaluate unchanged TT1951 choice on all 87 '
        'later disjoint arrivals with and without new lessons. Assess cross-launch '
        'reuse, optimistic coverage, frozen, cold, shuffled and one-sided updates.',
        gate='Require four newly covered later faults and two more net online wins '
        'than the old 13, more than frozen, shuffled and cold, no more than two '
        'displacements vs ordinary. No action search in the deployed rule.'))


def run(slot):
    slot = int(slot)
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    rows,x,y = E.R.previous()
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    with np.load(H.L.BANK) as bank:
        coef = bank['coef']
    z = np.array([r['chosen'] for r in p['choices']])
    results = []
    i = -1
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for group in (*W.GROUPS,H):
            cases = list(H.load(m,'prior',0) if group is H else group.load(m,0))
            for r,pt,w,c,latch in cases:
                i += 1
                if i%4!=slot:
                    continue
                assert rows[i]['prefix']==r['prefix']
                t = w['ticks'][0]
                moves = F.B.motion(t['x'],t['ref'],m.limits,coef,z)
                s = D.score(a,sim,c,latch,np.concatenate([D.tape(pt,w['t'])[None],moves]))
                assert s['legal'][0]==y[i,0]
                results.append({k:s[k][1:] for k in ('legal','exit','approach','landing')})
                if len(results)%10==0:
                    print(i,flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([v[k] for v in results]) for k in results[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def load():
    p = _read(PLAN)
    source = np.array([r['source'] for r in p['choices']])
    rows,x,y = E.R.previous()
    new = np.zeros((len(y),len(source)),bool)
    for slot in range(4):
        f = ROOT/f'part-{slot}.npz'
        m = _read(f.with_suffix('.json'))
        assert m['plan']==_hash(PLAN) and m['data']==_hash(f)
        with np.load(f) as d:
            new[slot::4] = d['legal']
    assert new[source,np.arange(len(source))].all()
    assert not y[source].any()
    return rows,x,y,new,source


def report():
    rows,x,y,new,source = load()
    full = np.hstack([y,new])
    out = {}
    for k,target in [('original',y),('expanded',full)]:
        out[k] = {m:S.evaluate(x,target,m,W.N) for m in S.MODES}
    ids = np.flatnonzero((np.arange(len(y))>=W.N)&~y.any(1)&new.any(1))
    modes = out['expanded']
    a = modes['online']
    passed = (len(ids)>=4 and a['paid']>=out['original']['online']['paid']+2 and a['lost']<=2
              and a['paid']>max(modes[m]['paid'] for m in ('cold','frozen','shuffled')))
    paths = [PLAN]+[ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(4)]
    return dict(pins=W.T.G.B.A.pins(paths),new=ids.tolist(),passed=passed,
        sources=source.tolist(),reused=int((new[W.N:].sum(0)>0).sum()),results=out)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['new'],s['passed'],s['reused'])
        for k,v in s['results'].items():
            print(k,{m:(r['paid'],r['saved'],r['lost']) for m,r in v.items()})
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
