"""Public camera motor transfer of rising strokes to other arrivals."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2035_camera_lift as B
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2036_lift_transfer')
PLAN = ROOT/'protocol.json'
T,W,C,P,S = B.T,B.W,B.C,B.P,B.C.S


def lessons(records):
    bank = []
    for r in records:
        if r['i']>=W.N:
            continue
        for k in ('prior','learned'):
            if r[k]['paid']:
                bank.append(dict(i=r['i'],launch=r['launch'],kind=k,z=r[k]['z']))
    return bank


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(B.__file__),Path(B.K.__file__),Path(S.__file__),B.PLAN,
        B.K.DATA,B.ROOT/'summary.json',C.PLAN,C.ROOT/'summary.json',T.G.M.ROOT/'summary.json']
    rows = B.report()['rows']
    bank = lessons(rows)
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),bank=bank,
        method='Keep every winning rising stroke produced on earlier 37 gaps. '
        'No use of later lessons. Reapply its own optical map and fixed z to all '
        '220 arrivals. Check all source awards. Compare to TT2013 with online '
        'memory carried across 87 later approaches. Use TT1951 decision unchanged, '
        'no search or other labels in player. Count available rescues and damage '
        'to ordinary wins, including the previously uncovered 15.',
        gate='Require at least four new later faults covered and at least two '
        'additional online awards vs TT2013. Require no more than two ordinary '
        'wins lost, no decline vs frozen and gains over cold and shuffled.'))


def command(t,limits,fit,lesson):
    q,eta = B.K.predict(t['x'],fit,lesson['kind']=='learned')
    return T.motion(t['ref'],limits,q,eta,lesson['z'])[0]


def run(slot):
    slot = int(slot)
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    with np.load(B.K.DATA) as d:
        fit = dict(d)
    rows,x,y = C.E.R.previous()
    assert {r['launch'] for r in p['bank']}.isdisjoint(r['launch'] for r in rows[W.N:])
    seen = {rows[l['i']]['release'] for l in p['bank']}
    assert seen.isdisjoint(r['release'] for r in rows[W.N:188])
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    results = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(B.samples(m)):
            if i%4!=slot:
                continue
            assert r['prefix']==rows[i]['prefix']
            if i>=188:
                assert W.L.H.A.A.finger(pt['shot']) not in seen
            t = w['ticks'][0]
            u = np.zeros((len(p['bank']),32,5))
            for k in ('prior','learned'):
                idx = [j for j,l in enumerate(p['bank']) if l['kind']==k]
                if not idx:
                    continue
                q,eta = B.K.predict(t['x'],fit,k=='learned')
                u[idx] = T.motion(t['ref'],m.limits,q,eta,[p['bank'][j]['z'] for j in idx])
                np.testing.assert_array_equal(u[idx[0]],command(t,m.limits,fit,p['bank'][idx[0]]))
            out = B.D.score(a,sim,c,latch,np.concatenate([B.D.tape(pt,w['t'])[None],u]))
            assert out['legal'][0]==y[i,0]
            results.append({k:out[k][1:] for k in ('legal','exit','approach','landing')})
            if len(results)%10==0:
                print(i,flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([v[k] for v in results]) for k in results[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def load():
    bank = _read(PLAN)['bank']
    rows,x,y,added,_ = C.load()
    old = np.hstack([y,added])
    new = np.empty((len(y),len(bank)),bool)
    for slot in range(4):
        f = ROOT/f'part-{slot}.npz'
        m = _read(f.with_suffix('.json'))
        assert m['plan']==_hash(PLAN) and m['data']==_hash(f)
        with np.load(f) as d:
            new[slot::4] = d['legal']
    assert all(new[l['i'],j] for j,l in enumerate(bank))
    return rows,x,old,new,bank


def report():
    rows,x,old,new,bank = load()
    full = np.hstack([old,new])
    modes = {k:S.evaluate(x,full,k,W.N) for k in S.MODES}
    a = modes['online']
    original = C.report()['results']['expanded']['online']
    assert len(a['actions'])==87
    src = _read(T.G.M.ROOT/'summary.json')['rows']
    groups = {}
    for name,test in [('all',lambda v:True),('gap',lambda v:not v['outcomes'][-1]),
         ('repeated',lambda v:v['multiple'] and v['previous_multiple']),
         ('low',lambda v:v['projected'][1]<1.),('deep',lambda v:v['v']['depth']>=1.1)]:
        idx = np.array([v['i'] for v in src if test(v)])
        prev = old[idx,np.array(original['actions'])[idx-W.N]]
        after = full[idx,np.array(a['actions'])[idx-W.N]]
        groups[name] = dict(n=len(idx),ordinary=int(old[idx,0].sum()),previous=int(prev.sum()),
              online=int(after.sum()),available=int(full[idx].any(1).sum()),
              extra=idx[~old[idx].any(1)&new[idx].any(1)].tolist(),
              rescued=idx[~prev&after].tolist(),lost=idx[prev&~after].tolist())
    passed = (len(groups['all']['extra'])>=4 and a['paid']>=original['paid']+2 and a['lost']<=2
              and a['paid']>=modes['frozen']['paid'] and a['paid']>max(modes[m]['paid'] for m in ('cold','shuffled')))
    paths = [PLAN]+[ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(4)]
    return dict(pins=W.T.G.B.A.pins(paths),groups=groups,results=modes,passed=passed,
                totals=new[W.N:].sum(0).tolist())


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['groups'],{k:v['paid'] for k,v in s['results'].items()},s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
