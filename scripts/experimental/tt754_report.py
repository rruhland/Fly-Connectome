"""Recompute online threshold, signed eligibility, joint commands and full native credit."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys
import numpy as np
from . import tt754_tolerance_course as P, tt613_witness as W, tt708_geometry as geo
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

M,T,C = P.M,P.T,P.C
A = P.G


def brief(scores):
    return dict(scores=scores,total=sum(scores),median=median(scores),zeros=scores.count(0),
                best=max(scores),ge30=sum(y>=30 for y in scores))


def study(p,role,n,model,prior):
    memory = P.Memory(role)
    files,games,trace = [],[],[]
    counters = Counter()
    for i in range(n):
        if role=='reset':
            memory = P.Memory(role)
        f = T.path(role,i)
        z = _read(f)
        src = A.ROOT/f'rolling-{i:02}.json.gz' if role=='frozen' else T.path('frozen',i)
        if z['source'] is None:
            assert i==20 and role in ('carry','reset') and z['reused']==0
            assert z['independent']==_hash(Path(__file__).with_name('tt754_independent.py'))
        else:
            assert z['source']==_hash(src)
        assert z['start']==memory.state()
        assert z['role']==role and z['index']==i and z['complete'] and z['protocol']==_hash(P.PLAN)
        assert M.A.S.match.verify_stream(z,p['deck'],i)==z['returns']
        files.append(_hash(f))
        games.append(z)
        counters['reused'] += z['reused']
        donor = _read(src) if z['source'] else None
        count = 0
        incoming = None
        for j,pt in enumerate(z['points']):
            if j<z['reused']:
                for k in ['events','placements','actions','card','shot']:
                    assert pt[k]==donor['points'][j][k]
            st = W.W.native_stats(pt['events'])
            count = W.W.validate_record(dict(stats=st),pt,count)['closing']
            rewards = rally_outcomes(pt['events'])
            assert [v['reward'] for v in rewards]==[float(v['legal']) for v in pt['credit']]
            if rewards and incoming is None:
                incoming = T.A.receipts.pair_result(pt,0)['incoming']
            _,memory = P.replay(pt,model,memory,audit=True)
            counters[pt['reason']] += 1
            counters['answers'] += sum(r['powered'] for r in rewards)
            counters['commands'] += sum(len(w['ticks']) for w in pt['windows'])
            for c in pt['credit']:
                e = c['eligibility']
                assert e is not None
                counters['corrections'] += e['action']
                counters['different'] += int(bool(e['action'])!=(e['miss']>=55))
                counters['paid' if c['legal'] else 'fault'] += 1
                if role!='frozen' and 0<=e['miss']<=120:
                    counters['positive' if c['legal'] else 'negative'] += 1
        assert incoming==prior['rows'][i]['incoming'] and incoming is not None
        assert count==z['returns'] and z['end']==memory.state()
        trace.append(dict(cutoff=memory.cutoff(),updates=memory.n))
    r = brief([v['returns'] for v in games])
    assert counters['arm_fault']==n and counters['fault']==n and r['total']==counters['paid']
    r.update(audit=counters,files=files,trace=trace,cpu=sum(z['cpu'] for z in games),geometry=geo.study(games))
    return r


def beats(a,b):
    return a['median']>b['median'] and a['total']>b['total']


def report(n):
    p = T.check()
    model = P.Motor()
    prior = _read(A.ROOT/'summary.json')['result']
    assert [_hash(A.ROOT/f'rolling-{i:02}.json.gz') for i in range(n)]==prior['files'][:n]
    old = _read(C.ROOT/'summary.json')['results']
    r = {k:brief(v['scores'][:n]) for k,v in [('rolling',prior),('drive',old['drive']),('stock',old['stock'])]}
    for role in P.ROLES:
        r[role] = study(p,role,n,model,prior)
    for k,v in r.items():
        print(k,{z:v[z] for z in ['median','total','zeros','best','scores']},v.get('audit',{}))
    a,b,c = r['carry'],r['frozen'],r['rolling']
    extend = any(v['median']>=c['median'] and v['total']>=.9*c['total'] and
                 v['zeros']<=c['zeros'] for v in (a,b))
    learn = n==24 and all(beats(a,r[k]) for k in ['reset','frozen','rolling','drive']) and (
        a['zeros']<=2 and a['audit']['different']>0)
    motor = n==24 and beats(b,c) and beats(b,r['drive']) and b['zeros']<4
    print('extend',extend,'learning',learn,'motor',motor)
    _write(P.ROOT/('pilot.json' if n==12 else 'summary.json'),dict(protocol=_hash(P.PLAN),
        audit=_hash(Path(__file__)),results=r,extend=extend,learning=learn,motor=motor))


def frozen_gate():
    # One sufficient condition is independent of both online runs. Allow the
    # remaining fixed games to use free workers once this side is verified.
    p = T.check()
    prior = _read(A.ROOT/'summary.json')['result']
    fixed = study(p,'frozen',12,P.Motor(),prior)
    old = brief(prior['scores'][:12])
    allow = (fixed['median']>=old['median'] and fixed['total']>=.9*old['total']
             and fixed['zeros']<=old['zeros'])
    print(fixed['scores'],fixed['median'],fixed['total'],old,allow)
    assert allow
    result = dict(protocol=_hash(P.PLAN),audit=_hash(Path(__file__)),extend=True,
                  scope='Frozen arm alone satisfies disjunction. Full audit follows.',fixed=fixed,rolling=old)
    _write(P.ROOT/'frozen-gate.json',result)
    if not (P.ROOT/'pilot.json').exists():
        _write(P.ROOT/'pilot.json',result)


if __name__=='__main__':
    with M.context(),C.context(),P.context():
        if sys.argv[1]=='frozen-gate':
            frozen_gate()
        elif sys.argv[1]=='witness':
            f = P.ROOT/'summary.json'
            summary = _read(f if f.exists() else P.ROOT/'pilot.json')
            W.verify(int(np.argmax(summary['results']['carry']['scores'])))
        else:
            report({'report':24,'pilot':12}[sys.argv[1]])
