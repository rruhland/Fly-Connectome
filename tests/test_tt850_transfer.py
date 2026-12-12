from pathlib import Path
from statistics import median
import numpy as np
from scripts.experimental import tt851_transfer_audit as A, tt856_broad_transfer as V
from scripts.experimental import tt857_lesson_exchange as E
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_historical_carry_and_first_difference():
    X = A.X
    s = _read(X.ROOT/'summary.json')
    p = _read(X.PLAN)
    assert s['protocol']==_hash(X.PLAN) and not s['advance']
    for role in X.ROLES:
        scores = []
        for n in range(2):
            state = p['start']
            for i in range(12):
                f = X.path(n,i,role)
                assert s['files'][f.name]==_hash(f)
                g = _read(f)
                assert g['start']==state and g['complete']
                assert g['points'][-1]['reason']=='arm_fault'
                assert g['returns']==X.J.S.match.verify_stream(g,p['decks'][n],i)
                scores.append(g['returns'])
                state = g['end']
        r = s['results'][role]
        assert r['scores']==scores and r['median']==median(scores)
    assert [s['results'][r]['zeros'] for r in X.ROLES]==[3,6]
    a = _read(A.ROOT/'mixed.json')
    assert all(_hash(Path(k))==v for k,v in a['pins'].items())
    assert sum(x['delta'] for x in a['changes'] if x)==a['net']==4
    assert a['results']['trio']['predictions']['locked']['differs']==0


def test_long_native_points():
    for n,i,count in [(0,0,361),(1,6,254)]:
        w = _read(A.X.ROOT/f'witness-{n}-{i:02}.json.gz')
        assert all(_hash(Path(k))==v for k,v in w['pins'].items())
        assert w['historical'] and w['stretches']==[count] and count==w['returns']==w['replies']
        assert w['nearest']>.014 and w['terminal']>0
        p, = _read(A.X.path(n,i,'trio'))['points']
        proof, = w['points']
        assert proof['clearance']['clear'] and not proof['clearance']['penetration_samples']
        for k in ('actions','events','placements'):
            assert proof[k+'_sha256']==A.digest_json(p[k])


def test_broader_reissue():
    s = _read(V.ROOT/'comparison.json')
    n = _read(V.ROOT/'native-audit.json')
    assert not s['advance'] and s['trio']['summary']==_hash(V.ROOT/'summary.json')
    assert s['trio']['legal']==n['paid']==n['replies']==56
    assert n['completed']==12 and n['no_delivery']==1 and n['penetration']==0
    assert s['trio']['cells']<s['old']['cells']


def test_lesson_changes():
    s = _read(E.ROOT/'summary.json')
    assert s['protocol']==_hash(E.PLAN) and s['choice']==10
    counts = np.zeros((2,2,4),int)
    banks = [E.bank(i) for i in (2,3)]
    for r in s['rows']:
        i,j,k,t = [r[key] for key in ('dst','src','idx','cut')]
        a = r['actual']
        assert a['arrival']==banks[i][0]['arrival']
        u = E.issue(banks[i][1],banks[j][2][k][0],t)
        if i==j:
            u[t+8:] = banks[i][2][k][1][t+8:]
        assert a['commands']==A.digest_json(u.tolist())
        counts[i,j,E.CUTS.index(t)] += a['legal']
    assert counts.tolist()==s['counts'] and counts[:,:,3].tolist()==[[2,4],[1,0]]
