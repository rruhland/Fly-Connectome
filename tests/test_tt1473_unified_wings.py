from pathlib import Path
import numpy as np
from scripts.experimental import tt1473_unified_wings as C, tt1474_transfer_credit as B
from scripts.experimental import tt1475_context_value as V, tt1476_rehearsal as R
from scripts.experimental import tt1477_left_average as L, tt1478_motion_stability as S
from scripts.experimental.tt4_transfer_trial import _hash,_read


def summary(m):
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    return s


def test_independent_approaches_and_source_split():
    p = _read(C.PLAN)
    assert _hash(C.DATA)==summary(C)['data']
    assert p['rows']==list(C.index()) and len(p['extras'])==19
    rows = summary(B)['rows']
    assert len(rows)==len({r['prefix'] for r in rows})==72
    assert [r['prefix'] for r in rows]==[r['prefix'] for r in p['rows']]
    for field in ('launch','release'):
        train = {r[field] for r in rows if r['train']}
        test = {r[field] for r in rows if not r['train']}
        assert train.isdisjoint(test) and len(train)==4
    assert all(r['paid']==r['legal'][0] for r in rows)


def test_action_credit_only_changes_after_feedback():
    from copy import deepcopy
    rows = summary(B)['rows']
    with np.load(B.DATA) as f:
        anchors = f['anchors']
    s = B.evaluate(rows,anchors)
    assert s==summary(B)['stats']
    assert s['legal']==[18,17,17,17,8,18,14] and not s['passed']
    # Reverse all hidden counterfactual outcomes. Online decisions must match.
    fake = deepcopy(rows)
    for picks,r in zip(s['choices'],(r for r in fake if not r['train']),strict=True):
        r['legal'] = [y if k==picks[1] else not y for k,y in enumerate(r['legal'])]
    other = B.evaluate(fake,anchors)
    assert np.array_equal(np.asarray(s['choices'])[:,1],np.asarray(other['choices'])[:,1])


def test_deleted_launch_equals_independent_refit():
    rng = np.random.default_rng(407)
    rows = [dict(launch=l,release=r) for l,r in [(1,3),(2,4),(1,3),(5,6),(7,6)]]
    n = len(rows)
    k = V.kernel(rng.normal(size=(n,8)),rng.normal(size=(n,V.M-1,10)),False)
    y = rng.normal(size=(len(k),2))
    use = np.arange(len(k))%V.M<10
    pred = V.predict(k,y,rows,use)
    for i,r in enumerate(rows):
        train = np.repeat([s['launch']!=r['launch'] and s['release']!=r['release']
                           for s in rows],V.M)&use
        coef = np.linalg.solve(k[np.ix_(train,train)]+.55*np.eye(sum(train)),y[train]-.25)
        expected = .25+k[i*V.M:i*V.M+10,train]@coef
        np.testing.assert_allclose(pred[i,:10],expected,rtol=0.,atol=1e-10)
        assert np.isneginf(pred[i,10:]).all()
    assert summary(V)['stats']['all']['legal']==[24,26,28,13,24,25]


def test_practice_stopping_and_independent_jitter():
    s = summary(R)
    assert R.stats(s['rows'])==s['stats']
    assert s['stats']['solved'][0]==[17,17,3,8] and not s['stats']['passed']
    for r in s['rows']:
        f = R.ROOT/f"case-{r['i']:02}.json.gz"
        z = _read(f)
        assert _hash(f)==r['digest'] and z['protocol']==s['protocol']
        for v,h in zip(z['roles'],z['costs'],strict=True):
            assert len(h)==(v['round'] or R.ROUNDS)*R.N
            assert all(c>=1. for c in h[:-R.N])
            assert (min(h)<1.)==bool(v['round'])
    t = summary(S)
    assert S.stats(t['rows'])==t['stats']
    assert t['stats']['accepted']==[24,26,27,15,25]
    test = S.checks(7,[np.zeros((32,5))]*2)
    np.testing.assert_array_equal(test[:13],test[13:])
    np.testing.assert_array_equal(test[1:7],-test[7:13])


def test_mean_excludes_evaluation_and_tracks_the_original_mean():
    p = _read(L.PLAN)
    with np.load(L.BANK) as f:
        bank = dict(f)
    assert not set(bank['ids']) & set(map(int,p['deck']['fingerprints']))
    assert len(bank['ids'])==p['kept']
    for r in summary(B)['rows'][:4]:
        t,_ = V.packet(r)
        mean = L.average(bank,t,p['fixed'])
        np.testing.assert_allclose(mean,B.A.targets(t,p['fixed'],bank)[0][0])
    s = summary(L)
    assert s['audit']==_hash(L.ROOT/'replay/summary.json')
    assert len(s['stats']['scores'])==8
