from pathlib import Path
import numpy as np
from scripts.experimental import tt1604_credit_audit as W, tt1606_reward_trace as Z, tt1608_first_motion as K
from scripts.experimental.tt4_transfer_trial import _hash,_read

G,F,V,U = W.G,W.F,W.V,W.V.U


def summary(mod):
    s = _read(mod.ROOT/'summary.json')
    assert s['protocol']==_hash(mod.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(mod.PLAN)['pins'].items())
    return s


def test_cuts_and_practice():
    s = summary(U.C)
    assert s['data']==_hash(U.C.DATA) and len(s['rows'])==29
    t = summary(U)
    assert t['data']==_hash(U.DATA) and len(t['rows'])==126
    assert not set(_read(U.PLAN)['sources'])&{r['launch'] for r in t['rows']}
    for k,v in t['stats'].items():
        assert U.stats([r for r in t['rows'] if r['panel']==k])==v
    assert t['stats']['1543']['possible_warned']==2 and not t['passed']
    with np.load(U.DATA) as f:
        assert f['exit'].shape==(126,61,9)


def test_transfer_feedback():
    s = summary(V)
    assert s['source']==_hash(U.ROOT/'summary.json') and not s['passed']
    train = summary(U)['rows']
    a,b = train[:97],train[97:]
    assert V.compare(a,b)==s['rows']['last']
    # Before the first choice no possible label of the entire test can matter.
    changed = [dict(t,legal=[not v for v in t['legal']]) for t in b]
    assert V.compare(a,changed)[0]['picks']==s['rows']['last'][0]['picks']
    assert s['stats']['transfer']['legal']==[22,23,22,20,23,22,21]


def test_frozen_prior_online_and_cold():
    previous = set()
    for folder,modes,label in [(G.ROOT,G.MODES,'historical'),(F.ROOT,F.MODES,'new')]:
        s = _read(W.ROOT/f'{label}.json')
        assert s['audit']==_hash(Path(W.__file__)) and not s['passed']
        data = {}
        for mode in modes:
            games,t = W.collect(folder,mode)
            assert t==s['summary'][mode] and len(games)==12
            assert all(g['complete'] for g in games)
            data[mode] = games
        decks = [_read(folder/k/'protocol.json')['deck']['fingerprints'] for k in modes]
        assert all(x==decks[0] for x in decks)
        assert previous.isdisjoint(decks[0].values())
        previous.update(decks[0].values())
        for k in modes[1:]:
            assert W.differences(data['online'],data[k])==s['changes'][k]
        if label=='historical':
            assert s['ablation']==W.ablate(data['online']) and s['net']['frozen']==1
        else:
            assert [s['summary'][k]['stats']['total'] for k in modes]==[21,23,23,16]
            assert s['net']['prior']==s['net']['frozen']==-1


def test_rewards_select_the_same_program_with_opposite_effects():
    s = _read(Z.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    assert [Z.measure(f) for f in (G.ROOT,F.ROOT)]==s['rows']
    for i,r in enumerate(s['rows']):
        assert r['paid']==[not i,bool(i)]
        assert r['leave_one_out'][-1]==dict(prefix_stable=True,choice=0)
        change = np.sum([t['contribution'] for t in r['terms']],axis=0)
        np.testing.assert_allclose(np.array(r['before'])+change,r['after'],rtol=0,atol=1.e-12)
        assert r['before'][1]-r['before'][0]<.1<r['after'][1]-r['after'][0]


def test_preparation_comparison():
    u = summary(K.B)
    assert not u['errors'] and len(u['rows'])==23 and u['fixture']==_hash(K.B.DATA)
    s = summary(K)
    assert len(s['rows'])==105
    for k,v in s['stats'].items():
        assert K.stats([r for r in s['rows'] if r['panel']==k])==v
    for r in s['rows']:
        assert np.shape(r['legal'])==(3,40)
    # Arriving at exactly the first six scheduled reference increments makes
    # catch-up coincide with the suffix that was originally intended.
    rng = np.random.default_rng(1608)
    rate = rng.uniform(-.8,.8,(1,32,5))
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    ref = rate[0,:6].sum(0)*limits[0]
    out = K.catch_up(dict(ref=[0.]*5),ref,limits,rate)
    np.testing.assert_allclose(out[:,:26],rate[:,6:],rtol=0.,atol=1.e-12)
    assert not out[:,26:].any()
