import numpy as np

from scripts.experimental import tt848_lateral_consensus as M, tt849_central_transfer as T
from scripts.experimental.tt4_transfer_trial import _read,_hash

V,W = M.V,M.W


def test_projected_models_and_causal_joint_commands():
    m = M.Motor()
    old = M.D.Motor()
    r = _read(M.path(2,1,'trio'))
    w = r['live']['points'][0]['windows'][0]
    h = w['pre']+w['ticks'][:11]
    assert abs(W.L.view(h[14]['x'])[1])>.2
    d = W.moves(old,m.policy.models,h)
    target = V.blend(d)[1]
    for j,t in enumerate(h[14:]):
        actual = m.policy.read(j,t['x'])[0]
        np.testing.assert_allclose(actual[j:] if j==10 else actual[j],
                                   target[j:] if j==10 else target[j],atol=1.e-12)
    x = np.array(h[14]['x'])
    x[[0,3]] = 0.
    np.testing.assert_array_equal(m.policy.read(0,x)[0],old.policy.read(0,x)[0])
    assert not m.policy.active


def test_trio_is_the_only_promoted_prediction_rule():
    for module in (W,V,T):
        s = _read(module.ROOT/'summary.json')
        assert s['protocol']==_hash(module.PLAN)
        if module is T:
            assert T.stats(s['rows'])==s['stats'] and s['choice'] is None
        else:
            assert W.A.R.stats(s['rows'])==s['stats']
            assert s['best']==(4 if module is V else None)
    s = _read(V.ROOT/'summary.json')
    assert s['stats']['legal']==[311,330,331,330,337] and s['stats']['lost'][4]==3


def test_lateral_pilot_and_control_memory():
    s = _read(M.ROOT/'pilot.json')
    assert not s['advance'] and s['protocol']==_hash(M.PLAN)
    for f,h in s['files'].items():
        assert _hash(M.ROOT/f)==h
    for role in M.ROLES:
        for n,state in enumerate(_read(M.PLAN)['starts']):
            for i in M.indices(4):
                r = _read(M.path(n,i,role))
                assert r['start']==state
                state = r['end']
                assert r['score']==s['results'][role]['scores'][4*n+i//2]
    a = s['results']['trio']
    assert a['total']==385 and a['replies']==381 and a['median']==17
    assert a['rate']<.99
    g = _read(M.path(2,1,'trio'))['live']
    assert [(p['opening_count'],p['closing_count']) for p in g['points']]==[(0,41),(41,62)]
    assert g['points'][-1]['reason']=='arm_fault'
