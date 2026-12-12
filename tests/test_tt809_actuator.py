import numpy as np
from scripts.experimental import tt809_early_intercept as E, tt810_motor_memory as M
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_extreme_eligibility_and_full_horizon():
    s = _read(E.ROOT/'summary.json')
    assert s['protocol']==_hash(E.PLAN)
    assert E.stats(s['rows'])==s['pooled']
    assert s['best'] is None and s['pooled']['extreme']==8
    assert all(r['early']>=85 for r in s['rows'])
    m = E.D.Motor()
    _,g = E.E.game('TT786',0)
    a,b = g['points'][0]['windows'][-1]['ticks'][5:7]
    args = E.preview(m,b['x'],b['q'],a['q'],b['ref'])
    d = E.correction(m,E.E.impulse(m),*args)
    assert d.shape==(14,5) and abs(d).max()<=.400000001


def test_update_distributes_over_the_same_transitions():
    rng = np.random.default_rng(10)
    h = rng.normal(size=(21,7))
    y = rng.normal(size=(21,5))
    seed = None,None,np.eye(7),np.zeros((7,5)),np.zeros((7,5))
    a,b = M.Response(seed),M.Response(seed)
    a.update(h[:4],y[:4])
    a.update(h[4:],y[4:])
    b.update(h,y)
    np.testing.assert_allclose(a.w,b.w,atol=1.e-12)
    np.testing.assert_array_equal(seed[2],np.eye(7))
    assert a.n==b.n==21


def test_realized_motor_memory_errors():
    s = _read(M.ROOT/'summary.json')
    f = M.ROOT/'rows.json.gz'
    assert s['rows']==_hash(f) and s['protocol']==_hash(M.PLAN)
    assert M.stats([r for r in _read(f) if r['panel']!='TT775'])==s['held']
    assert s['held']['n']==1758 and not s['advance']
