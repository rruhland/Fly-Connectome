import numpy as np
from scripts.experimental import tt840_balanced_drive as B, tt842_full_opening as C
from scripts.experimental.tt4_transfer_trial import _read,_hash

A,F = B.A,B.F


def test_equivalent_regression_weights_and_balance():
    m = B.D.Motor()
    bank = B.bank(m)
    t = _read(C.ROOT/'lesson-00.json.gz')['history']
    for j,points in bank.items():
        x = t[j+14]['x']
        model = m.policy.policy[j]
        idx,w,hat = A.weights(model,A.T.L.key(x))
        np.testing.assert_allclose(hat@model.y[idx],model.predict(A.T.L.key(x)),atol=1.e-10)
        np.testing.assert_allclose(B.balance(bank,j,model,x,np.zeros(2)),m.policy.read(j,x)[0],atol=1.e-10)
        np.testing.assert_allclose(points[:,1:3],A.donors(j))
        assert abs(sum(w)-1.)<1.e-12


def test_forecast_and_later_outcomes():
    for module in (A,F):
        s = _read(module.ROOT/'summary.json')
        assert s['protocol']==_hash(module.PLAN) and s['rows']==_hash(module.ROOT/'rows.json.gz')
        assert s['n']==1798
    assert _read(A.ROOT/'summary.json')['choice'] is None
    s = _read(F.ROOT/'summary.json')
    assert s['advance'] and s['bias']
    assert F.stats([v for v in _read(F.ROOT/'rows.json.gz') if v['n']])==s['held']
    assert s['held']['scores']['carry']['same']==11
    u = _read(B.ROOT/'summary.json')
    assert u['choice'] is None and u['held']['legal']==[28,27,18,26]


def test_authority_probes_share_public_inputs():
    q = _read(C.ROOT/'summary.json')
    s = _read(C.M.ROOT/'summary.json')
    assert not q['advance'] and not s['advance'] and s['stats']==q['stats']
    assert q['stats']['save']==1 and q['stats']['loss']==0
    for i in range(7):
        a = C.ROOT/f'lesson-{i:02}.json.gz'
        b = C.M.ROOT/f'trial-{i:02}.json.gz'
        assert _hash(a)==q['files'][i] and _hash(b)==s['files'][i]
        x,y = _read(a),_read(b)
        assert x['case']==y['case']
        assert x['onset']+6==x['case']['cut'] and x['history'][:15]==y['history'][:15]
        assert x['replay']['legal']==y['replay']['legal']
