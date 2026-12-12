from pathlib import Path

from scripts.experimental import tt1583_standard_replies as A
from scripts.experimental.tt4_transfer_trial import _hash, _read

W, Q, D = A.W, A.Q, A.W.D


def test_enrollment_and_opening_witnesses():
    plan, screen, result = map(_read,(D.PLAN,Q.SCREEN,W.OUT))
    for p in (plan,screen):
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert result['runner']==_hash(Path(W.__file__))
    assert screen['protocol']==_hash(D.PLAN) and result['screen']==_hash(Q.SCREEN)
    avoid = _read(A.M.L.PLAN)['deck']['fingerprints']
    rows = result['rows']
    assert len(plan['cases'])==len({r['fingerprint'] for r in rows})==124
    for r,c,v in zip(rows,plan['cases'],screen['rows'],strict=True):
        assert {k:r[k] for k in c}==c and {k:r[k] for k in v}==v
        assert str(r['launch']) not in avoid and r['fingerprint'] not in avoid.values()
        assert r['active']==(r['offered'] and r['ratio']>1.)
        w = r['witness']
        if w:
            assert w['first']==r['first_unusual']
            assert w['baseline']['legal']==r['archived']
            for k in ('prior','unusual'):
                assert w[k]['legal']==r[k]
        else:
            assert r['first_prior'] is None and not r['active']
            assert r['archived']==r['prior']==r['unusual']
    for k,v in result['groups'].items():
        assert v==W.stats([r for r in rows if r['group']==k])
    assert not result['passed']


def test_rare_standard_replies():
    plan = _read(A.PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    path = A.ROOT/'candidates.json'
    data, result = _read(path),_read(A.RECEIPT)
    assert data['protocol']==_hash(A.PLAN) and result['candidates']==_hash(path)
    first = {}
    for r in sorted(data['candidates'],key=lambda x:x['t']):
        if r['t']<=400:
            first.setdefault(r['f'],r)
    assert list(first.values())[:4]==data['selected']==[r['case'] for r in result['rows']]
    for r in result['rows']:
        assert r['case']['ratio']>1. and r['case']['leg']>0
        assert r['witness']['first']==r['case']['first_unusual']
