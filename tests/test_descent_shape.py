import pytest
from scripts.continual import descent_shape_score as study
from scripts.continual.flight_lessons_score import load


def test_descent_shape_uses_only_the_grant_prefix():
    def frames(a,n):
        for i in range(n):
            t = i*.032
            gate = dict(stamp=t,read=t+.01,continuity=[dict(began=0.)],verified=i==n-1)
            yield dict(gate=gate,ball=[32.,100.+1000*(.2*t+.5*a*t*t),20.])
        raise AssertionError("Read past permission")
    for a in (0.,9.81):
        r = study.assess(frames(a,5))
        assert r['acceleration']==pytest.approx(a)
        assert r['veto']==r['strict']==(a>4.905)
    r = study.assess(frames(9.81,2))
    assert r['veto'] and not r['strict']


def test_descent_shape_no_added_permissions():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['panels']).items())
    for rows in d['panels'].values():
        assert all(r['original']>=r['veto']>=r['strict'] for r in rows)
    assert d['event']['seed']==98924 and d['event']['original']
