import pytest
from scripts.continual import seen_contact_score as study


def test_contact_at_intersection_and_no_sample_from_future():
    g = 9.81
    pts = [(t,.026+max(-1.7*t,1.25*t)-.5*g*t*t) for t in (-.070,-.038,-.006,.026,.058)]
    assert study.run.crossing(pts,g)==pytest.approx(0)
    with pytest.raises(AssertionError):
        study.run.lows([(0.,[dict(t=.1,z=1)])],g,.05)


def test_missed_identity_stays_visible():
    d = study.load(study.ROOT/'results.json',set())
    assert study.train(d['data'][study.first.ROOT.name])==d['model']
    for k,v in d['data'].items():
        assert study.measure(v,d['model'])==d['panels'][k]
    a = next(r for r in d['data'][study.fresh.ROOT.name] if r['seed']==101235)
    assert a['error']>350
