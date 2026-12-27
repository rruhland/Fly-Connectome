import numpy as np
import pytest
from scripts.continual import separate_timing as m


def test_energy_anchors_fall():
    p = np.zeros(121)
    p[107], p[117], p[120] = 1, .31, -.1
    t = 143/600
    first = 1/30+t
    q = m.boost(p,first)
    np.testing.assert_allclose(p[117]+t*p[120],q[117]+t*q[120])
    assert (q[120]-9.81*t)**2-(p[120]-9.81*t)**2==pytest.approx(2*9.81*.080)
    np.testing.assert_array_equal(np.flatnonzero(p!=q),[117,120])
    np.testing.assert_allclose(m.boost(p,first,0),p)
    with pytest.raises(ValueError):
        m.boost(p,0)
    with pytest.raises(ValueError):
        m.boost(p,first,-.04)


def test_independent_changes():
    y = np.array([[[1,1,2,2],[-1,0,1,3],[1,6,2,2]]])
    req = m.requests(y,21)[0]
    np.testing.assert_array_equal(req[:5,0],[8,-8,-8,8,8])
    np.testing.assert_array_equal(req[:5,1],[8,-8,-8,-8,8])
    assert np.all(req[:5,2]==8)
    assert not np.any(req[18:])


def test_power_and_deadline():
    h = np.zeros((3,4,7))
    h[:,1:,:4] = [.06,.050,.03,.3]
    h[1,1,0] = .049
    h[2,2,3] = .4
    v = m.margin(h,.4)
    assert min(v[0])>0 and max(v[1])<0 and v[2,0]>0>v[2,1]


def test_finite_search_replay():
    rows = m.pair.read(m.RESULT)["rows"]
    assert len(rows)==24
    active = [r for r in rows if "energy" in r]
    assert len(active)==22
    for r in active:
        for k in m.MODES:
            a = r[k]
            assert 0<a["unique"]<=640
            for t in a["records"]:
                assert len(t["phases"])==13 and t["floor"]==min(t["phases"])
                assert t["strong"]==min(t["high"])<=t["floor"]
            assert a["max_n"]==max(t["n"] for t in a["records"])
        np.testing.assert_allclose(r["energy"]["records"][0]["hits"][0][2:5],
                                   r["base"]["hits"][0][2:5],atol=1.e-8,rtol=0)
    assert [sum(r[k]["max_n"]>=2 for r in active) for k in m.MODES]==[4,3,7]
