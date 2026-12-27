import numpy as np
from scripts.continual import prior_lift_reserve as m


def test_only_observed_speed_counts():
    assert m.choices(None)==m.choices(dict(speed=None))
    assert not m.choices(None)["observed"]
    assert m.choices(dict(speed=.120))["fast"]
    assert m.choices(dict(speed=.119))["slow"]


def test_soft_opening_with_later_lift():
    x = m.grade_speed(dict(n=0,hits=[[.3],[.05],[.125],[.15]],rises=2))
    np.testing.assert_array_equal(x["prefix"],[2,2,0,0,0])
    np.testing.assert_array_equal(x["all"],[2,2,1,1,1])
    assert not m.grade_speed(dict(n=0,hits=[],rises=0))["prefix"].any()


def test_earlier_lesson_retrieved():
    d = m.pair.read(m.RESULT)
    for r in d["rows"]:
        if r["prior"]:
            assert r["choice"]["fast"]+r["choice"]["slow"]==r["choice"]["observed"]
    held = d["stats"]["held"]
    for v in held.values():
        assert v["prefix"][2]==v["n"]<=v["all"][2]
    assert held["fast"]["n"]+held["slow"]["n"]==held["observed"]["n"]+held["reset"]["n"]
