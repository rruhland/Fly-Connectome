import json
import pytest
from scripts.continual import return_revision as study


def test_lock_and_stop():
    def reads():
        yield .2, None, 3, None
        yield .3, 6, 6, None
        yield .4, 9, 8, (.55,1.07)
        raise AssertionError("future read")
    p = study.forecast(reads())
    assert p['arrival'] == .5 and p['usable']
    assert p['signed'] == pytest.approx(.125*study.G)
    assert p['reverse'] == pytest.approx(.075*study.G)
    assert p['optical'] == 1.07


def test_late_and_missing():
    assert study.forecast([(.2,None,1,None)]) == {}
    p = study.forecast([(.3,6,6,None),(.5,6,0,(.53,1)),(.6,6,-3,(.9,2))])
    assert not p['usable'] and p['read'] == .5
    assert study.grade(p,[]) == {'touch':False,'powered':False}
    report = study.comparison([dict(p, room=1, at=.51, speed=1.2)],fallback=True)
    assert report['timing_ms'] == pytest.approx(dict(arrival=10.,revised=10.))
    assert report['speed']['signed'] == report['speed']['base']


def test_discrete_gravity():
    total = 0
    for cycle in range(12):
        for k in range(1,23):
            f = {5:.21,21:.96}.get(k,(k-(k>5)-(k>21))/20)
            total += int(k not in (6,22))
            assert study.kicks((cycle+f)/30) == total
    grade = study.grade({'first':.3,'read':.4},
                        [{},dict(time=.3,rise=.045,speed=.06,outgoing=[0,0,1]),dict(time=.5)])
    assert grade['speed'] == pytest.approx(.962) and grade['early'] and grade['powered']


def test_pins_and_reproduction():
    expected = json.loads((study.ROOT/'results.json').read_text())
    actual = study.run()
    assert expected.pop('cpu') > 0 and actual.pop('cpu') > 0
    assert actual == expected
