from copy import deepcopy
import json

import pytest

from scripts.continual import measured_gap_score as s


def send(v,t,visible=True,hand=True,active=True,stamp=None,offset=0.):
    w = {'ball':[4.,7.,5.], 'stamp':t if stamp is None else stamp} if hand else None
    return v.position(dict(stamp=t,ball=[10.,20.+offset,10.] if visible else None,face=[10.,40.,52.]),
                      w,t+.01,active)


def lock():
    v = s.trial.Gap()
    for j in range(-6,1):
        send(v,j*.032)
    assert v.anchor==(0.,0.,.04)
    return v


def test_missing_is_never_invented_and_gap_can_chain():
    v = lock()
    for j in (1,3):
        assert send(v,.032*j,False) is None and v.previous is None
        answer = send(v,.032*(j+1),offset=j+1)
        assert answer and answer['vz']==pytest.approx(-.0625)
    assert len(v.events)==2


@pytest.mark.parametrize('props',[dict(active=False),dict(hand=False),dict(stamp=-.015),
                                  dict(offset=150.)])
def test_requires_activity_pair_timing_and_speed(props):
    v = lock()
    send(v,.032,False)
    assert send(v,.064,**props) is None and not v.events


def test_elapsed_and_consecutive_missing():
    v = lock()
    send(v,.032,False)
    w = deepcopy(v)
    send(v,.048,False)
    assert send(v,.080) is None
    assert send(w,.086) is None
    with pytest.raises(ValueError):
        send(w,.14,stamp=.16)


def test_no_substitution_for_ordinary_velocity():
    v = lock()
    assert send(v,.032,hand=False,offset=1.) and not v.events


def test_rebuild_all_endpoints():
    for g in range(4):
        proof = json.loads((s.ROOT/f'check-{g}.json').read_bytes())
        for r,item in zip(s.read(s.trial.path(g)),proof['rows'],strict=True):
            assert s.validate(r,True)==item['events']
        for r in s.read(s.sim.path(g,'cap')):
            assert not s.validate(r,False)
