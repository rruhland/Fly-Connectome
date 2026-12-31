import numpy as np
from scripts.continual import rival_flight as flight, rival_flight_pilot as pilot


def test_triggers_and_missing_packet():
    p=[.2,-.76,.93,.3,-4.3,.12]
    assert flight.eligible(8,p)
    assert not flight.eligible(8,None)
    assert not flight.eligible(5,p)
    assert not flight.eligible(8,p[:4]+[4.,.12])
    assert not flight.eligible(8,p[:-1]+[np.nan])
    assert not flight.eligible(31,p)


def test_correction_uses_no_new_position_or_command_past_known_span():
    n=np.zeros((46,5))
    other=n.copy()
    other[25:]=.5
    r=np.arange(10.)
    a=flight.drive(n,9,1.,r)
    b=flight.drive(other,9,-1.,r)
    np.testing.assert_array_equal(a[0,:9],n[:9])
    np.testing.assert_array_equal(a[0,25:],n[25:])
    np.testing.assert_array_equal(a[0,:25]*[-1,1,1,1,-1],b[0,:25])
    assert np.abs(flight.drive(other,9,1.,r*60.)).max()==.8


def test_all_earlier_tape_scores_repeat_and_selection_prioritizes_natural_wins():
    with np.load(pilot.STORE) as test,np.load(pilot.TRAIN) as p:
        np.testing.assert_array_equal(test["legal"][:,0],p["legal"][:,0])
        np.testing.assert_array_equal(test["exit"][:,0],p["exit"][:,0])
        assert pilot.selected(test["legal"],test["exit"],test["jerk"])==4
        z=np.zeros((5,2),bool)
        z[0,0]=True
        z[1:,1]=True
        assert pilot.selected(z,np.zeros((5,2,5)),np.zeros((5,2)))==0


def test_held_game_cannot_teach_its_own_fit():
    opt,p=pilot.load(set())
    X=pilot.fit.features(opt,p)
    keep=p["key"][:,0]!=0
    base=pilot.fit.fit(X,p,keep)
    for field in ("z","exit","approach"):
        p[field][~keep]=20.
    b=pilot.fit.fit(X,p,keep)
    np.testing.assert_array_equal(base.weights,b.weights)
    np.testing.assert_array_equal(base.effect,b.effect)
