"""Verify direct pitch commands, causal history and motor-only scoring."""
import numpy as np
import pytest

from scripts.bouncing.advance_audit import opening
from scripts.bouncing.advance_fit import sweep
from scripts.continual.bounce_advance import Advance, allowance, opening_ticks
from scripts.continual.bounce_window import Window


def project(action,offset,stride,weight):
    return action.copy()


def window():
    return Window(np.zeros(5),np.tile([-1.,1.],(5,1)),-np.ones((3,5)))


def call(rule,wrist,*,offset=0.,weight=0.):
    q = np.zeros(5)
    q[3] = np.radians(offset)
    action = np.array([.01,-.05,.05,wrist/5.,.01])
    out = rule(action,q,np.full(5,np.deg2rad(5.)),weight)
    np.testing.assert_array_equal(out[[0,1,2,4]],action[[0,1,2,4]])
    return out[3]*5


def test_allowance_and_braking():
    w = window()
    np.testing.assert_allclose(np.degrees(allowance(w)),.44897222222)
    assert np.all(allowance(w,"brake")>allowance(w))
    assert np.all(allowance(w)==allowance(w,"local"))


def test_fitted_envelope_and_rounding():
    models = np.array([[10.,250.,25.,1.],[10.5,900.,60.,.3],[10.5,80.,35.,.1]])
    assert opening_ticks(models)==15
    study = sweep(models)
    assert study["sweep"][14]["matched"]==3
    assert study["sweep"][13]["matched"]<3
    assert opening_ticks([[0.,250.,10.,1.]])==0


@pytest.mark.parametrize("bad",[[],[[1,2,3]],[[10,np.nan,25,.3]],[[10,50,-1,.3]]])
def test_reject_invalid_models(bad):
    with pytest.raises(ValueError):
        opening_ticks(bad)


def test_discount_only_actual_extra_and_only_once():
    rule = Advance(project,window(),ticks=15)
    assert call(rule,-.25)==pytest.approx(-15*360/4095)
    # Travel limited to 0.5 degrees. The original proposal already included 0.25.
    assert call(rule,-1.,offset=-.5)==pytest.approx(-.75)
    assert call(rule,-1.,offset=-1.25)==pytest.approx(-1.)


def test_no_reversal_or_spurious_recovery():
    rule = Advance(project,window(),"maximum")
    assert call(rule,.4)==pytest.approx(-1.75)
    assert call(rule,-.5,offset=-1.75)==pytest.approx(0.)
    assert call(rule,-.7,offset=-1.75)==pytest.approx(-.7)
    rule = Advance(project,window(),"maximum")
    assert call(rule,-.4)==pytest.approx(-1.75)
    assert call(rule,.5,offset=-1.75)==pytest.approx(.5)


def test_direction_and_response_gate():
    w = window()
    assert call(Advance(project,w,"maximum"),-.3,weight=.4)==pytest.approx(-.3)
    assert call(Advance(project,w,"upward",ticks=15),.5)==pytest.approx(.5)
    assert call(Advance(project,w,"relative",ticks=15),-1.5)==pytest.approx(-1.5)
    w.vertical *= -1
    assert call(Advance(project,w,"maximum"),-.3)==pytest.approx(-.3)
    assert not Advance(project,w)(np.zeros(5),np.zeros(5),np.ones(5),0.).any()


def test_forecast_requires_previous_lift_or_current_request():
    first = Advance(project,window(),"predict",ticks=15)
    assert call(first,.5)==pytest.approx(.5)
    assert first.following is None
    assert call(first,-1.,offset=.5)==pytest.approx(-1.)
    second = Advance(project,window(),"predict",ticks=15,previous=first.following)
    assert call(second,.4)==pytest.approx(-.6)
    assert call(second,-1.5,offset=-.6)==pytest.approx(-.5)
    assert second.following==pytest.approx(np.deg2rad(1.5))
    assert call(Advance(project,window(),"predict",ticks=15,previous=0.),.4)==pytest.approx(.4)


def test_short_late_or_downward_commands_are_distinct():
    r = dict(at=100,hits=[dict(ms=190)],lag_ms=60,targets=[[100,0,0,0,-5,0]])
    assert opening(r,1.)=="short"
    assert opening(r,.2)=="lift"
    r["targets"][0][4] = 5
    assert opening(r,.2)=="down"
    r["lag_ms"] = 90
    assert opening(r,.2)=="late"
    r["hits"] = []
    assert opening(r,.2)=="missing"
