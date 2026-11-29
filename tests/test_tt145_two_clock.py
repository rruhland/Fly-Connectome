import numpy as np
import pytest

from scripts.experimental import tt145_two_clock as t
from scripts.experimental import tt145_exploratory as e
from scripts.experimental.tt4_transfer_trial import _read


def p(y,vy=-3.5):
    return np.array([.04,y,1.08,.12,vy,.44])


def test_two_distinct_recent_inbound_exposures_are_needed():
    x=t.Admission()
    assert not x.check(40,p(.75),40*t.DT)
    assert not x.check(41,p(.69),40*t.DT)
    assert x.check(42,p(.63),42*t.DT)
    assert not x.check(44,p(.49),44*t.DT)
    assert not x.check(45,p(-.4,3.5),45*t.DT)
    assert not x.check(97,p(.75),97*t.DT)
    assert x.check(99,p(.63),99*t.DT)


def test_counterfactual_must_not_install_into_any_playing_arena():
    q=type('A',(),dict(launches=1,card=None))()
    with pytest.raises(ValueError):t.export.pack(q)
    with pytest.raises(ValueError):t.export.install(q,np.empty(2),False,40)


def test_coupled_early_route_uses_robust_gain_without_displacing_modeled_ordinary():
    yes=dict(legal=[True,True,True],radius=.051,score=.5)
    miss=dict(legal=[False,False,False],radius=None,score=9.)
    weak=dict(legal=[True,False,True],radius=.038,score=.39)
    assert t.choice([miss,weak,yes])==2
    assert t.choice([yes,yes])==0
    assert t.choice([miss,weak])==0
    bad=dict(legal=[True]*3,radius=.075,score=.2)
    assert t.choice([miss,bad])==0


def test_exploratory_tapes_preserve_real_offer_without_implying_a_rescue():
    rows=_read(e.OUT)['rows']
    g=next(r['arms'] for r in rows if r['case']['id']==6500)
    assert all(v['same'] and not v['legal'] and not v['clearance']['penetration_samples'] for v in g.values())
    assert len(g['nested']['early'][0]['issued'])==19
    assert g['nested']['model_error']['at_boundary']==g['stock']['model_error']['at_boundary']
    later=next(r['arms']['stock']['model_error']['at_boundary'] for r in rows if r['case']['id']==7494)
    assert later['observation_ticks_after']==4 and later['open']['vel']>4. and later['reobserve']['vel']<.1
