"""Offline pitch learning and restart controls."""
import numpy as np
import pytest

from scripts.bouncing.resume_audit import check, replay
from scripts.bouncing.resume_score import Comparison
from scripts.continual.bounce_resume import Refresh


def reading(t,angle,goal=-2.):
    return dict(sampled=t,q=np.deg2rad([0,0,0,angle,0]),ref=np.zeros(5),wrote=True,
                issued=np.deg2rad([0,0,0,goal,0]))


@pytest.mark.parametrize("motion,expected",[(0.,0.),(-1.05,.5),(-2.,1.)])
def test_only_completed_exchanges_change_followup(motion,expected):
    log = [reading(.9,0)]
    probe = Refresh(lambda a,b,c,w:w,lambda:(log,1.))
    def ask():
        return probe(None,None,None,.7)
    assert ask()==.7
    log.extend([reading(1.,.8),reading(1.066,-.4)])
    assert ask()==.7
    log.append(reading(1.1,.8+motion))
    assert ask()==pytest.approx(expected)
    log.clear()
    assert ask()==pytest.approx(expected)


@pytest.mark.parametrize("time,angle",[(1.12,-2.),(1.1,6.),(1.1,np.nan)])
def test_reject_missing_or_implausible_response(time,angle):
    log = []
    probe = Refresh(lambda a,b,c,w:w,lambda:(log,1.))
    probe(None,None,None,.4)
    log.extend([reading(1.,0),reading(time,angle)])
    assert probe(None,None,None,.4)==.4
    assert probe.weight is None


def test_donor_resets_and_independent_history():
    for mode in ("pilot20","learn30","controls30"):
        panel = Comparison({},False,mode)
        roles = panel.roles
        memory = {k:k for k in roles if k!="fresh"}
        weights = dict.fromkeys(roles,.3)
        panel.previous = dict.fromkeys(roles,True)
        panel.history(memory,weights)
        assert panel.previous=={"prior":True}
        assert not panel.edge
        assert memory["relative"]==("relative" if mode=="controls30" else "prior")
        for k in roles:
            assert weights[k]==(0. if k in ("relative","online","optical") else .3)


def test_check_rejects_changed_optics_or_premature_commands():
    start = dict(scene=[],initial_tick=1,acquired=True,timing=[20,20,0],
                 shutter=5,lag_ms=30,delay_ms=39,carried=False,weight=0.,
                 edge_enabled=True,at=60,targets=[[60,1,0,0,0,0]])
    row = dict(prior=start,relative=start,online=dict(start,learned=.2))
    check(row,False)
    row["online"]["edge_enabled"] = False
    with pytest.raises(ValueError,match="optical"):
        check(row,False)
    row["online"].update(edge_enabled=True,targets=[[60,0,0,0,0,0]])
    with pytest.raises(ValueError,match="evidence"):
        check(row,False)


@pytest.mark.parametrize("prior,motion,expected",[(.4,-2.,.4),(1.,0.,0.),(1.,-1.05,.5)])
def test_only_weaken_stale_response(prior,motion,expected):
    log = []
    projection = Refresh(lambda a,b,c,w:w,lambda:(log,1.),weaker_only=True)
    assert projection(None,None,None,prior)==prior
    log.extend([reading(1.,.8),reading(1.1,.8+motion)])
    assert projection(None,None,None,prior)==pytest.approx(expected)


def test_switch_keeps_independent_windows():
    panel = Comparison({},True,"switch_check20")
    memory = {k:k for k in panel.roles}
    weights = dict.fromkeys(panel.roles,.6)
    panel.previous = memory.copy()
    panel.history(memory,weights)
    assert panel.previous==dict(prior="prior",warm="warm",weaker="weaker")
    assert memory=={k:k for k in panel.roles}
    assert weights==dict(prior=.6,relative=0.,warm=.6,weaker=.6)


def test_archive_separates_final_travel_from_available_decision():
    log = [dict(reading(t,angle),ack=t+.008) for t,angle in
           ((.96,0.),(1.,.8),(1.10,.4),(1.133,.1))]
    last = replay(dict(active=1.,exchanges=log[:-1]))
    assert last["samples"]==2 and last["available_ms"] is None
    assert last["final_travel_deg"]==pytest.approx(.4)
    assert last["wrist_ms"]==100 and last["median_ack_ms"]==8
    later = replay(dict(active=1.,exchanges=log))
    assert later["available_ms"]==133 and later["learned"]==0.
    assert replay(dict(active=None,exchanges=log)) is None
