"""Off-device direct increments, motion evidence and confirmed action history."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_clearance import Clearance, Contrast, eligible
from scripts.continual.bounce_compete import Competitive


def test_archived_interval_counts_require_feedback_after_issue():
    from scripts.bouncing.clearance_score import recorded
    zero = np.zeros(6)
    target = np.deg2rad([0.,-.3,-.7,-.8,0.,0.])
    rows = [dict(sampled=i,q=zero,ref=zero,issued=target) for i in range(3)]
    rows[2]["q"] = np.deg2rad([0.,-.3,0.,.2,0.,0.])
    assert recorded(dict(active=1.,exchanges=rows))==dict(
        exchanges=2,pairs=3,active=3,moved=2,aligned=1)
    assert recorded(dict(active=None,exchanges=rows))==dict(exchanges=0)


def test_ready_comparison_and_frozen_start_agree_until_history_changes():
    from scripts.bouncing.clearance_score import experiment
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    data = experiment("repeat",114400,2,slow=True)
    row = data["cases"]["wrist"]["rows"][0]
    assert row["relative"]["targets"][0]==row["frozen"]["targets"][0]
    assert row["relative"]["updates"]>0
    assert row["frozen"]["updates"]==0
    summary = data["summary"]["relative"]
    assert sum(summary["first_vs_frozen"].values())==4
    assert summary["early_repeats"]==summary["repeat_return"]


def make():
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(.01*np.eye(8),(8,1,1)),rhs=np.zeros((8,8)))
    model.coefficient = lambda h: np.zeros(6)
    return Competitive(SimpleNamespace(model=model))


def test_only_measured_intervals_count_and_invalid_encoders_stay_masked():
    learner = make()
    learner.eligibility = partial(eligible,"moved")
    q = np.deg2rad([0,.7,.9,-.2,0])
    ref = np.zeros(5)
    learner.observe(0,q,ref)
    written = ref-.015
    learner.acknowledge(written)
    learner.observe(2,q,written)
    assert learner.model.n==0 and not learner.count.any()
    learner.acknowledge(written)
    learner.observe(4,q+np.deg2rad([0,.09,-.17,-.25,0]),written,
                    valid=np.array([True,True,True,False,True]))
    np.testing.assert_array_equal(learner.pairs,[[0,0,1,0,0]]*2)
    assert learner.model.n==2
    np.testing.assert_array_equal(learner.count,[1,1,0,0])
    assert learner.model.rhs[3].any() and not learner.model.rhs[1].any()


def test_direction_and_action_eligibility_use_start_and_actual_acknowledgement():
    rows = np.zeros((1,6,5))
    rows[0,5,1:4] = [.2,.2,-.2]
    stride = np.full(5,.08)
    moved = np.deg2rad([0,-.2,.2,0,.2])
    np.testing.assert_array_equal(eligible("active",rows,moved,stride),[[0,1,1,1,0]])
    np.testing.assert_array_equal(eligible("aligned",rows,moved,stride),[[0,0,1,0,0]])
    np.testing.assert_array_equal(eligible("still",rows,moved,stride),[[1,0,0,1,0]])
    np.testing.assert_array_equal(eligible("rest",rows,moved,stride),[[1,0,0,0,1]])


def test_clearance_is_bounded_and_charged_once_per_direction():
    model = Clearance(mode="fixed")
    ref = q = np.zeros(5)
    stride = np.deg2rad(np.ones(5))
    lift = np.array([.1,-.2,-.2,-.2,.1])
    def apply(a):
        return model.apply(q,ref,a,stride,-.6,.6)
    first = apply(lift)
    np.testing.assert_allclose(first,[.1,-.575,-.575,-.575,.1])
    with pytest.raises(ValueError):
        apply(lift)
    ref = ref+first*stride
    model.acknowledge(ref)
    np.testing.assert_allclose(apply(lift),lift)
    ref += lift*stride
    model.acknowledge(ref)
    np.testing.assert_array_equal(apply(np.zeros(5)),np.zeros(5))
    model.acknowledge(ref)
    np.testing.assert_allclose(apply(-lift),[-.1,.6,.6,.6,-.1])


def test_no_credit_for_unissued_extra_lift():
    model = Clearance()
    ref = np.zeros(5)
    stride = np.deg2rad(np.ones(5))
    a = np.full(5,-.4)
    step = model.apply(ref,ref,a,stride,-.5,.5)
    np.testing.assert_allclose(step[1:4],-.5)
    model.acknowledge(ref+a*stride)
    np.testing.assert_allclose(model.bias,0.,atol=1.e-12)
    with pytest.raises(ValueError):
        model.acknowledge(ref)


@pytest.mark.parametrize("mode,desired",[
    ("up",[-1,-2,-1]),("down",[1,-1,0]),("later",[-1,-1,-1]),
    ("strike",[-1,-2,-1]),("away",[1,-1,0])])
def test_current_and_table_inverse_share_the_interpolated_goal(mode,desired):
    learner = make()
    model = learner.model
    model.state = np.zeros((5,5))
    # At horizon 2.5 the odd table coefficient is zero, the even is two.
    learner.prior[0,0] = 2.
    model.command = lambda *_: np.array([0.,1.,-2.,0.,0.])
    Contrast(learner,mode)
    aim,velocity = -model.stride*2.5,np.zeros(5)
    np.testing.assert_array_equal(model.command(aim,velocity,2.5),[0,1,-2,0,0])
    learner.observe(0,velocity,velocity)
    proposed = model.command(aim,velocity,2.5)
    np.testing.assert_allclose(proposed[1:4],desired)
    assert learner.prior[0,0]==2. and learner.model.n==0
    if mode=="up":
        from scripts.bouncing.console import motion_text
        # Mutating the player result later cannot rewrite the comparison.
        proposed[:] = 1.
        assert learner.model.command.__self__.lift_report([],0.) is None
        comparison = learner.model.command.__self__
        log = [dict(sampled=1.+i/30) for i in range(4)]
        comparison.lift_deltas.extend([(2,np.zeros(3)),(4,np.full(3,.001)),
                                       (6,np.array([.02,0.,0.])),(6,np.zeros(3)),
                                       (8,np.ones(3))])
        report = comparison.lift_report(log,1.)
        assert report==dict(compared=4,changed=2,first_ms=0,peak_deg=round(np.degrees(.08),5))
        report = comparison.lift_report(log,log[1]["sampled"])
        assert report==dict(compared=3,changed=1,first_ms=67,peak_deg=round(np.degrees(.0016),5))
        motion = dict(estimated_up_mm_s=0,estimated_lift_mm=0,span_ms=99,
                      response_ms=[None]*5,target_deg=[0]*5,travel_deg=[0]*5,lift_proposals=report)
        assert "Lift proposals changed 1/3 (first +67 ms)" in motion_text(motion)[1]
