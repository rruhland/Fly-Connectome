"""Check the early public movement, stopping behavior and evidence accounting."""
import numpy as np

from scripts.continual import rally_serve88_prior as proposal, rally_serve88_live as live
from scripts.continual import rally_serve88_fit as fit, rally_serve88_score as score


def example():
    home = np.array([0.,-1.,-.8,1.,-.7])
    limits = np.array([np.full(5,.08),np.full(5,-1.75),np.full(5,1.75)])
    f = np.array([.22,.98,.41,.6,-3.3,.18])
    code = np.r_[np.full(5,.25), np.full(5,.01), -1.3]
    bank = np.tile(f,(32,1)),np.tile(code,(32,1))
    x = np.array([-.27,.64,1.2,-.78,2.2,1.35])
    skill = proposal.Skill(np.full(5,.04),np.full(5,.8),np.zeros(11),np.zeros(11),
                           np.array([[-1.,1.],[4.,-3.]]))
    return home,limits,f,bank,x,skill


def test_forehand_pulse_reverses_on_long_wait_and_lateral_reflection():
    _,limits,_,_,x,skill = example()
    u = proposal.shift(x,limits,skill)
    assert proposal.rising(x) and not proposal.rising(None)
    assert np.max(abs(u)) <= .8 and np.count_nonzero(u[:,1:4])==0
    np.testing.assert_allclose(u.sum(0),0.,atol=1.e-12)
    assert u[3,0] < 0 < u[3,4]
    x[[0,3]] *= -1.
    np.testing.assert_allclose(proposal.shift(x,limits,skill),-u)


def test_no_lookahead_and_stop_at_recovery():
    home,limits,f,bank,x,skill = example()
    actor = proposal.Opening(bank,limits,skill)
    assert actor.issue(None,home,home) is None
    pulse = actor.issue(x,home,home)
    ref = home+limits[0]*pulse
    actor.issue(None,home,ref,f)
    fixed = actor.tape.copy()
    np.testing.assert_array_equal(actor.issue(None,home+.05,home+.2),fixed[1])
    assert actor.onset==1 and actor.cue==2
    assert actor.issue(None,home,home,recovering=True) is None
    assert actor.issue(x,home,home) is None


def test_ablation_removes_all_earlier_commands_and_keeps_terminal_retrieval():
    home,limits,f,bank,x,skill = example()
    actor = proposal.Opening(bank,limits,skill,suppress=True)
    for _ in range(3):
        np.testing.assert_array_equal(actor.issue(x,home,home),np.zeros(5))
    u = actor.issue(None,home,home,f)
    assert np.any(u) and np.all(abs(u)<=.8)
    ordinary = proposal.Opening(bank,limits,skill)
    assert ordinary.issue(None,home,home,f) is None
    assert ordinary.issue(x,home,home) is None


def test_rate_join_conserves_integrated_travel_away_from_clips():
    u = np.full((46,5),.2)
    v = proposal.drive.join(u,np.full(5,-.15))
    assert v[0,0] < u[0,0]
    np.testing.assert_allclose(v.sum(0),u.sum(0),atol=1e-12)
    np.testing.assert_array_equal(v[5:],u[5:])


def test_common_terminal_fit_prefers_complete_stress_over_nominal_count():
    rows = [dict(wins=[[True,True,True],[True,True,False]],radii=[.02,.01]),
            dict(wins=[[False,False,False],[True,False,True]],radii=[.20,.02])]
    assert fit.select(rows,np.zeros((2,11))) == 0


def test_compact_model_matches_fitted_weights_and_no_unseen_training_shape():
    model = live.load(set())
    assert model.projection.shape==(2,2)
    assert len(model.mode)==11 and np.min(model.speed)>0
    assert np.all((.45<=model.lag)&(model.lag<=1.))
    assert set(vars(model))=={"projection","mode","speed","lag","correction"}


def test_retained_matches_use_all_seventeen_offsets_including_misses():
    data = score.history.read(score.trial.RESULT)
    assert len(data["rows"])==96 and sorted(data["heights"])==[j*.25 for j in range(-8,9)]
    all_rows = score.compare(data["rows"])
    student = all_rows["count"]["student"]
    assert student["nominal"]==96 and student["robust"]==84
    assert not all_rows["change"]["current"]["nominal"]["loss"]
    assert len(all_rows["change"]["current"]["robust"]["loss"])==2
    assert all_rows["count"]["late"]["nominal"]==93


def test_separate_confirmation_no_discarded_central_miss():
    data = score.history.read(score.CONFIRM)
    assert [r["index"] for r in data["rows"]]==[["confirmed",i] for i in range(24)]
    comparison = score.compare(data["rows"])
    assert comparison["changed"]==6
    assert all(row["nominal"]==22 and row["robust"]==19 and row["stress"]==368
               for row in comparison["count"].values())
    failures = [r for r in data["rows"] if not score.resolved(r,"student")["grades"][0]["win"]]
    assert len(failures)==2
    assert all(abs(r["f"][0])<.15 and r["onset"] is None for r in failures)


def test_independent_prefix_checks_cover_every_changed_opening():
    grades = score.history.read(score.trial.RESULT)
    expected = [r["index"] for r in grades["rows"] if r["onset"] is not None]
    observed = score.history.read(score.shadow.responsive.OUTPUT)["rows"]
    replay = score.history.read(score.shadow.OUTPUT)["rows"]
    assert expected==[r["index"] for r in observed]==[r["index"] for r in replay]
    assert len(expected)==29 and all(r["returns"]==1 and r["answered"] for r in observed)
    assert [r["index"] for r in replay if r["overlap"]]==[["earlier",10]]
