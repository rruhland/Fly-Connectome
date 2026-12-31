"""Checks for the optical motor, history overlay, diagnostic and grade accounting."""
from copy import deepcopy

import numpy as np

from scripts.continual import rally_shift82 as motor, rally_shift82_live as live
from scripts.continual import rally_shift82_practice as practice, rally_shift82_score as score
from scripts.continual import rally_shift82_transfer as experiment


def example():
    limits = np.array([np.full(5, .08), np.full(5, -1.75), np.full(5, 1.75)])
    f = np.array([.22,.98,.41,.6,-3.3,.18])
    q = np.array([.73,-1.11,-.74,1.32,-1.18])
    code = np.r_[q+.2, np.full(5, .015), -1.3]
    return limits, f, q, code


def test_profile_has_bounded_duration_speed_and_reference():
    limits, f, q, code = example()
    z = motor.profile(code, f, q, limits)
    assert z.shape == (42, 5)
    assert np.max(abs(z)) <= .8
    np.testing.assert_allclose(z[-4:], 0., atol=1.e-12)
    extreme = code.copy()
    extreme[:5] += 1.
    cmds = motor.profile(extreme, f, q, limits)
    result = q+limits[0]*np.cumsum(cmds, axis=0)
    assert np.all(result < limits[2]+1.e-9) and np.all(result > limits[1]-1.e-9)


def test_hindsight_returns_oriented_velocity_and_excludes_backwards_motion():
    class Body:
        def pose(self, q):
            return np.tile([.2, motor.PLANE-.023,1.,0.,-1.,0.], (len(q), 1))
    values = np.zeros((18,5))
    key, q, v = practice.pool([values], Body(), np.zeros(3))
    assert len(key) == 12 and q.shape == v.shape == (12, 5)
    assert np.all(key[:,4] < -1.) and np.allclose(key[:,0], .2)


def test_one_public_commitment_is_independent_of_future_readings():
    limits, f, q, code = example()
    model = motor.Inverse.empty()
    keys = np.tile(live.address(f,q,q), (100,1))
    values = np.tile(code, (100,1))
    bank = {k+"_"+label:item for label,item in (("keys",keys), ("codes",values),
                                                 ("costs",np.zeros(100))) for k in experiment.SOURCES}
    models = experiment.students(bank, model)
    rates, counts, commands = experiment.actions(models, f, np.vstack([q,q]), q, limits)
    for name in models:
        np.testing.assert_allclose(commands[name], code)
        np.testing.assert_allclose(rates[name], motor.profile(code, f, q, limits), atol=1.e-12)
        assert counts[name] == 0
    before = deepcopy(rates)
    # No grade is necessary to learn from either a miss or an awarded drive.
    ref = q+np.cumsum(rates["measured_carry"]*limits[0],axis=0)
    for name, actor in models.items():
        n = actor.observe(ref-.015, ref)
        assert n == (34 if name.endswith("carry") else 0)
    after, _, _ = experiment.actions(models, f, np.vstack([q,q]), q, limits)
    for name in models:
        np.testing.assert_array_equal(rates[name], before[name])
        assert np.array_equal(after[name], before[name]) == name.endswith("frozen")
    assert model.n == 0


def test_movement_is_distinct_from_assignment():
    limits, f, q, code = example()
    prior = motor.Inverse.empty()
    old = prior.adjust(code, f, q)
    assert prior.update(np.zeros((8,5)),np.zeros((8,5))) == 0
    np.testing.assert_array_equal(old, code)
    exposed = q+np.arange(12)[:,None]*.01
    prior.update(exposed+.012, exposed)
    changed = prior.adjust(code, f, q)
    assert np.max(abs(old-changed)) > .001
    np.testing.assert_array_equal(changed[5:], code[5:])


def test_launch_omission_preserves_lost_games():
    def item(game, prior, now):
        def info(win):
            return dict(grades=[dict(hit=True,win=win)], tape=np.zeros((12,5)))
        return dict(sample=dict(index=[game,0,1], panel="a", q=[0]*12),
                    values=dict(old=info(prior), new=info(now)))
    rows = [item(1,False,True), item(1,False,True), item(2,True,False)]
    summary = score.change(rows, "new", "old")
    assert summary["gain"] == 2 and summary["loss"] == 1
    assert summary["net"] == 1 and summary["trimmed"] == -1


def test_opportunity_favors_native_any_and_preserves_clearance_denominator():
    def result(win, overlap):
        return dict(grades=[dict(hit=True,win=win)], clearance=dict(negative=overlap))
    choice = dict(archive=result(False,False), adjust0=result(True,True), raw0=result(False,False))
    report = score.opportunities([dict(values=choice, chosen=0)])
    assert report["n"] == report["any"] == 1
    assert report["adjust_chosen"] == 1 and report["raw_chosen"] == 0
    assert not report["any_clear"] and report["overlap"] == 1
