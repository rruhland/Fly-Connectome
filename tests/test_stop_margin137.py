"""Public gap features and matched historical controls for simulated movement."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import stop_margin137 as motor, stop_margin137_train as train
from scripts.continual import stop_margin137_bounded as bounded, stop_margin137_panel as panel
from scripts.continual import stop_margin137_screen as screen, stop_margin137_score as score


def test_origin_and_finite_feedback():
    zero = [0.]*motor.WIDTH
    x = [6,-5,4]
    assert motor.raw(zero,x,x,x,x,x)==x
    for bad in ([], [np.inf]*motor.WIDTH, [np.nan]*motor.WIDTH):
        with pytest.raises(ValueError):
            motor.raw(bad,x,x,x,x,x)
    with pytest.raises(ValueError):
        motor.raw(zero,x,x,x,x[:2],x)


def test_axis_and_quadratic_intensity():
    w = [0.]*motor.WIDTH
    w[6] = 1.
    def measure(k):
        return motor.raw(w,[0,0,0],[0,0,0],[k,0,0],[0,0,0],[0,0,0])
    assert measure(8)[0]==pytest.approx(8**3/(24*1024))
    assert measure(16)[0]==pytest.approx(8*measure(8)[0])
    assert measure(-16)[0]==-measure(16)[0]
    assert measure(16)[1:]==[0.,0.]


def test_feedback_removal_does_not_read_current_measurements():
    w = motor.remove_feedback(np.linspace(-1.,1.,motor.WIDTH))
    step = [5,-3,2]
    u = motor.raw(w,step,step,step,[0.,0.,0.],step)
    v = motor.raw(w,step,step,step,[-6.,1.,4.],[-5.,3.,2.])
    assert u==v
    assert u!=step


def test_unchanged_baseline_and_unrestricted_pilot_stop():
    models,cpu = train.read(set())
    assert cpu>0
    with np.load(train.FIT, allow_pickle=False) as f:
        assert len(f["history"])==train.SCHEDULE[1]
        assert not np.any(f["flags"][0])
    y = models[-1]
    assert np.all(y[48:]==0)
    assert np.all(y[:48]==models[0][:48])


def test_bounds_in_parameter_space():
    w = np.zeros(train.W)
    w[:48] = 1.
    z = bounded.candidates(w, np.full((4,24), 9.))
    np.testing.assert_array_equal(z[:,:48], np.ones((4,48)))
    assert (abs(z[:,48:])<=bounded.SCALES).all()
    assert bounded.SCALES[6] > bounded.SCALES[0]


def test_gap_and_step_costs_disagree_by_design():
    fake = np.zeros((2,8,4,train.OUT))
    fake[0,...,24] = 1.
    fake[1,...,26] = 1.
    assert bounded.objective(fake,"step")[0]>bounded.objective(fake,"step")[1]
    assert bounded.objective(fake,"gap")[0]<bounded.objective(fake,"gap")[1]
    with pytest.raises(ValueError):
        bounded.objective(fake,"other")


def test_drop_filters_deliver_future_frames_normally():
    class Stream:
        def read_until(self,when):
            for n in range(7):
                yield (n*.125,when,n)
    a = Stream()
    panel.outage(a,.25,.25)
    assert [x[2] for x in a.read_until(1.)]==[0,1,4,5,6]


def test_new_blink_panels_change_only_image_delivery():
    p, _, cfg = panel.room("novel",5)
    other, _, delayed = panel.room("blink",5)
    np.testing.assert_array_equal(p,other)
    for a,b in zip(cfg,delayed,strict=True):
        np.testing.assert_array_equal(a["law"],b["law"])
        assert a["extra_write"]==b["extra_write"]


def test_selection_and_heldout_seeds():
    assert train.SEED+train.SCHEDULE[1] < bounded.SEED
    assert bounded.SEED+bounded.SCHEDULE[-1] < train.SEED+500
    assert train.SEED+510 <= bounded.SEED+300
    assert bounded.SEED+320 < screen.SEED-1
    assert screen.SEED+screen.BATCH < panel.SEED


def test_checkpoint_choice_ignores_test_offers():
    models, cpu = bounded.read(set())
    assert cpu > 0
    with np.load(bounded.FIT, allow_pickle=False) as fit:
        assert fit["flags"][0].any()
        assert fit["chosen"].tolist()==[4,4]
        for j in (0,1):
            np.testing.assert_array_equal(fit["candidates"][4,j],models[j])


def test_small_linear_residual_cannot_move_a_whole_tick():
    models = bounded.read(set())[0]
    w, _ = screen.recipe("unmeasured",models)
    assert np.max(np.abs(w[48:].reshape(3,8)).sum(axis=1))<.5
    for steps in ((-12,-11,10),(12,12,12),(-1,-2,-3)):
        raw = motor.raw(w[48:], steps, (12,)*3, (28,)*3, (18,)*3, (-12,)*3)
        np.testing.assert_array_equal(np.rint(raw),steps)


def test_hold_reissue_and_reset_prefix():
    rows,holds,checks,_ = score.read("ordinary",0,set())
    assert checks["reads"]>0 and checks["holds"]>0
    assert checks["holds"]==sum(sum(map(len,v)) for v in holds.values())
    assert rows["carry"][0]["idx"]==rows["reset"][0]["idx"]
    for key in panel.STRESS:
        for r,t in zip(rows[key],holds[key],strict=True):
            assert r["active_reads"]==len(t)
            assert all(t[:,4]+1.e-10>=t[:,6])
            assert all(t[:,5]+1.e-10>=t[:,7])
    assert rows["old"][0]["idx"]==rows["unmeasured"][0]["idx"]


def test_history_rolls_back_after_fault():
    blob = json.load(gzip.open(panel.path("ordinary",0)))
    count = 0
    for trial in blob["trials"]:
        role = trial["roles"]["carry"]
        row = trial["paths"][role["index"]]
        if row["end"]=="Timing discontinuity":
            assert not row["eligible"]
            assert role["before"]==role["after"]
            count+=1
    assert count>0


def test_inactive_offer_retained():
    rows,holds,checks,_=score.read("change",9,set())
    for key in panel.STRESS:
        row=rows[key][5]
        assert not row["active"]
        assert row["power"]==0
        assert len(holds[key][5])==0


def test_earlier_public_desk_is_replayed_exactly():
    for k in ("ordinary","higher","delayed","change"):
        stats=json.loads((panel.ROOT/(k+".json")).read_bytes())["stats"]
        prior=json.loads((panel.earlier.ROOT/(k+".json")).read_bytes())["stats"]
        assert stats["old"]==stats["unmeasured"]
        assert stats["old"]==dict(prior["trained_middle"], modified=0)
        assert stats["carry"]["modified"]>0
