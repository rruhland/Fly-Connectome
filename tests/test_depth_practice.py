import numpy as np
import pytest
from scripts.continual import depth_practice_score as score
from scripts.continual.depth_practice_score import skill, ANCHOR


def test_signed_jacobian_and_near_zero_tilt():
    y,z = skill.target(skill.STEP*ANCHOR[:,0])
    assert .69<y<.71 and abs(z)<.02
    assert ANCHOR.sum()==0


def test_zero_command_and_shape_guard():
    x = np.ones((4,35))
    w = ANCHOR[None]
    np.testing.assert_array_equal(skill.apply(x,None,None,w,1)[0],x)
    np.testing.assert_array_equal(skill.apply(x,0,None,w,0)[0],x)
    with pytest.raises(ValueError):
        skill.apply(x,None,None,w,.5)
    with pytest.raises(ValueError):
        skill.apply(x,None,None,ANCHOR,1)


def test_no_anticipation_or_tail():
    x = np.zeros((6,35))
    w = np.array(score.pair.read(score.FIT)["w"])[None]
    dose = skill.dose(np.array([.1,.6,1.,2.]))
    delta = skill.apply(x,2,dose,w,1)
    assert delta[0,2:4].any()
    assert not delta[0,[0,1,4,5]].any()
    np.testing.assert_array_equal(delta,-skill.apply(x,2,dose,w,-1))


def test_ready_snapshot_replaces_body_coefficient():
    x = np.zeros((1,35))
    dose = skill.dose(np.array([0.]))
    w = np.zeros((1,3,6))
    w[0,:,3] = 1.
    a = skill.apply(x,0,dose,w,1)
    b = skill.apply(x,0,dose,w,1,[.45,.77,1.41])
    np.testing.assert_array_equal(a[0,0,3::11],np.ones(3))
    np.testing.assert_allclose(b[0,0,2::11],[0.,1.,1.5])
    assert not b[0,0,3::11].any()


def test_fit_and_unseen_motor_practice():
    d = score.pair.read(score.RESULT)
    enrollment = [r["exercise"] is not None for r in d["rows"]]
    assert (sum(enrollment[:48]),sum(enrollment[48:]))==(22,39)
    assert all(r["panel"]!="original" for r in d["rows"][48:])
    fit = score.pair.read(score.FIT)
    assert fit["pins"]==score.films.src.pins(score.practice.inputs())
    assert np.all(np.diff([l["loss"] for l in fit["log"]])<=1.e-10)
    ex = d["exercise"]["subsequent"]
    assert ex[2][0]>ex[2][1] and ex[3][0]<ex[3][1]


def test_held_lift_gains_and_unchanged_readout():
    d = score.pair.read(score.RESULT)
    wins = [r for r in d["rows"][48:] if r["base"]["n"]<r["learned"]["n"]]
    assert [r["seed"] for r in wins]==[187215,187219]
    assert all(r["learned"]["floor"]==2 for r in wins)
    assert not any(r["changes"][-1] for r in d["rows"][48:])
    assert d["stats"]["subsequent"]["learned"]["losses"]==0
