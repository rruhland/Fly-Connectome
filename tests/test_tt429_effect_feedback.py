import numpy as np

from scripts.experimental import tt429_effect_feedback as b


def test_matched_pulses_separate_action_response_from_state_drift():
    rng = np.random.default_rng(91)
    key = np.c_[np.ones(128), rng.normal(size=(128, 3))]
    A = rng.normal(size=(5, 10)) * .05
    D = rng.normal(size=(4, 10)) * .04
    base = rng.uniform(-.2, .2, (128, 5))
    offset = .4 * rng.choice([-1., 1.], size=(128, 5))
    a = base + offset
    c = base - offset
    m = b.fit_effect(key, a, c, key @ D + a @ A, key @ D + c @ A)
    assert m.directions == 5
    assert np.max(np.abs(m.act - A)) < .0002
    assert np.max(np.abs(m.drift - D)) < .0002


def test_direct_decoder_respects_joint_bounds_and_axis_sign():
    J = np.eye(5)
    m = b.Effect(np.zeros((1, 10)), np.c_[.06*np.eye(5), .02*np.eye(5)], np.ones(5), 5)
    ref = np.array([.1, 0., 0., 0., 0., 0.])
    stride = np.full(6, .06)
    lo, hi = np.full(6, -.1), np.full(6, .1)
    u = b.decode(m,[1.],J,np.array([.015,.025,-.015,0.,0.,0.,0.,0.]),ref,stride,lo,hi)
    assert abs(u[0]) < 1e-12
    assert u[1] > 0. and u[2] < 0.
    assert np.all(np.abs(ref[:5] + u * stride[:5]) <= hi[:5] + 1e-12)


def test_drive_is_sustained_across_visible_contact_gap_and_keeps_stable_face():
    board = np.array([0.,-1.45,1.03,0.,.96,.28])
    out=[]
    for gap in (-.020, .04, .16, .32):
        x=np.array([0.,board[1]+gap,board[2],0.,-3.6,.20])
        effect=b.request(x,board,np.zeros(2),board[[3,5]],board[1],[.65,.55],np.full(3,.01),[.50,2.,.50])
        assert np.array_equal(effect[3:5], np.zeros(2))
        out.append(effect[6])
    assert np.allclose(out[:3],out[0]) and out[0]>0. and out[-1]<out[0]


def test_audit_projection_never_enters_live_body_relative_key(monkeypatch):
    p=np.array([.1,-.80,1.02,.05,-3.5,.60])
    past=p.copy();past[1]+=.04
    q=np.array([0.,-1.55,1.00,0.,.95,.31])
    z=b.relative_key(p,past,q)
    monkeypatch.setattr(b,'AUDIT_Y',-117.)
    assert np.array_equal(b.relative_key(p,past,q),z)
    assert b.coherent_approach(p,past)


def test_height_weight_resists_measured_cross_axis_motion():
    from scripts.experimental import tt429_block_repair as repair

    # One actuator advances the blade and lifts it as an unwanted side effect.
    effect = np.zeros((5, 10))
    effect[1, 1:3] = [.055, .038]
    effect[1, 6:8] = [.024, .021]
    model = b.Effect(np.zeros((1, 10)), effect, np.ones(5), 5)
    stride = np.full(6, .06)
    ref = np.zeros(6)
    lower = np.full(6, -.9)
    upper = -lower
    y = np.array([0.,.028,0.,0.,0.,0.,.017,0.])
    unchanged = b.decode(model,[1.],np.eye(5),y,ref,stride,lower,upper)
    revised = repair.solve(model,[1.],np.eye(5),y,ref,stride,lower,upper)
    assert (0. < revised[1] < unchanged[1])
