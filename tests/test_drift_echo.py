import numpy as np
import pytest

from scripts.continual import drift_echo as drift, miss_vector as miss
from scripts.continual import conditioned_reach as reach, side_transfer as trial


def test_revisions_replace_previous_vote_and_compensate_feedback():
    m = drift.Memory('online')
    x = np.array([.04, 0., 0.])
    assert not m.read(1, 8, x).any()
    assert not m.read(3, 9, -x).any()
    np.testing.assert_allclose(m.read(10, 18, x), -.5*x)
    np.testing.assert_allclose(m.read(13, 19, -x), -.5*x)
    assert len(m.trace) == 1 and m.num == 0.
    assert m.trace[0]['first'] == 10
    # With the previous correction included the two pairs sum to zero.
    np.testing.assert_allclose(m.read(20, 30, 1.5*x), 0., atol=1.e-15)
    assert m.den == pytest.approx(.04**2*2)


def test_signed_and_fixed_feedback():
    def apply(role, speed):
        m = drift.Memory(role)
        v = np.array([speed, 0., 0.])
        m.read(1, 8, v)
        return m.read(9, 16, v)[0]
    assert apply('online', .2) == pytest.approx(.08)
    assert apply('reverse', .2) == pytest.approx(-.08)
    assert apply('half', .02) == pytest.approx(.01)


def test_zero_contact_teacher_uses_direction():
    x = np.vstack([np.zeros(10), np.eye(10), -np.eye(10)])
    e = np.zeros((21, 1, 6))
    e[:, 0, 0] = x[:, 0] + .5
    h = np.zeros((21, 1), bool)
    c = 20 + np.linalg.norm(e, axis=-1)
    assert not miss.solve(x, e, h, h, c, 1.).any()
    assert miss.propose(x, e, h, h, c, 1.)[0] < 0
    h[:4] = True
    np.testing.assert_allclose(miss.propose(x,e,h,h,c,1.), miss.solve(x,e,h,h,c,1.))


def test_condition_rates_preserves_prefix():
    rng = np.random.default_rng(597)
    tapes = rng.normal(size=(32, 46, 5))
    tangent = np.zeros((6, 5))
    tangent[:3, :3] = np.eye(3)
    args = np.ones(5), tangent, 18, np.array([[.01, 0, 0], [0, 0, 0]])
    change = reach.condition(tapes, *args)
    assert not change[:, :reach.START].any()
    np.testing.assert_allclose(change[0], -change[2])
    assert change[0, :18, 0].sum() > 0 and change[1, :18, 0].sum() > 0
    assert not change[3].any()
    assert not reach.condition(np.zeros_like(tapes), *args).any()
    keys = rng.normal(size=(50, len(reach.motor.SCALE)))
    np.testing.assert_allclose(reach.predict(keys, np.ones((50,6)), keys[0]), 1.)


def test_cross_rig_combinations():
    conditions = [trial.condition(i) for i in range(4)]
    assert len({str(c) for c in conditions}) == 4
    for a,b in (conditions[:2], conditions[2:]):
        assert a[0] == b[0] and a[1] == -b[1]
        assert a[2][1][0]['damping'] != b[2][1][0]['damping']
    with pytest.raises(ValueError):
        trial.condition(4)


def test_robust_advantage_needs_both_cameras_and_physics():
    from scripts.continual.update_transfer_score import compare
    assert compare([1,0,2,-1,0,0,1,0])['passed']
    assert not compare([2,2,0,0,2,2,0,0])['passed']
    assert not compare([1,1,1,1,0,0,0,0])['passed']
    assert not compare([4,4,4,-3,4,4,4,4])['passed']
    with pytest.raises(ValueError):
        compare([0]*7)


def test_swapped_rigs_change_only_optics():
    from scripts.continual import view_swap as swap
    assert swap.RIGS == swap.prior.RIGS[::-1]
    assert swap.RIGS != swap.prior.RIGS
    for block in range(2):
        for i in (0,2):
            left,right = [swap.prior.condition(block,k) for k in (i,i+1)]
            assert left[1] == -right[1]
            assert left[2][1] == right[2][1]


def test_extra_feedback_still_rejects_duplicates(monkeypatch,tmp_path):
    from scripts.continual import side_rehearsal as timing
    (tmp_path/'frames.json').write_text('[]')
    original = timing.mount.motor
    content = timing.previous.checked.content
    monkeypatch.setattr(content,'stamps',lambda *_:None)
    monkeypatch.setattr(content,'screen',lambda _:dict(first_pair=1))
    assert timing.check(tmp_path,'online',2000000,0.)['blocked']=='duplicate_image'
    assert timing.mount.motor is original
