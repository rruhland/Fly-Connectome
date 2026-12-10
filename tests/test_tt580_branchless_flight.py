import numpy as np

from scripts.experimental import tt580_branchless_flight as F


def ledger(t, v, gain=0., mu=None):
    return dict(t=t, departure=v, feature=np.ones(F.DIM).tolist(), axis=1, gain=gain,
                propensity=mu, stock_estimate=.65, material=int(gain>0))


class Camera:
    @staticmethod
    def quality(v):
        return .8


def test_winner_and_a_later_no_feed_do_not_teach_a_miss():
    data, _ = F.settlement([2.], 'opponent_miss', 2.1, [ledger(60, [[0., 3., 2.]] * 2)], Camera())
    z = data[0]
    assert z['legal'] and z['public'] == 1.
    assert z['following'] is None and z['bonus'] == 0.
    assert F.settlement([], 'no_playable_feed', 1.8, [ledger(40, [])], Camera())[0] == []


def test_missing_camera_does_not_fabricate_a_flight_bonus():
    measured, _ = F.settlement([], 'arm_fault', 2.,
                               [ledger(60, [[0., 3., 2.], [0., 3., 2.1]])], Camera())
    missing, _ = F.settlement([], 'arm_fault', 2., [ledger(60, [])], Camera())
    assert not measured[0]['legal'] and measured[0]['public'] == .2 * .8
    assert missing[0]['public'] == 0. and missing[0]['measured'] is None


def test_no_exploit_observation_updates_centered_estimator_and_binary_excludes_optics():
    a, b = F.Learner(), F.Learner()
    z = dict(propensity=F.MEAN_GAIN, gain=.9, feature=np.ones(F.DIM).tolist(),
             stock_estimate=.65, binary=0., public=.18)
    for state, role in ((a, 'carried'), (b, 'binary')):
        state.step(dict(z, propensity=None), role)
        assert state.n == 0
        state.step(z, role)
        state.refresh()
        assert state.n == state.active == 1
    np.testing.assert_array_equal(a.G, b.G)
    np.testing.assert_array_equal(a.b0, b.b0)
    np.testing.assert_array_equal(b.b0, b.b1)
    assert np.all(a.b1 > b.b1)
