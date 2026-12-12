import numpy as np

from scripts.experimental import tt711_optical_reach as T, tt711_report as R


def test_directed_shift_is_signed_and_bounded():
    d = T.shifts(np.array([.03, 0., .04]))
    assert d.shape == (len(T.ROLES), 3)
    np.testing.assert_allclose(d[0], 0.)
    np.testing.assert_allclose(d[1], [.024, 0., .032])
    np.testing.assert_allclose(d[2], -d[1])
    np.testing.assert_allclose(d[3::2], -d[4::2])
    np.testing.assert_allclose(T.shifts(np.zeros(3))[:3], 0.)


def test_union_gives_each_failure_only_one_credit():
    z = R.stats(np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0]], bool),
                np.array([True, False, True]))
    assert z['union'] == z['union_first'] == z['unrecovered'] == 1
    assert z['wins_per_miss'] == [2, 0]
    assert z['saves'] == [0, 1, 1]
    assert z['losses'] == [0, 1, 0]
    assert z['first_losses'] == [0, 0, 0]


def test_schedule_keeps_each_point_together():
    items = [dict(cost=k) for k in range(9)]
    jobs = T.assign(items)
    assert len(jobs) == 4
    assert sorted(r['cost'] for j in jobs for r in j) == list(range(9))
