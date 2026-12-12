import numpy as np

from scripts.experimental import tt1349_wrist_review as review
from scripts.experimental.tt4_transfer_trial import _read


def test_pose_rank_rewards_worst_case_then_small_motion():
    key = review.practice.key
    assert key(dict(areas=[[1], [1]], pose=[.5, 0, 0])) > key(
        dict(areas=[[0], [1, 1, 1]], pose=[0., 0., 0.]))
    assert key(dict(areas=[[1], [1]], pose=[.1, 0, 0])) > key(
        dict(areas=[[1], [1]], pose=[.2, 0, 0]))


def test_ready_command_obeys_reference_and_keeps_gripper_fixed():
    limits = np.ones(6) * .1, np.full(6, -1.), np.full(6, 1.)
    ref = np.array([.98, 0., 0., 0., 0., 0.])
    cmd = review.practice.adjust(np.zeros(6), ref[review.practice.AXES], ref,
                                 limits, [.15, 0., .15])
    np.testing.assert_allclose(cmd, [.2, 0., 0., 0., .8, 0.])


def test_native_wrist_games_and_matched_public_evidence():
    data = review.report()
    assert data == _read(review.trial.ROOT/'summary.json')
    hist = _read(review.history.ROOT/'summary.json')
    assert hist['controls'] == 626 and hist['total']['estimates'] == 68
    assert len(hist['deliveries']) == 6 and sum(d['contact'] for d in hist['deliveries']) == 2
    results = data['results']
    for name in ('stock', 'roll', 'phase', 'both'):
        assert results[name]['scores'] == [0, 1, 1, 0]
    assert results['look']['scores'] == [1, 1, 1, 0]
    assert len({row['first']['ticks'] for row in results.values()}) == 1
