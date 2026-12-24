import numpy as np

from scripts.continual import motion_limits as check


def test_all_attempts_reached_and_measured():
    data = check.load(check.ROOT/'results.json', set())
    with np.load(check.ROOT/'movement.npz') as z:
        traces = z['joint_and_command']
    for r, t in zip(data['rows'], traces, strict=True):
        k = int(np.floor(r['target']+1.e-8))
        assert r['valid'] and r['stop_tick'] >= r['target']-1.e-8 and 1 <= k < r['n']
        np.testing.assert_array_equal(t[k-1, 5:]-t[k, :5], r['error'])
    for k, v in check.grade(data['rows']).items():
        assert data[k] == v
    assert data['early']['n'] == 224 and data['early_best']['n'] == 7
    assert data['won']['n'] == 41 and data['early']['median'][1] > .60


def test_stop_before_goal_separate_from_final_tracking_error():
    trace = np.zeros((10, 17))
    trace[0, :2] = [1, .12]
    entry = check.summarize(trace, 7.5, 'early', False, False)
    assert entry['stop'] == 'speed' and not entry['valid'] and entry['error'] is None
