import numpy as np

from scripts.continual import matched_opening as m


def test_position_integrates_velocity_response():
    rng = np.random.default_rng(1590)
    weights = rng.normal(size=(3,8))
    commands = rng.normal(size=(6,3))
    previous = np.zeros(3)
    taps = np.zeros_like(weights)
    total = np.zeros(3)
    for level in commands:
        taps[:,1:] = taps[:,:-1].copy()
        taps[:,0] = level-previous
        previous = level
        total += np.sum(taps*weights, axis=1)
    np.testing.assert_allclose(m.project(commands, weights), total@m.LEV)


def test_braking_offset_and_authority():
    delta = np.array([8., -8., 8.])
    u = np.array([0., 0., 29.])
    origin = np.array([32., -31., -2.])
    np.testing.assert_array_equal(m.bounded(delta, u, origin), [2., -3., 4.])


def test_visual_match_distinct_from_motion():
    flight = dict(interval_ms=240., rise_r=2., drift_r=1.)
    b = dict(key=2, flight=dict(interval_ms=208., rise_r=3., drift_r=0.), enc200=-15.)
    a = dict(key=1, flight=flight, enc200=20.)
    for mode in m.MODES:
        b[mode] = dict(projected=dict(table=18., earlier=21.))
    links = m.overlap([a], [b])
    assert links['visual']['pairs'] == links['approach']['pairs'] == 1
    assert links['measured']['pairs'] == 0


def test_archived_matches_and_opening_limits():
    saved = m.prior.read(m.ROOT/'results.json.gz')
    for k in ('even', 'locked', 'mixed'):
        panel = saved['rows'][k]
        summary = saved['stats'][k]
        assert summary['overlap'] == m.overlap(saved['rows']['desk'], panel)
        signed = [r for r in panel if 'actual' in r]
        assert all(r['following']['counts'][0] == r['actual']['counts'][0] for r in signed)
        assert summary['approach']['max_change'] <= 7
        assert summary['through_due']['max_step'] <= 8
