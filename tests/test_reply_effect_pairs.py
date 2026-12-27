"""CL1829. Causal changes, matched placement effects and chronological play."""
import json

import numpy as np
import pytest

from scripts.continual import reply_effect_smooth as smooth, reply_effect_score as score
from scripts.continual import reply_effect_native as replay, reply_effect_pairs as pairs


@pytest.mark.parametrize('k', (1, 2, 3, 4))
def test_transition_preserves_travel_and_prior_writes(k):
    old = np.full((46, 5), -.02)
    new = np.full((46, 5), .04)
    proposal = smooth.resume(old, new, k)
    np.testing.assert_array_equal(proposal[:k], old[:k])
    np.testing.assert_array_equal(proposal[k+6:], new[k+6:])
    np.testing.assert_allclose(proposal[:k+6].sum(0), new[:k+6].sum(0), atol=1e-15, rtol=0)
    ordinary = pairs.study.policy.resume(old, new, k)
    assert abs(np.diff(proposal, axis=0)).max() < abs(np.diff(ordinary, axis=0)).max()


def test_bounded_even_if_travel_cannot_be_repaid():
    old = np.full((46, 5), -.8)
    new = -old.copy()
    result = smooth.resume(old, new, 4)
    assert abs(result).max() <= .8
    np.testing.assert_array_equal(result[:4], old[:4])
    assert np.all(result.sum(0) < new.sum(0))
    np.testing.assert_array_equal(smooth.resume(old, old, 2), old)


def test_signed_forecast_residual():
    def case(f, late):
        return dict(choice=dict(f=f), revision=dict(later=late))
    a = np.array([1., 2., 3., 4., 5., 6.])
    b = np.array([11., 10., 9., 8., 7., 6.])
    target = a-.1
    opp = b+2.
    fs = replay.predictions(case(a, target), case(b, opp))
    np.testing.assert_allclose(fs, [a, target, target-2., b])


def test_capture_and_grid():
    data = pairs.read(replay.TRIALS)
    result = json.loads(score.GRID.read_bytes())
    assert data['modes'] == list(replay.MODES)
    assert result['early'] == 1
    assert len(data['rows']) == 18
    assert all(r['error'] < 1e-10 for r in data['rows'])
    with np.load(pairs.CUTS) as cuts:
        for k, r in enumerate(data['rows']):
            assert (cuts['i'][k], cuts['role'][k]) == (r['i'], r['role'])
            assert r['verified'] > r['lead']
            assert r['forecasts'][3] == data['rows'][k^1]['forecasts'][0]
    for cause in ('scalar', 'revision'):
        subset = [r for r in data['rows'] if r['cause'] == cause]
        assert score.split(subset) == result['results'][cause]
    assert result['results']['revision']['own']['recorded']['won'] == [5, 7]


def test_continuous_learner_and_common_starts():
    records = pairs.read(smooth.GAME)
    result = json.loads(score.RESULT.read_bytes())
    assert len(records['rows']) == result['n']
    assert result['n'] == 24 or result['stop']
    assert result['advance'] == all(result['gates'].values())
    assert result['n'] == result['scores']['smooth']['complete']
    assert records['rows'][0]['before']['lessons'] == 0
    assert all(a['after'] == b['before'] for a, b in zip(records['rows'], records['rows'][1:]))
    assert sum(len(r['revision'].get('advance', ())) for row in records['rows'] for r in row['requests']) == len(result['revisions'])
    for name, h in records['branches'].items():
        path = smooth.ROOT/f'{name}.json.gz'
        assert pairs.digest(path) == h
        pairs.study.audit.judge(pairs.read(path))
    for k, c in result['effects'].items():
        assert c['net'] == result['scores']['smooth']['total']-result['scores'][k]['total']
        assert c['direct_gain']-c['direct_loss']+c['later'] == c['net']
    assert [r['first'] for r in result['effects']['raw']['rows']] == [r['first'] for r in records['rows']]


def test_height_chart_matches_every_witness():
    from xml.etree.ElementTree import fromstring
    from scripts.continual import reply_effect_chart as chart
    data = pairs.read(replay.TRIALS)
    svg = (smooth.ROOT/'next.svg').read_text()
    assert svg == chart.render(data)
    assert fromstring(svg).tag.endswith('svg')
    assert svg.count('stroke-width="2"') == 18*4
