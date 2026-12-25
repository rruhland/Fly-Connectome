import gzip
import json

import numpy as np
import pytest

from scripts.continual import first_write_frontier as f


def one_tick(old=0, origin=0, previous=0, issued=0, aim=None, smooth=False):
    matrix = np.array([[1., 0., 0.], [1., 0., 0.]])
    return f.frontier([(np.zeros(2), matrix)], *[np.array([v, 0., 0.])
                      for v in (old, origin, previous, issued)], aim, smooth=smooth)


def test_rate_absolute_and_local_intersections():
    assert one_tick(issued=4) == dict(free=8, issued=4, hold=0)
    assert one_tick(old=32, origin=2)['free'] == 2
    assert one_tick(old=29, origin=-4)['free'] == 1
    assert one_tick(aim=2)['free'] == 3
    assert one_tick(aim=2)['hold'] is None
    assert one_tick(previous=-5, smooth=True)['free'] == 3


def test_one_hold_leaves_later_increments_free():
    zero = np.zeros(3)
    matrix = np.array([[0.]*6, [1., 0., 0., 1., 0., 0.]])
    result = f.frontier([(np.zeros(2), matrix)], zero, zero, zero, -zero-2, 0.)
    assert result == dict(free=16, issued=6, hold=8)


def test_common_controls_across_filters_and_times():
    zero = np.zeros(3)
    a = np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
    model = np.array([0., 0., 4.]), a
    args = zero, zero, zero, np.array([3., 0., 0.]), 0.
    assert f.frontier([model], *args) == dict(free=2, issued=1, hold=0)
    later = np.zeros((2, 6))
    later[1, 0] = -1.
    assert f.frontier([model, (np.zeros(2), later)], *args)['free'] == 0


def test_encoder_motion_and_pending_increment_have_distinct_clocks():
    w = [[0., 1.]+[0.]*6]*3
    prefix = [dict(encoder=[0.]*3, issued=[0.]*5) for _ in range(10)]
    prefix[-2]['issued'][1] = f.STEP
    prefix[-1]['readout'] = dict(weights=w)
    taps = f.kernels([[0.]*8])
    p, design = f.linearize(prefix, np.zeros(3), taps, .5)
    np.testing.assert_allclose(p, [f.STEP/2, 30*f.LEVER[0]*f.STEP])
    np.testing.assert_allclose(design[1], 0.)
    _, design = f.linearize(prefix, np.zeros(3), taps, 1.5)
    np.testing.assert_allclose(design[1, :3], 30*f.LEVER*f.STEP)


@pytest.mark.parametrize('role', ['mean', 'local'])
def test_forecast_needs_only_prefix_and_public_fields(role):
    with gzip.open(f.ROOT.parent/f.SOURCES[role]/'part-0.json.gz') as stream:
        row = next(r for r in json.load(stream) if r['role'] == role and r['level'] == .53)
    keys = ('i', 'issued', 'encoder', 'readout')
    trace = []
    for t in row['trace']:
        trace.append({k: t.get(k) for k in keys})
        if t.get('readout'):
            break
    data, _ = f.public(trace, np.array(row['prefix']['origin'][1:4]),
                       f.kernels(json.loads(f.FILTERS.read_text())))
    assert data['primary']['free'] >= data['primary']['issued']-1.e-6
    assert data['relaxed']['free'] >= data['primary']['free']-1.e-6
    assert data['primary']['free'] >= data['window']['free']-1.e-6
