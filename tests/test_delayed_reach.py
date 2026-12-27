"""Public late-fork diagnostics and geometric enclosure checks."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import delayed_reach as study, delayed_reach_geometry as geometry


@pytest.fixture(scope='module')
def data():
    return json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))


def test_gate_and_streak():
    h = np.zeros((6, 16, 5))
    h[:, 1:3, :4] = [.051, .045, .04, .4]
    h[1, 1, 3] = .5
    h[2, 1, 0] = .05
    h[3, 1, 3] = -.4
    h[4, 2, 1] = .04499
    h[5, 2, 3] = .5
    n, f = study.score(h, .5)
    assert n.tolist() == [2, 0, 0, 0, 1, 1]
    assert np.all(np.floor(f) == n)


def witness(r, branch):
    out = np.asarray(r['tape']).copy()
    cut, stop = branch['cut'], r['stop']
    out[cut:stop, 1:4] = branch['pitch']
    out[stop:] = out[stop-1]
    return out


def test_frozen_commands_and_pins(data):
    assert study.pins(map(Path, data['pins'])) == data['pins']
    for row in data['rows']:
        r = dict(row, tape=np.array(row['tape']))
        previous = r['actual']['n']
        for arm in r['branches']:
            u = witness(r, arm)
            study.check(r, arm['cut'], u)
            assert arm['n'] >= previous
            previous = arm['n']


def test_after_second_preserves_departure(data):
    rows = [r for r in data['rows'] if 'two+0' in r['cuts']]
    assert len(rows) == 21
    for r in rows:
        old = r['actual']['contacts'][1]
        assert (1+r['cuts']['two+0'])/30 >= old['time']-1.e-10
        for arm in r['branches']:
            if arm['cut'] >= r['cuts']['two+0']:
                assert arm['contacts'][1]['outgoing'] == old['outgoing']


def test_reach_exclusions_and_controls(data):
    g = json.loads((study.ROOT/'geometry.json').read_bytes())
    assert study.pins(map(Path, g['pins'])) == g['pins']
    assert len(g['rows']) == 21 and sum(r['actual'] <= .076 for r in g['rows']) == 11
    m = {r['seed']:r for r in g['rows']}
    for r in m.values():
        assert r['error'] < 1.e-8
        assert r['lower'] <= r['actual']
        assert (r['lower'] > .076) == (r['actual'] > .076)
    for r in data['rows']:
        if r['seed'] in m:
            for arm in r['branches']:
                if arm['cut'] >= r['cuts']['two+0'] and len(arm['contacts']) >= 3:
                    assert arm['contacts'][2]['radius'] >= m[r['seed']]['lower']


def test_pose_box_includes_delayed_motion(data):
    for r in data['rows']:
        if 'two+0' not in r['cuts']:
            continue
        p, stop = np.array(r['params']), r['stop']
        u = np.asarray(r['tape'][:stop])
        cut = r['cuts']['two+0']
        center, width, linear = geometry.angles(p, u, cut, r['accel'], r['caps'])
        b, ((y, ey), (z, ez)), _, n, dn = geometry.rigid(p, center, width, linear)
        bound = np.hypot(abs(y).sum(1)+ey, abs(z).sum(1)+ez)
        for arm in r['branches']:
            if arm['cut'] < cut:
                continue
            v = witness(r, arm)[:stop]
            q, dq, var = geometry.angles(p, v, stop, r['accel'], r['caps'])
            assert np.all(abs(q-center) <= width+1.e-10)
            f, _, _, h, _ = geometry.rigid(p, q, dq, var)
            assert np.all(np.linalg.norm(b-f, axis=1) <= bound+1.e-10)
            assert np.all(np.linalg.norm(h-n, axis=1) <= dn+1.e-10)


def test_compatible_prefix(data):
    from scripts.continual import delayed_reach_score as report
    r = next(x for x in data['rows'] if x['seed'] == 165212)
    at = r['cuts']['two+3']
    arm = report.best(r, at)
    assert report.changed(r, arm) == at
    assert arm['n'] == 2 and report.best(r, at+1)['n'] == 1
    np.testing.assert_array_equal(witness(r, arm)[:at], r['tape'][:at])
