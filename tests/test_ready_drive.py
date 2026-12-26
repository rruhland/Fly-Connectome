import gzip
import json

import numpy as np

from scripts.continual.ready_displacement import Response
from scripts.continual.ready_drive_play import Player, ROOT
from scripts.continual.ready_drive_return import coordinate, intermediate


def read(name):
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def test_movement_equations_and_reset():
    prior = np.arange(24).reshape(3, 8)/100.
    rng = np.random.default_rng(1610)
    observer = Response(prior)
    x, y = [], []
    for steps in (30, 60):
        u, q = rng.integers(-12, 12, (2, steps, 3))
        got = observer.follow(u, q)
        x.append(np.lib.stride_tricks.sliding_window_view(
            np.pad(u-u[0], ((7, 0), (0, 0))), 8, axis=0)[:, :, ::-1])
        y.append(q-q[0])
        for j in range(3):
            design = np.vstack((np.vstack(x)[:, j], 2.*np.eye(8)))
            value = np.r_[np.vstack(y)[:, j], 2.*prior[j]]
            w = np.linalg.lstsq(design, value, rcond=None)[0]
            np.testing.assert_allclose(w[:3].sum(), got[j], atol=1.e-12)


def test_no_future_receipt_and_delayed_activation():
    u = np.arange(30)[:, None]*np.ones((1, 3))
    q = np.maximum(u-2, 0)
    prior = np.zeros(24)
    a, b = Player('ready', prior), Player('delay', prior)
    a.prepare(u, q)
    b.prepare(u, q)
    assert a.snapshot.any()
    for i in range(7):
        before = a.read(u[i], q[i])
        delayed = b.read(u[i], q[i])
        np.testing.assert_array_equal(before, a.snapshot)
        np.testing.assert_array_equal(delayed, before if i >= 6 else np.zeros(3))


def test_return_targets_and_leading_joint():
    pose = np.array([0, -34, -34, -34, 0])
    target = np.array([0, 6, 6, 6, 0])
    np.testing.assert_array_equal(intermediate(pose, target), [0, -4, -4, -4, 0])
    enc = np.array([0, -41, -34, -34, 0])
    np.testing.assert_array_equal(coordinate(target, pose, enc), [0, -33, -32, -32, 0])


def test_archives_and_controls():
    old = read('results.json.gz')
    restore = read('return.json.gz')
    mean = read('mean.json.gz')
    train = json.loads((ROOT/'fit.json').read_bytes())
    np.testing.assert_array_equal(mean['mean'], np.mean([r['body'] for r in train['records']], axis=0))
    assert len(old['rows']) == len(mean['rows']) == 384 and len(old['stresses']) == 288
    assert sum(r['visible'] for r in restore['verified']) == 44
    assert sum(r['changed'] for r in restore['verified']) == 38
    primary = [r for r in old['rows'] if r['layout'] in ([0, 1, 0], [1, 0, 1])]
    assert len(primary) == len(restore['rows']) == 96
    for a, b in zip(primary, restore['rows'], strict=True):
        assert (a['panel'], a['layout'], a['seed']) == (b['panel'], b['layout'], b['seed'])
        for role in ('fixed', 'latest', 'local'):
            assert b['table'][role]['commands'] == a['table'][role]['commands']
        for k, t in b['table'].items():
            assert abs(np.diff(t['ready']['u'], axis=0)).max() <= 2
            if b['start'] is None:
                assert t['hits'] == 0 and not t['body']
            else:
                assert np.all(np.array(t['commands'][b['stop']:]) == t['commands'][b['stop']-1])
    for role, stats in old['stats']['primary'].items():
        assert stats['total'] == sum(stats['attempts']) == sum(stats['by_order'].values())
        assert stats['total']+stats['gain']-stats['loss'] == old['stats']['primary']['ready']['total']
        if role != 'prior':
            assert stats['floor'] <= min(stats['signs'])
