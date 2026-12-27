"""CL1666. Robust score boundaries, stress isolation and prefix integrity."""
from hashlib import sha256
import json
import gzip
from pathlib import Path

import numpy as np

from scripts.continual import shared_departure as common
from scripts.continual import shared_departure_audit as audit
from scripts.continual import shared_departure_joint as joint


def load(name):
    record = json.loads(gzip.decompress((common.ROOT/name).read_bytes()))
    for path, digest in record['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    return record


def test_scores_and_priority():
    h = np.zeros((2, 5, 3, 5))
    h[:, :, 1:3] = [.076, .05, .071, .50, .01]
    h[1, 1, 1, 0] = .05
    h[1, 2, 2, 0] = .075
    h[1, 3, 2, 3] = .6
    h[1, 4, 2, 1] = .045
    n, m = common.contacts(h, .6)
    assert n.min(0).tolist() == [2, 0, 2, 1, 2]
    assert m.min(0).tolist() == [2, 0, 1, 1, 1]
    q = common.grade(h, .6)
    np.testing.assert_array_equal(np.floor(q), n.min(0))
    assert np.argmax(q) == 0


def test_perturbations_preserve_ready():
    r = next(iter(common.read_cases().values()))
    x = common.plant(r['params'])
    y = common.plant(r['params'], .2, 3)
    np.testing.assert_array_equal(x, r['params'])
    np.testing.assert_array_equal(y[39:58:9], x[39:58:9])
    assert not np.array_equal(x[31:39], y[31:39])
    assert np.array_equal(x[49:58], y[49:58])
    assert np.array_equal(x[106:], y[106:])
    assert np.array_equal(x[58:62], y[58:62]) and np.array_equal(x[102:106], y[102:106])
    assert 2.9 < abs(y[59:106:4]-x[59:106:4]).max()/common.fork.sim.STEP <= 3
    assert np.array_equal(common.settings(r, 'both')[:, -4], np.repeat(common.spins(r, 'both'), 2))


def test_raw_cue_ignores_equal_stamp_and_missing_mark():
    def read(t, frame, wrist):
        return dict(obs=dict(now=t, frames=[frame], hand=[wrist]))
    trace = [read(.23, (.21, [2, 3, 4]), None), read(.26, (.24, None), dict(stamp=.22, ball=[1, 2, 3]))]
    assert common.first_frame(trace, .21) == (1, .22)
    assert common.first_frame(trace, .22) == (None, None)


def test_symmetric_precision_requires_no_holes():
    spans = np.array([2, 1, 2, 2, 2, 2, 2])
    assert audit.radius(spans, list(range(7))).tolist() == [3, 1]
    spans[3] = 0
    assert audit.radius(spans, list(range(7))).tolist() == [-1, -1]


def test_cue_and_delay_prefix():
    data = load('search.json.gz')
    for x, r in zip(data['rows'], common.read_cases().values(), strict=True):
        u = common.unpack(r, x['pitch']['both'])
        assert x['lastFirst'] < x['stamp'] <= (1+x['cue'])/30 + 1.e-9
        for label, branch in x['branches'].items():
            assert branch['cut'] == x['cue']+(2 if label == 'later' else 0)
            for pitch in branch['pitch']:
                v = common.unpack(r, pitch)
                np.testing.assert_array_equal(v[:branch['cut']], u[:branch['cut']])
                common.past.check(r, r['start'], v)
        v = audit.delay(r, u[None])[0]
        assert np.array_equal(v[:r['start']+1], r['tape'][[0]*(r['start']+1)])
        common.past.check(r, r['start'], v)


def test_grid_retains_all_anchor_worlds():
    data = load('audit.json.gz')
    for r in data['rows']:
        scores = np.asarray([[[int(c) for c in x] for x in world] for world in r['scores']])
        for i, tag in enumerate(common.TAGS, 2):
            grid = r['ids'][tag+'Grid']
            assert set(r['ids'][tag]) <= set(grid)
            for name, weights in data['groups'].items():
                v = scores[weights, i][:, grid]
                check = [int((v//3).min()), int((v%3).min())]
                assert r['tests'][name][tag+'Grid'][i] == check


def test_combined_controls():
    records = load('joint.json.gz')['rows']
    cases = common.read_cases()
    assert len(records) == 54
    for a in records:
        r = cases[a['seed']]
        assert a['nominal'][-1] >= r['actual']['n']
        assert np.all(np.array(a['grid']['full']) <= np.array(a['anchors']['full']))
        u = common.unpack(r, a['pitch'])
        common.past.check(r, r['start'], u)
        if a['tag'] == 'gentle':
            v = audit.delay(r, u[None])[0]
            for pitch in a['shift']:
                w = common.unpack(r, pitch)
                np.testing.assert_array_equal(v[:joint.CUT], w[:joint.CUT])
                common.past.check(r, r['start'], w)


def test_span_respects_declared_grid():
    rows = load('joint.json.gz')['rows']
    span = load('span.json.gz')['rows']
    for a, b in zip(rows, span, strict=True):
        assert a['seed'] == b['seed'] and a['tag'] == b['tag']
        assert b['lift'][2]['first'] == 0.
        if a['tag'] == 'both':
            continue
        local = a['tag'] == 'near'
        width = np.array(b['span']['local' if local else 'zero'])
        assert (width >= (3 if local else 5)).sum(axis=1).tolist() == a['grid']['full'][-1]
