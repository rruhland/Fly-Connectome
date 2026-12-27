"""CL1654. Observer consistency, bounded authority and timing checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import response_consequence as audit, response_consequence_motion as motion


def record():
    return json.loads(gzip.decompress((audit.ROOT / "results.json.gz").read_bytes()))


def test_endpoint_bound_follows_each_axis_independently():
    rng = np.random.default_rng(1654)
    actor = json.loads(audit.ACTOR.read_bytes())
    weights = tuple(np.array(w) for w in (actor['motor']['one'],
                    json.loads(audit.FOLLOW.read_bytes())['w'], actor['transition']))
    for h in (-12., -3., 1.5, 8.):
        t = dict(choice=dict(period=None, h=h, ratio=.7),
                 opening=dict(rise=1.4, ratio=.7), visionBound=dict(age=.096))
        for phase in (None, dict(h=h)):
            t['renewed'] = phase
            u = np.array([30., 1., -22.])
            v = np.array([4., -1., 2.])
            body = np.vstack([np.full(3, -1.), np.full(3, 2.), rng.uniform(-1, 2, (100, 3))])
            d = audit.readout(t, u, v, np.zeros(3), body, weights)[:, -1]
            assert np.all(d <= d[:2].max(axis=0))
            assert np.all(d >= d[:2].min(axis=0))
            assert np.max(abs(d)) <= 4
            if h < -10:
                assert np.all(d == d[0])


def test_cutoff_and_earliest_miss():
    contacts = [dict(time=t, speed=.06, rise=.045) for t in (0., .2, .4)]
    assert audit.hits(contacts, .401) == 2
    assert audit.hits(contacts, .4) == 1
    contacts[1]['speed'] = .05
    assert audit.hits(contacts, .401) == 0


def test_reversal_gap_uses_actual_frame_spacing():
    assert motion.rapid(np.array([4., -4., 0., 0., 4.])) == 1
    assert motion.rapid(np.array([4., -4., 0., 0., 0., 4.])) == 0
    assert motion.rapid(np.array([4., -3., 4.])) == 0


def test_provenance_and_reset_contrast():
    data = record()
    for obj in (data, json.loads((audit.ROOT / 'motion.json').read_bytes())):
        for p, digest in obj['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest() == digest
    for row in data['rows']:
        if not row['offer']:
            for key in audit.MODES:
                for decision in row['replay'][key]:
                    np.testing.assert_allclose(decision['body'][0], decision['body'][1], atol=1.e-10)
                    assert decision['rates'][0] == decision['rates'][1]
        if row['offer'] == 8:
            assert not any(row['replay'].values())


def test_common_windows_and_opportunities():
    data = record()
    rows = data['rows']
    for s in data['modes']:
        times = []
        for row in rows:
            c = row['result'][s]['contacts']
            if len(c) >= 3:
                times.extend(p for p in row['replay'][s] if c[1]['time'] < p['time']
                             and c[2]['time'] - p['time'] >= .1 - 1.e-10)
        report = data['stats'][s]['early3']
        assert len(times) == report['reads']
        for key, (i, j) in audit.TESTS.items():
            changed = [p for p in times if p['rates'][i] != p['rates'][j]]
            assert len(changed) == report['tests'][key]['writes']
    m = json.loads((audit.ROOT / 'motion.json').read_bytes())['stats']
    for key in audit.MODES:
        a = m['all_four'][key]['measured']
        b = m['memory_three'][key]['measured']
        assert sum(a['by_setup']) == sum(a['axes']) == a['total']
        assert sum(b['by_setup']) == sum(b['axes']) == b['total']
        assert a['frames'] <= b['frames'] <= m['full'][key]['measured']['frames']
