import json

import numpy as np

from scripts.continual import impact_position as position


def test_radius_interactions_recovered_in_surface_frame():
    truth = [.75, .94, -.3, .05]
    rows = []
    for radius in (0., .012, .054, .076):
        r = dict(X=np.eye(3, 2), velocity=np.array([1., 2., 3.]), radius=radius)
        r['w'] = r['velocity'] + position.design(r, radius) @ truth
        rows.append(r)
    np.testing.assert_allclose(position.fit(rows), truth)
    assert position.errors(rows, dict(truth=truth))['truth'] < 1.e-12
    assert position.eligible(rows[-1])
    assert not position.eligible(dict(rows[-1], radius=.077))
    assert not position.eligible(dict(rows[-1], w=[np.nan, 1., 2.]))


def test_screen_requires_each_control():
    p = dict(elastic=1., constant=.5, shuffle=.6, radial=.45)
    assert position.passes(p)
    assert not position.passes(dict(p, radial=.46))
    assert not position.passes(dict(p, shuffle=.49))


def test_ending_audit():
    d = json.loads((position.ROOT/'results.json').read_text())
    faults = [r for r in d['coverage'] if not r['legal']]
    assert sum(r['shots'] for r in faults) == 24
    assert sum(r['contact'] for r in faults) == 15
    for r in faults:
        assert sum(r['endings'].values()) == r['contact']
        assert sum(r['no_contact'].values()) == r['shots'] - r['contact']
    assert all(not position.passes(d['panels'][p]['errors']) for p in ('CL488', 'CL523'))
    assert not d['passed']
