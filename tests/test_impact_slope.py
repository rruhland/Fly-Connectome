from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import impact_slope_score as score


def test_face_acceleration_at_subframe_hit():
    times = np.arange(121)/600
    world = SimpleNamespace(hits=[{}, dict(time=.1, speed=.2, rise=.1)], times=times,
                            frames=-1.5*times**2+.5*times, rig=SimpleNamespace(face=lambda v: [0, 0, v]),
                            sample=lambda t: SimpleNamespace(rotation=np.eye(3)))
    hit = score.at_hit(world)
    assert hit['acceleration'] == pytest.approx(-3)
    assert hit['pitch'] == 0


def test_opposite_slope_requests_and_replay():
    groups, waits = {}, {}
    for k in score.ROLES:
        data = score.audit.load(score.ROOT/f'{k}.json.gz', set())
        groups[k], waits[k] = data['groups'], data['waits']
        assert len(waits[k]) == 4 and not any(t['allowed'] or t['wrote'] for t in waits[k])
        for g in range(4):
            archive = score.audit.load(score.ROOT/f'{k}-{g}.json.gz', set())
            requests = [t['readout']['slope'] for row in archive['rows'] for t in row['trace']
                        if t.get('readout') and t['readout']['h'] > .5]
            assert set(requests) == {(-3, 0, 3)[score.ROLES.index(k)]}
    groups['cold'] = score.audit.load(score.base.prior.ROOT/'results.json', set())['groups']['cold']
    d = score.grade(groups, waits)
    saved = score.audit.load(score.ROOT/'results.json', set())
    assert d['median'] == saved['median'] and d['checks'] == saved['checks']
    assert d['lower'] == 5 and not d['passed']
