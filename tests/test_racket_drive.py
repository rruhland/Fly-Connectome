from types import SimpleNamespace
import json

import numpy as np
import pytest

from scripts.continual import racket_drive as job, racket_drive_score as score
from scripts.continual import joint_practice as practice, joint_practice_score as select


def test_material_change_is_scoped():
    def world():
        blade = SimpleNamespace(solref=np.array([-10., -25.]))
        return SimpleNamespace(model=SimpleNamespace(geom=lambda name: blade))
    a, b = world(), world()
    with pytest.raises(RuntimeError):
        with job.response(a, b, 135.):
            for obj in (a, b):
                assert obj.model.geom('learner_racket').solref[1] == -135.
            raise RuntimeError('interrupted')
    assert all(obj.model.geom('learner_racket').solref[1] == -25. for obj in (a, b))
    change = job.profile(24, 46)
    np.testing.assert_array_equal(change[:5], 0.)
    assert change[20] < change[21] == 0 < change[22]
    np.testing.assert_array_equal(change[27:], 0.)


def test_shifted_legal_returns_and_pins():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    assert all(score.audit.digest(p) == h for p, h in r['pins'].items())
    assert not score.passed(r['summary']) and not r['passed']
    for mode in job.LEVELS:
        assert score.summarize(r['rows'], mode) == r['summary'][mode]
    assert all(row['stock']['hit'] == row['medium']['hit'] for row in r['rows'])


def test_coordination_stays_in_bounds_and_keeps_prefix():
    rng = np.random.default_rng(881)
    u = rng.uniform(-.8, .8, size=(46, 5))
    candidates = np.stack([practice.adapt(u, 24.5, v) for v in practice.variants()])
    np.testing.assert_array_equal(candidates[0], u)
    assert np.max(np.abs(candidates)) <= .8
    assert np.all(candidates[:, :4] == u[:4])
    assert np.all(candidates[:, :, [0, 4]] == u[:, [0, 4]])


def test_choice_excludes_held_out_awards_and_stability():
    d = json.loads((practice.ROOT/'results.json').read_bytes())
    assert all(score.audit.digest(p) == h for p, h in d['pins'].items())
    a, costs = np.array(d['awards']), np.array(d['costs'])
    chosen = d['scores']['practice']['choices']
    for fold in range(4):
        alternate = a.copy()
        group = slice(fold*6, fold*6+6)
        alternate[group] = ~alternate[group]
        alternate[:, :, 1:] = ~alternate[:, :, 1:]
        out = select.decide(alternate, costs)
        assert out['scores']['practice']['choices'][group] == chosen[group]
    assert d['robust'] == 1 and not d['passed']
