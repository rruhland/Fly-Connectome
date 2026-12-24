import json

import numpy as np
import pytest

from scripts.continual import velocity_space as search, velocity_space_score as teacher
from scripts.continual import motion_reuse_score as reuse, contact_resolution_score as refine


def test_slope_and_endpoint_are_independent_and_commands_bounded():
    b = search.basis(46, 25.)
    np.testing.assert_array_equal(b[:5], 0.)
    np.testing.assert_array_equal(b[24], [1., 0.])
    np.testing.assert_array_equal(b[30:], np.tile([1., 3.], (17, 1)))
    limits = np.repeat([[.05], [-1.], [1.]], 5, axis=1)
    z = np.stack([np.zeros(10), np.full(10, 3.), np.full(10, -3.)])
    u = np.random.default_rng(883).uniform(-.8, .8, size=(46, 5))
    v = search.generate(np.ones(5), u, 25., z, limits)
    np.testing.assert_array_equal(v[0], u)
    assert np.max(abs(v)) <= .8 and np.all(v[:, :4] == u[:4])


def test_repeated_candidates_cannot_terminate_the_search_early():
    def grade(u):
        return np.ones((len(u), 3), bool), {'exit':np.zeros((len(u), 9)), 'legal':np.ones(len(u), bool)}
    best, rounds = search.search(grade, lambda z:np.zeros((len(z), 46, 5)), 883)
    assert len(rounds) == 6 and not best.any()


@pytest.mark.parametrize('module', [teacher, reuse, refine])
def test_result_integrity(module):
    result = json.loads((module.ROOT/'results.json').read_bytes())
    assert all(module.audit.digest(k) == v for k, v in result['pins'].items())
    if module == teacher:
        assert result['legal'] == [0, 16] and result['stable'] == [0, 6] and not result['passed']
        return
    rows = sorted([r for i in range(4) for r in module.audit.load(
        module.ROOT/f'case-{i}.json.gz', set())['rows']], key=lambda r:r['game'])
    if module == reuse:
        assert not result['reuse_available']
        assert reuse.sensitivity(rows) == result['sensitivity']
        for mode in ('stock', 'medium'):
            assert reuse.summarize(rows, mode) == result[mode]
        return
    for mode in ('stock', 'medium'):
        a, t, v = reuse.arrays(rows, mode)
        for i, role in enumerate(('original', 'selected')):
            idx = slice(4*i, 4*i+4)
            assert refine.sensitivity(v[:, idx].swapaxes(1, 2), a[:, idx].swapaxes(1, 2)) == result[mode+'_'+role]


def test_missing_contacts_are_failures_and_velocity_uses_only_matched_heights():
    v = np.zeros((3, 5, 4, 3))
    v[:, 1:, :, 0] = [1., .5, .25, .125]
    v[0, 1, 0] = np.nan
    a = np.isfinite(v).all(-1)
    result = refine.sensitivity(v, a)
    assert result['paired'] == 14 and result['contact'] == [14, 15, 15, 15]
    assert result['stable'] == [2, 3, 3, 3] and result['smaller'] == 11
    assert result['variation'] == [1., .5, .25, .125] and result['confound']
