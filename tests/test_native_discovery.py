import numpy as np
from scripts.continual.native_discovery_score import job, report, ROOT, _read


def test_identical_first_draws_and_limited_pulses():
    noise = np.random.default_rng(42).normal(size=(16, 10))
    x = np.zeros((1, 10))
    for adaptive in (False, True):
        z = job.proposal(noise, x, np.zeros(1), adaptive)
        np.testing.assert_array_equal(z, noise)
        u = np.full((job.LEAD+32, 5), .35)
        v = job.moves(u, 20., np.full(5, .012), z)
        end = job.LEAD+6
        np.testing.assert_array_equal(v[:, :end], np.broadcast_to(u[:end], v[:, :end].shape))
        assert abs(v).max() <= .8 and np.any(v[:, end:] != u[end:])


def test_nominal_ranking_and_perturbed_recount():
    r = report()
    assert r == _read(ROOT/'results.json') and not any(r['passed'].values())
    assert all(p['unpaid']['stable']['either'] == 0 for p in r['panels'])
