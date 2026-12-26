from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import affine_support as model, affine_support_score as score
from scripts.continual.affine_history import affine


def test_prior_bins_integrate_nominal_response():
    k = np.arange(8, dtype=float)
    np.testing.assert_allclose(model.resample(k, np.nan), k)
    np.testing.assert_allclose(model.resample(k, np.log(1000/60)), np.repeat(k[:4]/2, 2))
    np.testing.assert_allclose(model.resample(k, np.log(2000/30)), [1, 5, 9, 13, 0, 0, 0, 0],
                               atol=1.e-12)


def test_single_solve_matches_explicit_residual_training():
    rng = np.random.default_rng(1445)
    x = rng.normal(size=(24, 3, 13))
    q = rng.normal(size=(3, 13))
    kernels = rng.normal(size=(2, 3, 8))
    y = rng.normal(size=(24, 3))
    w = rng.random((3, 24))
    prior, correction, local = model.residuals(x, y, w, q, kernels)
    np.testing.assert_allclose(local, affine(x, y, w, q)[0], atol=1.e-12)
    for i, k in enumerate(kernels):
        residual = y - (x[:, :, :8]*k).sum(axis=2)
        np.testing.assert_allclose(correction[i], affine(x, residual, w, q)[0], atol=1.e-12)
        np.testing.assert_allclose(prior[i], (q[:, :8]*k).sum(axis=1))


def test_single_identical_example_gets_half_of_residual():
    k = np.array([.25] + [0.]*7)
    memory = model.Calibrated(np.tile(k, (3, 1)), k)
    z, u = np.zeros(3), np.array([.3, .5, -.2])
    p = memory.tick(0., u, z, controls=True)
    np.testing.assert_allclose(p['broad'], u*.25)
    np.testing.assert_allclose(memory.evidence, 0.)
    memory.tick(30., u, u*.5)
    memory.begin()
    p = memory.tick(0., u, z, controls=True)
    np.testing.assert_allclose(memory.evidence, 1.)
    np.testing.assert_allclose(p['broad'], u*.375)
    np.testing.assert_allclose(p['zero'], u*.25)
    np.testing.assert_allclose(p['slope'], u*.5)


def test_replay_pins_and_gates():
    saved = json.loads((score.ROOT/'results.json').read_bytes())
    assert score.gates(saved['stats']) == saved['gates']
    assert score.summarize(saved['histories']) == saved['stats']
    for name, digest in saved['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest


def test_support_bins_reconstruct_all_scored_forecasts():
    saved = json.loads((score.ROOT/'results.json').read_bytes())
    for history in saved['histories']:
        for rows in history.values():
            for row in rows:
                cells = row['by_support']
                assert sum(x['n'] for x in cells.values()) == 3*row['n']
                for key in ('state', 'command'):
                    n = sum(x['n'] for label, x in cells.items() if key+'0' in label)
                    assert n == row['support'][key]['below']
                for method in ('broad', 'local', 'slope', 'fixed'):
                    total = sum(x['absolute_sum'][method] for x in cells.values())
                    assert abs(total/(3*row['n'])-row['scores'][method]['all']) < 1.e-12
