"""Public factorial intervention checks for CL1670."""
import gzip
import json
from pathlib import Path

import numpy as np
from scripts.continual import recourse_factor as study


def test_joint_phase_mask():
    m = study.masks(7, 4, True)
    assert m.shape == (72, 7, 3)
    assert m[32, 4:, 2].all() and m[32].sum() == 3
    assert m[6, :4, 1:].all() and m[6].sum() == 8
    assert m[66, :2].all() and not m[66, 2:].any()
    assert study.masks(0, 0).shape == (64, 0, 3)


def test_intervention_only_direct_channels():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(8, 35))
    prior = np.array([-.5, .45, 1.25])
    z = study.intervene(x, prior, study.masks(8, 4))
    np.testing.assert_array_equal(z[0], x)
    np.testing.assert_array_equal(z[63, :, 3::11], np.zeros((8, 3)))
    np.testing.assert_allclose(z[63, :, 2::11], x[:, 2::11]+x[:, 3::11]*[-1.5, 0., 1.5])
    np.testing.assert_array_equal(z[63, :, 9::11], x[:, 9::11])


def test_factorial_and_contacts():
    a = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    b = json.loads((study.ROOT/'lift.json').read_bytes())
    for d in (a, b):
        assert study.pins(map(Path, d['pins'])) == d['pins']
    outputs = {r['seed']:r['arms'][0] for r in a['rows']}
    assert len(outputs) == 24 and len(b['rows']) == 22
    for r in b['rows']:
        details = outputs[r['seed']]
        h = np.array(details['lifts'])[[0, 3], :, 0]
        np.testing.assert_allclose(h, np.array(r['lift']).sum(2), atol=1.e-9, rtol=0)
        assert details['scores'][0] == details['scores'][5]
    row = outputs[165219]
    assert row['scores'][69] == row['scores'][0]
    assert row['scores'][-1] == row['scores'][68]
