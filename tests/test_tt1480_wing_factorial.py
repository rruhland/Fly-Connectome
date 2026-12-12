import numpy as np

from scripts.experimental import tt1480_wing_factorial as pilot


def test_probes_leave_suffix_and_skip_saturated_direction():
    tape = np.zeros((32, 5))
    tape[:9, 0] = .8
    probes = pilot.perturbations(tape, 9)
    assert len(probes) == 27
    assert not np.any(probes[:, 9:])
    assert np.min(probes[:, :9, 0]) == -pilot.PROBE
    assert np.max(probes[:, :9, 0]) == 0.


def test_inverse_preserves_unrequested_dimensions_in_separable_case():
    response = np.r_[np.diag(pilot.SCALE), -np.diag(pilot.SCALE)]
    effects = response.T @ pilot.correction(response, pilot.TARGETS[3])
    np.testing.assert_allclose(effects[[0, 1, 2, 3, 5, 7]], 0., atol=1.e-8)
    assert 0.30 < effects[6] <= .45
    assert -6.0 <= effects[4] < -3.5


def test_receipts_match_pinned_prior_and_preserve_suffix():
    report = pilot._read(pilot.ROOT / 'summary.json')
    rows = report['rows']
    assert report['protocol'] == pilot._hash(pilot.PLAN)
    assert len(rows) == len(set(row['prefix'] for row in rows)) == 31
    assert sum(row['legal'][0] for row in rows) == 11
    for row in rows:
        tape = np.array(row['tape'])
        assert np.max(np.abs(tape)) <= .8 + 1.e-12
        np.testing.assert_array_equal(tape[:, row['clock']:], np.repeat(tape[:1, row['clock']:], 4, axis=0))
