"""Passive impact identities, independent tape audit and public ambiguity."""
import json

import numpy as np
import pytest

from scripts.continual import impact_law as law, impact_witness as witness
from scripts.continual.impact_material import apparent


@pytest.mark.parametrize('level', [.46, .62, .69])
def test_reference_and_impulse_inverse(level):
    for model in law.LAWS:
        s = law.calibration(model, level, 2., .02)
        assert apparent(s, 2., .02) == pytest.approx(level, abs=1e-12)
        for u in (.1, .95, 1.5, 2.1):
            for radius in (0., .04, .076):
                e = apparent(s, u, radius)
                assert 0 < e < 1
                assert witness.closing(s, u*(1+e), radius) == pytest.approx(u, abs=1e-12)


def test_disk_recoil_and_speed_effects_can_oppose():
    disk = law.calibration('disk', .62, 2., 0.)
    assert apparent(disk, 1., 0.) == pytest.approx(.62)
    assert apparent(disk, 1., .076) == pytest.approx((disk[0]-5*law.RATIO)/(1+5*law.RATIO))
    both = law.calibration('both', .62, 2., .02)
    assert apparent(both, 1.5, .02) > .62 > apparent(both, 1.5, .076)
    with pytest.raises(ValueError):
        law.calibration('both', .98, 2., .075)
    with pytest.raises(ValueError):
        apparent(both, 1., .081)


def test_jump_witness_without_knowledge_of_the_law():
    dt = np.arange(-90., 120., 30.)
    y = 25.-1.33*dt+2.*np.maximum(dt, 0.)
    np.testing.assert_allclose(witness.arcs(dt, y), (25., -1.33, 2., 0.), atol=1e-10)


def test_nominal_cpp_and_python_agree():
    rows = json.loads((law.ROOT/'results.json').read_bytes())['rows']
    for row in rows:
        for outcome in row['laws'].values():
            for tape in outcome['nominal']:
                for _, _, radius, _, _, closing, coefficient in tape:
                    assert apparent(outcome['settings'], closing, radius) == pytest.approx(coefficient, abs=1e-12)


def test_rank_changes_separate_strict_and_tied():
    a = np.array([[1, 0], [2, 2], [1, 2]])
    b = np.array([[0, 1], [1, 2], [2, 2]])
    assert law.compare(a, b) == dict(flips=1, offers=[0], lost_ties=1, new_ties=1, disjoint_best=[0])


def test_public_pairs_explain_same_jump():
    study = json.loads((law.ROOT/'witness.json').read_bytes())
    for clock in ('stamp', 'equal'):
        for key in study['summary'][clock]['constant_and_both']:
            row = study['rows'][str(key)][clock]['constant_and_both']
            for k in ('constant', 'both'):
                settings = law.calibration(k, .62, 2., 0.)
                face = row['required'][k]
                closing = face-row['incoming']
                assert abs(face-row['encoder']) <= .100
                e = apparent(settings, closing, row['radius'])
                assert closing*(1+e) == pytest.approx(row['jump'], abs=1e-12)
