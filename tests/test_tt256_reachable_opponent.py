import numpy as np
import pytest

from scripts.experimental.tt256_reachable_opponent import (
    ATLAS, BOUNDS, INTERIOR, PROFILE, Atlas, draw, load_atlas,
)


def simple(clock=.60):
    return Atlas(dict(schema=PROFILE, ball_radius_m=.020, blade_radius_m=.076,
                      blade_half_thickness_m=.006, witnesses=[dict(
                          kind='clock_pose', release=8, lead_s=clock,
                          blade=[0., -1.55, 1.], normal=[0., 1., 0.], cad_clearance_m=.015)]))


def flight(x, lead=.6, toward=-3.5):
    start = -1.525 - toward * .004
    return np.array([[lead, x, start, 1., 0., toward, 0.],
                     [lead + .004, x, -1.525, 1., 0., toward, 0.]])


def test_certifies_only_inward_crossings_through_reserved_face():
    atlas = simple()
    found = atlas.screen(flight(.018))
    assert found['radial_m'] == pytest.approx(.018)
    assert found['support'] == 'clock_pose'
    assert atlas.screen(flight(INTERIOR + .001)) is None
    assert atlas.screen(flight(.02, toward=.3)) is None
    assert atlas.screen(flight(.02, lead=.32)) is None
    assert atlas.screen(flight(.02, lead=.32), timing=False) is not None
    assert atlas.screen(flight(.02, toward=-5.)) is None
    assert atlas.screen(flight(.02, toward=-5.), timing=False) is not None


def test_seed_streams_are_signed_continuous_and_independent_by_reply():
    nominal = dict(id=23, seed=50, reply_seed=73)
    alternate = dict(nominal, reply_seed=87)
    lo, hi = np.asarray(BOUNDS).T
    assert draw(nominal, 0) == draw(alternate, 0)
    assert draw(nominal, 1) != draw(alternate, 1)
    goals = np.asarray([draw(nominal, j) for j in range(101)])
    assert np.unique(goals, axis=0).shape == goals.shape
    assert np.all((goals > lo) & (goals < hi))
    assert (goals[:, 0].min() < -.24) and (goals[:, 0].max() > .24)


def test_real_stock_atlas_contains_both_kinds_and_valid_clocks():
    assert ATLAS.is_file()
    atlas = load_atlas()
    assert atlas.earned.sum() == 87 and (~atlas.earned).sum() > 300
    assert len({r['release'] for r in atlas.rows}) >= 10
    assert np.max(atlas.clock) < .91
    with pytest.raises(ValueError):
        simple(2.)
