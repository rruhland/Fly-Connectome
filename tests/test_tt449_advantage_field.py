import numpy as np

from scripts.experimental.tt449_advantage_field import Field


def observed_field(competence=0.0, releases=(15, 27, 35, 47)):
    n = len(releases) * 2
    rate = np.where(np.arange(n) % 2 == 0, 0.4, -0.4)
    steps = np.zeros((n, 5))
    steps[:, 0] = rate
    return Field(dict(
        key=np.zeros((n, 21)), du=steps, y=2.*rate,
        groups=np.repeat(releases, 2), command=np.zeros((n, 5)), weight=np.ones(n),
        nominal_x=np.zeros((n, 21)), nominal_y=np.full(n, competence),
        nominal_groups=np.repeat(releases, 2),
    ))


def test_supported_signed_advantage_uses_both_directions():
    direction, support, _ = observed_field().direction(np.zeros(21), np.zeros(5))
    assert support > 0.4
    assert direction[0] > 0
    assert np.array_equal(direction[1:], np.zeros(4))


def test_unsupported_body_or_single_release_preserves_the_base():
    for model, key in ((observed_field(), np.full(21, 4.0)), (observed_field(releases=(15,)), np.zeros(21))):
        direction, support, _ = model.direction(key, np.zeros(5))
        assert support == 0.0
        assert np.array_equal(direction, np.zeros(5))


def test_observed_base_competence_shrinks_correction():
    weak, _, p0 = observed_field(0.0).direction(np.zeros(21), np.zeros(5))
    strong, _, p1 = observed_field(1.0).direction(np.zeros(21), np.zeros(5))
    assert p1 > p0
    assert 0 < strong[0] < weak[0]
