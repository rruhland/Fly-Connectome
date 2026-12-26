"""CL1466. Causal marks, learned drift, matched moves and physical grading."""
import numpy as np
import pytest

from scripts.continual import pitch_equilibrium as motor


def mark(t, vz, y, z=.05):
    return dict(t=t+.5, y=y, z=z, vz=vz)


def stream():
    return [(.10, True, [mark(.10, -.8, 0)]),
            (.14, True, [mark(.14, .8, .01)]),
            (.18, True, [mark(.18, .5, .014, .08)]),
            (.34, True, [mark(.34, -.8, .02)]),
            (.38, True, [mark(.38, .8, .01)]),
            (.42, True, [mark(.42, .5, .006, .08)])]


def test_only_marks_received_and_earlier_lessons():
    first, second = motor.arcs(stream())
    assert list(motor.arcs(stream()[:3])) == [first]
    assert first.index == 2 and first.vy == pytest.approx(.1)
    assert first.landing > .014
    assert second.index == 5 and second.vy == pytest.approx(-.1)
    memory = motor.Drift()
    a = motor.offsets(first, memory.mean)
    assert a[1] == a[2] == a[3] == -a[4] < 0 and a[0] == 0
    assert memory.update(first, None) is None and memory.count == 0
    assert memory.update(first, second) == pytest.approx(-.2)
    assert memory.mean == pytest.approx(-.2/3)
    b = motor.offsets(first, memory.mean)
    assert b[2] > b[1] > b[3]
    with pytest.raises(ValueError):
        memory.update(second, first)


def test_gaps_and_holds_do_not_trigger():
    assert list(motor.arcs([(t, False, m) for t, _, m in stream()])) == []
    assert list(motor.arcs(stream()[:2]+stream()[3:])) == []
    with pytest.raises(ValueError):
        list(motor.arcs([(.1, True, [mark(.2, .5, 0.)])]))
    assert motor.offsets(None, 1.) == (0,)*5


def test_joint_limits_origin_rate_stop_and_causality():
    proposal = np.zeros((19, 5), int)
    proposal[:, 1:4] = [30, -30, 0]
    proposal[3:11, 1:4] += np.arange(8)[:, None]*[-4, 4, 2]
    proposal[11:] = proposal[10]
    cue = next(motor.arcs(stream()))
    def apply(u):
        return motor.move(u, u[0, 1:4], 11, cue, motor.GRID)
    u = apply(proposal)
    assert (u[:, :2] == proposal[:2]).all()
    assert (u[62] == proposal).all()
    assert (u[:, 11:] == u[:, 10:11]).all()
    assert (u[:, :, ::4] == proposal[:, ::4]).all()
    assert abs(u).max() <= 34 and abs(u-proposal[0]).max() <= 34
    assert abs(np.diff(u, axis=1)).max() <= 8
    other = proposal.copy()
    other[7:] = proposal[6]
    np.testing.assert_array_equal(apply(other)[:, :7], u[:, :7])
    with pytest.raises(ValueError):
        motor.move(proposal, proposal[0, 1:4], 2, cue, [0])


def test_power_requires_contiguous_strikes_after_free_first():
    hits = np.ones((3, 5, 5))
    hits[:, 0] = 0.
    hits[0, 1, 0] = .05
    hits[1, 3, 1] = .0449999
    hits[2, 3, 1] = .045
    assert motor.runs(hits).tolist() == [0, 2, 4]


def test_one_choice_must_survive_all_three_conditions():
    m = np.zeros((3, len(motor.GRID)), int)
    m[0, 0], m[1, 1], m[2, 2] = 3, 2, 2
    m[:, 62] = 1
    a = motor.opportunity(m)
    assert a['factual'] == [1, 3, 1, 3]
    assert a['robust'] == [1, 1, 1, 1]


def test_transfer_vetoes_a_single_displaced_score():
    n = np.ones((4, 3, len(motor.GRID)), dtype=int)
    assert motor.preserve(n)['offset'] == [0, 0, 0]
    n[:, :, 0] = 8
    n[3, 2, 0] = 0
    n[0, 0, 1] = 2
    assert motor.preserve(n[:3])['index'] == 0
    assert motor.preserve(n)['index'] == 1
