import numpy as np
import pytest

from scripts.experimental.tt617_impact_stability import Stroke, compare, crossing, gate, match, summarize


class Board:
    def predict(self, q):
        return np.asarray(q)


def sample(t, ball_y, paddle_y, ball_speed=-3.):
    return dict(t=t, q=[0., paddle_y, 1., 0., 1., 0.], ref=[0.] * 6,
                x=[0., ball_y, 1., 0., ball_speed, 0.])


def test_first_crossing_freezes_ball_state_for_both_older_impulses():
    previous = [0., -1.54, 1., 0., 1., 0.]
    samples = [sample(10, -.9, -1.52), sample(11, -1.1, -1.49), sample(12, -1.23, -1.45)]
    baseline = crossing(samples, previous, Board())
    assert baseline.tick == 12
    assert baseline.closing_speed == pytest.approx(5.4)
    assert baseline.score == pytest.approx(.6)
    since_moved = [sample(10, -.75, -1.52, -4.), sample(11, -1.05, -1.49, -6.), samples[2]]
    assert crossing(since_moved, previous, Board()) == baseline
    assert crossing(samples + [sample(13, -1.24, -1.50)], previous, Board()) == baseline


def test_rotation_changes_the_impulse_direction_and_closing_speed():
    theta = np.deg2rad(30.)
    normal = [np.sin(theta), np.cos(theta), 0.]
    samples = [sample(10, -.90, -1.50), sample(11, -1.10, -1.50), sample(12, -1.23, -1.50)]
    samples[2]["q"][3:] = normal
    stroke = crossing(samples, samples[0]["q"], Board())
    # The stationary paddle pivots about its center on the crossing tick.
    closing = 3 * normal[1] - .27 * 60 * (normal[1] - 1)
    expected = np.linalg.norm(closing * np.array(normal) - [0., 3., 0.]) / np.sqrt(2)
    assert stroke.closing_speed == pytest.approx(closing)
    assert stroke.score == pytest.approx(expected)


def test_missing_history_fails_instead_of_filling_ticks():
    samples = [sample(10, -.9, -1.52), sample(12, -1.23, -1.45)]
    with pytest.raises(ValueError, match="Incomplete paddle history"):
        crossing(samples, samples[0]["q"], Board())


def test_match_uses_both_calipers_and_equal_scores_split_credit():
    normal = (0., 1., 0.)
    tilted = (np.sin(np.deg2rad(8.)), np.cos(np.deg2rad(8.)), 0.)
    strokes = [Stroke(12, 1., 4., normal), Stroke(12, 1., 4.5, normal),
               Stroke(12, 2., 4., normal), Stroke(12, 3., 4., tilted), Stroke(12, 4., 5.1, normal)]
    eligible = match(strokes)
    assert eligible == [(0, 1), (0, 2), (1, 2)]
    pairs, faults = compare(strokes, eligible, [False, True, False, False, True])
    assert pairs["mixed_pairs"] == 2
    assert pairs["concordance"] == .75
    assert faults == {0, 2}


def test_concordance_weights_each_informative_parent_and_applies_gate_strictly():
    counts = ("trials", "legal", "faults", "missing_exits", "missing_exit_faults", "contactless_faults",
              "eligible_pairs", "mixed_pairs", "wins", "losses", "ties", "paired_faults",
              "paired_missing_exit_faults", "paired_contactless_faults")
    parent = dict.fromkeys(counts, 0)
    parents = [dict(parent, concordance=1., mixed_pairs=1), dict(parent, concordance=0., mixed_pairs=10),
               dict(parent, concordance=None)]
    result = summarize(parents)
    assert result["concordance"] == .5
    assert result["informative_parents"] == 2
    all_parents = dict(informative_parents=20, concordance=.65)
    groups = {"compact": {"concordance": .51}, "lateral": {"concordance": .51}}
    assert gate(all_parents, groups, {"concordance": .51})["decision"] == "advance"
    assert gate(all_parents, groups, {"concordance": .5})["decision"] == "stop"
    assert gate(all_parents, dict(groups, compact={"concordance": None}),
                {"concordance": .51})["decision"] == "stop"
