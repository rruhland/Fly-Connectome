"""CL450 information boundaries and native evidence."""
import json

import numpy as np

from scripts.continual import deep_trigger as trial, deep_trigger_score as score


def test_trigger_requires_outward_packet_and_uses_first_crossing():
    early = [None, [.5, .99, 0., 0., 3.], [.8, 1.4, 0., 0., -.9]]
    assert trial.trigger(early) is None
    valid = [-.35, 1.10, 0., 0., 2.]
    assert trial.trigger(early+[valid, [.3, 1.3, 0., 0., 2.]]) == (3, -.35)


def test_public_choice_does_not_read_teacher_bits():
    common = np.zeros(5)
    vote = [True, False, True]
    for signal in (None, (0, .35), (20, -.35)):
        left = trial.choices("public", None, vote, common, signal)
        right = trial.choices("public", [False, False, False], vote, common, signal)
        np.testing.assert_array_equal(left, right)
        assert left[0][2] < 0
        if signal:
            assert left[1][2] > 0 and (left[1][0] > 0) == (signal[1] < 0)
        else:
            np.testing.assert_array_equal(left[1], left[0])


def test_posture_precedes_late_information():
    common = np.zeros(5)
    vote = [False, False, True]
    for role in ("fold", "public", "late", "idle"):
        a = trial.choices(role, [False]*3, vote, common, (4, .3))
        b = trial.choices(role, [True]*3, vote, common, (4, -.3))
        np.testing.assert_array_equal(a[0], b[0])
        if role == "fold":
            np.testing.assert_array_equal(a[1], b[1])


def test_votes_exclude_all_records_from_same_launch():
    from scripts.continual import shared_preparation as study, public_posture as ballot
    limits = study.old.study.game.motor.Motor(False).limits[:, :5]
    data = list(ballot.read(set(), study, limits))
    assigned = trial.prepare(set(), study)
    assert len(assigned) == len(data)
    for row in data:
        bank = [r for r in data if r["key"][1] != row["key"][1]]
        history = np.stack([np.tile(r["trace"][0], 2) for r in bank])
        labels = np.stack([r["bits"] for r in bank])
        vote = ballot.vote(np.tile(row["trace"][0], 2), history, labels)
        assert vote.tolist() == assigned[row["key"]]["vote"]


def test_all_commands_and_recorded_scores():
    old = json.loads((trial.ROOT/"results.json").read_bytes())
    current = score.report()
    assert all(score.prior.digest(k) == v for k, v in old["pins"].items())
    assert not current["passed"] and len(current["exposed"]) == 44
    assert current["stats"] == old["stats"]
    assert current["rows"] == old["rows"]
    assert current["native"] == 56
