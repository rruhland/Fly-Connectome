"""CL433 decision, independent launch grouping and archived outcome checks."""
from scripts.continual.visible_recovery_score import (
    ROOT, authority, read, report, selections, summary,
)
from scripts.continual.visible_recovery_trials import median_reference


def test_choice_and_timing():
    p = dict(crop=[9., 1.], body_ball=[9., .99], shuffle=[-4., 1.4])
    result = selections(p)
    assert result["crop"] == result["shuffle"] == "early"
    assert result["delayed"] == "late" and result["body_ball"] == "keep"
    p["crop"] = [-9., .99]
    assert selections(p)["crop"] == selections(p)["delayed"] == "keep"


def test_no_demonstration_from_queried_launch():
    bank = [dict(source=0, goal=[7]*6), dict(source=0, goal=[9]*6),
            dict(source=1, goal=[1]*6), dict(source=2, goal=[3]*6),
            dict(source=2, pose=[8]*5)]
    assert median_reference(bank, 0).tolist() == [2.]*5


def test_stability_requires_a_single_action_and_omissions_group_launches():
    outcomes = {k: dict(award=v) for k, v in (
        ("original", [False]*3), ("keep", [True, True, False]),
        ("early", [True, False, True]), ("late", [True]*3))}
    row = dict(index=[1, 0, 1], launch=1, outcomes=outcomes, low=True, choices={"crop": "early"})
    rows = [row, row, dict(row, launch=2)]
    assert authority(rows, True)["keep_or_early"] == 0
    assert authority(rows, True)["late_only"] == 3
    assert summary(rows, "crop")["net_without_best"] == 1


def test_archived_score():
    result = report()
    assert result == read(ROOT / "results.json")
    assert not result["passed"]
    assert result["B"]["scores"]["crop"]["legal"] == 18
    assert result["B"]["scores"]["early"]["legal"] == 18
    assert result["combined"]["stable_ceiling"]["early_only_save"] == 0
