"""Desk 65 conditional observer checks without hardware or a physics engine."""
from copy import deepcopy
import gzip
import json

import pytest

from scripts.continual import desk_evidence as study
from scripts.continual import desk_evidence_separation as separation


def optical(stamp, read, size="1", x="1", gap="5"):
    return dict(ball_radius_ratio=size, frame_ms=str(stamp), read_ms=str(read),
                dx_r=x, gap_r=gap, point="1", retained="0")


def test_actual_blanks_are_distinct_from_apparent_size_and_timing():
    rows = [optical(-60, -30, gap="8"), optical(-30, 0, "1.5", gap="7"),
            optical(0, 9, ""), optical(32, 40, ""), optical(80, 95, "1.46"),
            optical(128, 150, "1.6")]
    report = study.public_marks(rows)
    assert report["early"] == 4
    assert report["missing"] == 2
    assert [r["eligible"] for r in report["challenges"]] == [False, True]
    assert [r["eligible"] for r in report["blanks"]] == [True, False]
    assert [r["gate"] for r in report["blanks"]] == ["forecast", "forecast"]


def test_a_missing_face_does_not_make_a_missing_ball_or_a_descent():
    rows = [optical(-45, -30), optical(-15, 0, x="", gap=""), optical(15, 30, "")]
    report = study.public_marks(rows)
    assert report["missing"] == 1
    assert report["blanks"][0]["gate"] == "unknown"
    assert study.blank_gate([(.0, None), (.09, None)], .1) == "spacing"
    assert study.blank_gate([(.0, [1, 2]), (.03, [1, 1])], .05) == "no_descent"


def candidate(genuine, near, accurate=True):
    return dict(errors=dict(genuine=genuine, near=near, empty=None), accurate=accurate)


def test_exact_bound_uses_absolute_distance_and_strict_exclusion():
    assert separation.possible([candidate(-1.2, 1.3)])
    assert not separation.possible([candidate(-1.2, 1.2)])
    assert not separation.possible([candidate(-.76, .75)])
    assert not separation.possible([candidate(None, None)])
    assert not separation.possible([candidate(0., None, False)])
    assert separation.fixed(candidate(-.75, None))
    assert not separation.fixed(candidate(.1, -.75))


def test_a_common_bound_is_stronger_than_each_individual_bound():
    first, second = candidate(.1, .4), candidate(-.5, 1.)
    assert all(separation.possible([x]) for x in (first, second))
    assert not separation.possible([first, second])


@pytest.fixture(scope="module")
def records():
    return json.loads(gzip.decompress(study.FILM.read_bytes())), json.loads(study.REPORT.read_bytes())


def test_groups_and_scores_match_the_archive(records):
    film, data = records
    study.verify_lock()
    assert study.evaluate(film, data["public"]) == data
    assert data["public"]["absent_early"] == 0
    assert data["public"]["eligible"] == 12
    assert not data["passed"]
    assert not data["appearance_credit"]


def test_later_labels_and_memory_cannot_help_earlier_exposures(records):
    film, data = records
    streams = deepcopy(film["streams"]["fast"]["original"])
    def score():
        return study.score_stream(streams, data["public"], "exclude", "retrieve")["rows"]
    prior = score()
    streams[1]["post"]["exclude"]["bank"] = [[100.]]*5
    streams[2]["trials"][0]["truth"] = [-100., -100.]
    changed = score()
    assert prior[:4] == changed[:4]
    assert prior[4]["status"] == "correct"
    assert changed[4]["status"] == "wrong"
    streams.reverse()
    with pytest.raises(ValueError, match="chronology"):
        score()


def test_earlier_challenges_affect_only_later_forecasts(records):
    film, data = records
    for scenes in film["streams"].values():
        for stream in scenes.values():
            for d in stream:
                if d["trials"]:
                    first = d["trials"][0]
                    assert first["exclude"] == first["previous_centers"]
    for scenes in data["views"].values():
        for stats in scenes.values():
            assert stats["keep_centers"]["displaced"] == [[53, 101.1]]
            assert stats["keep_centers"]["gains"] == []
            assert stats["profiles"]["exclude"]["retrieve"]["all"]["within_radius"] == 12


def test_memory_has_real_cost_on_the_shaded_reconstruction(records):
    _, data = records
    panel = data["views"]["moved"]["shaded"]["profiles"]["exclude"]
    yes = panel["retrieve"]["all"]
    assert (yes["correct"], yes["impostors"], yes["kinds"]["near"]) == (9, 5, 5)
    assert (panel["reset"]["all"]["correct"], panel["reset"]["all"]["impostors"]) == (8, 3)
    assert panel["retrieve"]["versus"]["reset"]["new_errors"] == [[52, 53.04, "near"],
                                                                   [52, 85.12, "near"]]
    assert panel["retrieve"]["rows"] == panel["recent"]["rows"]


def test_separation_rechecks_primary_decision():
    assert separation.report() == json.loads(separation.REPORT.read_bytes())


def test_reconstruction_never_reproduces_the_recorded_enlargement(records):
    film, data = records
    events = [r for d in data["public"]["groups"].values() for r in d["challenges"]]
    assert all(x["ratio"] > 1.45 and x["point"] and not x["retained"] for x in events)
    for scenes in film["streams"].values():
        for name, series in scenes.items():
            slots = [x["exclude"] for d in series for x in d["trials"]]
            marks = [v["raw"][2]/v["prior"]["key"][-1] for v in slots if v["raw"]]
            assert len(slots) == 12 and len(marks) == (12 if name == "original" else 11)
            assert all(0 < ratio < 1. for ratio in marks)


def test_constant_response_cannot_cover_original_and_changed_camera_together():
    panel = json.loads(separation.REPORT.read_bytes())["views"]
    for scenes in panel.values():
        assert scenes["original"]["all"]["common"] == [1.]
        assert all(1. not in scenes[k]["all"]["common"] for k in ("gamma", "shaded"))
        assert all(v["curves"][3]["fixed"] for k in ("gamma", "shaded") for v in scenes[k]["rows"])
    case = panel["moved"]["shaded"]
    reversed_pairs = []
    for row in case["rows"]:
        result = row["curves"][row["selected"]]
        g, n = (result["errors"][k] for k in ("genuine", "near"))
        if n is not None and abs(n) <= .75 < abs(g):
            assert not result["possible"]
            reversed_pairs.append(row["id"])
    assert reversed_pairs == [51, 52, 54]
