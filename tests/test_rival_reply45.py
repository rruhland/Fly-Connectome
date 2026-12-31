"""CL2045 direct movement, paired eligibility and recorded response checks."""
import json
import numpy as np
import pytest

from scripts.continual import rival_reply45 as motion, rival_reply45_bank as bank
from scripts.continual import rival_reply45_score as score, rival_reply45_reissue as proof

F = np.array([.2, 1.28, .55, 0., -3., .3])
STEP = np.full(5, .08666666666666667)
LIMITS = np.stack([STEP, -np.ones(5), np.ones(5)])


def test_compact_release_and_antisymmetric_delays():
    z = motion.probes()
    assert z.shape == (209, 10)
    u = motion.rates(F, z, STEP)
    assert u.shape == (209, 46, 5)
    np.testing.assert_allclose(u[:, :15], 0.)
    np.testing.assert_allclose(u[:, 42:], 0.)
    np.testing.assert_allclose(u.sum(1), 0., atol=1.e-14)
    np.testing.assert_allclose(u[1:53], -u[53:105])
    np.testing.assert_allclose(u[105:157], -u[157:])
    mirror = F.copy()
    mirror[0] *= -1
    np.testing.assert_allclose(motion.rates(mirror, z, STEP), u*[-1., 1., 1., 1., -1.])


def test_virtual_reference_and_actuator_limits():
    pulse = motion.Pulse(F, np.ones(10), np.zeros(5), LIMITS)
    original = np.zeros(5)
    for k in range(46):
        requested = np.full(5, .8 if k < 25 else -.8)
        reference = pulse.issue(requested)
        assert abs(reference).max() <= .8
        original = np.clip(original+STEP*requested, -1., 1.)
        np.testing.assert_array_equal(original, pulse.reference)
    with pytest.raises(ValueError):
        motion.Pulse(F, np.full(10, np.nan), np.zeros(5), LIMITS)


def item(credit=2, fallback=0, width=.3, stopped=False):
    return dict(credit=credit, current=int(credit >= 1), successor=int(credit == 2),
                reply=int(credit > 0), hit1=1, hit2=int(credit > 0), fallback=fallback, stopped=stopped,
                width=width, spin=15., speed=5., length=-1., delay=20, lateral_speed=.4,
                forward=3., rise=3., lateral=.3, land=.21, depth=.58, lower=False, ahead=True, family="test",
                request=[.1, -1., .8, 3.], receive=[.2, 1., .5], cad_steps=500, active=100, nearest=.001)


def pairs(values):
    return [dict(index=[i, 0, 1], actions=dict(stock=item(1), change=x)) for i, x in enumerate(values)]


def test_failures_and_pressure_reduction_are_charged():
    matched = score.compare(pairs([item(), item()]), "change")
    assert matched["eligible"] and matched["after_best"] == [0, 1, 1]
    assert matched["attribution"]["same_requested"]["gain"] == 2
    for adverse in (item(credit=0), item(fallback=1), item(stopped=True)):
        assert not score.compare(pairs([item(), adverse]), "change")["eligible"]
    assert not score.compare(pairs([item(width=.05), item(width=.09)]), "change")["pressure_ok"]


def test_omission_is_by_game_and_ties_prefer_original():
    group = pairs([item(), item()])
    group[1]["index"][0] = 0
    assert score.compare(group, "change")["after_best"] == [0, 0, 0]
    equal = pairs([item(1), item(1)])
    model = {"actions": {k: dict(id=i, won=1, stable=int(k == "change"), slip=0)
                          for i, k in enumerate(["stock", "change"])}}
    assert score.choose({k: score.compare(equal, k) for k in model["actions"]}, model) == "stock"


def test_movement_screen_and_null_action():
    saved = score.checked(bank.BANK, set())
    with np.load(bank.PRACTICE) as arrays:
        measured = bank.examine(arrays)
        chosen = bank.choose(arrays)
        np.testing.assert_array_equal(arrays["z"], motion.probes())
        assert len(arrays["key"]) == 24
    assert chosen == {k: saved[k] for k in chosen}
    for candidate in chosen["actions"].values():
        assert candidate["won"] >= measured["won"][0]
        assert not candidate["displaced"]
        assert candidate["slip"] <= 2
        assert candidate["jerk"] <= 1.05


def test_no_reaction_history_in_bank_or_transfer_before_lock():
    acquired = score.checked(bank.BANK, set())
    assert not any("cl2045_rival_reply/earlier-" in k for k in acquired["pins"])
    dev = score.checked(score.DEVELOPMENT, set())
    if not dev["eligible_for_next"]:
        assert not score.LOCK.exists() and not list(bank.ROOT.glob("next-*.json.gz"))
    else:
        frozen = score.checked(score.LOCK, set())
        assert frozen["actions"] == ["stock", dev["immediate"], dev["selected"]]
        assert not any("cl2045_rival_reply/next-" in k for k in frozen["pins"])


def test_all_commands_from_observations():
    report = json.loads(score.REPORT.read_bytes())
    for panel, result in report["panels"].items():
        audit = proof.verify(panel)
        assert audit["commands"] == result["commands"] and audit["approaches"] == result["approaches"]


def test_all_scores_and_guard_logs():
    saved = score.checked(score.REPORT, set())
    repeated = score.report(True)
    for item in (saved, repeated):
        item.pop("cpu")
    assert saved == repeated
    for series in saved["panels"].values():
        for row in series["rows"]:
            assert row["branch"] in motion.HIGH
            for record in row["actions"].values():
                assert record["cad_steps"] <= 8*record["active"]
                assert record["cad_steps"] > 8*(record["active"]-1)
                assert record["credit"] == record["current"]+record["successor"]
