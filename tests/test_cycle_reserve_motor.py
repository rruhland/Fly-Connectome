"""CL1818 independent public checks. No simulation or hardware imports."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pytest

from scripts.continual import cycle_reserve_analysis as analysis
from scripts.continual import cycle_reserve_motor as motor
from scripts.continual.cycle_reserve import powered


def frames():
    periods = [9, 9, 9, 6, 6, 6, 12, 6, 12, 7, 9]
    return [dict(obs=dict(now=j/30, shaft=dict(y=-.018, vy=-.108)),
                 effect=dict(n=1, ratio=.77, request=dict(time=.5+(1 if j<5 else 10)/30,
                             incoming=-9.81*p/60)),
                 choice=dict(originalH=.5-j, ratio=.77)) for j, p in enumerate(periods)]


def test_track_is_causal_and_advances_in_bounds():
    f = frames()
    j, orig = motor.rate.clock(f)
    assert j == 1
    clock, signal = motor.track(f, j)
    np.testing.assert_allclose(clock[:, 1:], orig[:, 1:])
    delta = np.diff(clock[:, 0])
    assert np.all((delta >= 1/12-1.e-10) & (delta <= 1/8+1.e-10))
    assert np.any(abs(clock[:, 0]-orig[:, 0]) > .001)
    for stop in range(j+1, len(f)+1):
        c, s = motor.track(f[:stop], j)
        np.testing.assert_array_equal(c, clock[:stop-j])
        np.testing.assert_array_equal(s, signal[:stop-j])


def test_missing_velocity_and_controls():
    f = frames()
    f[2]["obs"]["shaft"] = None
    j, _ = motor.rate.clock(f)
    _, s = motor.track(f, j)
    assert s[0] == pytest.approx((.018+.108*9/30)/.060/3)
    assert s[1] == pytest.approx(2*s[0]/3)
    np.testing.assert_allclose(motor.track(f, j, "reverse")[1], -s)
    np.testing.assert_allclose(motor.track(f, j, "zero")[1], 0.)
    np.testing.assert_allclose(motor.track(f, j, "constant")[1], .5*(1-(2/3)**np.arange(1,len(s)+1)))
    with pytest.raises(ValueError):
        motor.track(f, j, "unseen")


def test_inactive_guard_and_unexpected_cadence():
    f = frames()
    f[1]["effect"]["request"]["incoming"] = -.75
    j, _ = motor.rate.clock(f)
    assert j is None
    assert motor.track(f, None)[0].shape == (0, 3)
    f = frames()
    f[4]["obs"]["now"] += .02
    with pytest.raises(ValueError, match="30 Hz"):
        motor.track(f, 1)


def test_controls_preserve_limits_and_apply_shared_bias():
    f = frames()
    x = np.arange(len(f)*35.).reshape(-1, 35)
    clock, steer = motor.track(f, 1)
    design = motor.rate.design(clock, np.eye(3, 8))
    w = np.zeros((2, 16))
    w[:, -1] = [.25, .75]
    u = motor.controls(x, 1, design, steer, w)
    for row, weight in zip(u, w[:, -1], strict=True):
        np.testing.assert_array_equal(row[0], x[0])
        np.testing.assert_array_equal(row[:, :2], x[:, :2])
        for k in (2, 13, 24):
            np.testing.assert_array_equal(row[1:, k], steer*weight)


def test_first_common_power_excludes_coincident_write():
    d = dict(hits=1, contacts=[[0., 0., 0., 0.], [.1, .06, .07, 1/30]])
    a, b = dict(d, issued=[[0]]), dict(d, issued=[[1]])
    assert analysis.paired_lift(a, b) == dict(changed=True, at=0)
    assert analysis.paired_lift(a, a) == dict(changed=False)


@pytest.fixture(scope="module")
def records():
    fit, stats = (json.loads((analysis.ROOT/name).read_bytes()) for name in ("fit.json", "diagnostics.json"))
    screen, play, govern = [analysis.load(analysis.ROOT/f"{name}.json.gz") for name in ("screen", "play", "governed")]
    return fit, screen, play, govern, stats


def test_source_pins_and_practice_exposure(records):
    for record in records:
        for path, expected in record["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == expected
    fit, screen, play, govern, stats = records
    assert len(fit["records"]) == 80 and sum(r["switch"] is not None for r in fit["records"]) == 47
    assert len(fit["log"]) == 36 and .15 <= fit["weights"][-1] <= 3.
    seen = {r["seed"] for r in fit["records"]+screen["rows"]}
    assert len(screen["rows"]) == 224 and len(play["rows"]) == 20 and len(govern["rows"]) == 16
    assert all(r["seed"] not in seen and r["offer"] == 0 for r in play["rows"][:16])
    assert [r["seed"] for r in stats["roster"]] == list(range(181801, 181817))


def test_film_controls_displacement_and_gating(records):
    _, screen, _, _, stats = records
    total = screen["panels"]["pooled"]["all"]
    assert total["ordinary"]["hits"] == 286 and total["average"]["hits"] == 298
    assert total["active"]["hits_vs"]["ordinary"] == dict(lost=12, gained=22, net=10, omit=8, lost_openings=0)
    assert [total[k]["issued"]["pitch"] for k in ("ordinary", "average", "governed", "active")] == [142,327,81,80]
    assert stats["screen"]["active"]["zero"]["net"] == 0
    for r in screen["rows"]:
        baseline = r["slots"]["ordinary"]
        cutoff = r["onset"]+r["switch"] if r["switch"] is not None else None
        for name, slot in r["slots"].items():
            if name != "frozen":
                assert slot["issued"][:cutoff] == baseline["issued"][:cutoff]


def test_all_new_commands_scores_and_holds(records):
    _, _, play, gov, _ = records
    for i, r in enumerate(play["rows"][:16]):
        for name, slot in r["slots"].items():
            role = "prior" if name == "ordinary" else name
            raw, = analysis.load(analysis.ROOT/f"{role}-{i}.json.gz")
            contacts = [c for c in raw["contacts"][1:] if c["time"] < slot["deadline"]]
            assert powered(contacts) == slot["hits"]
            assert powered(contacts, .05) == slot["high"]
            assert powered(contacts, speed=-np.inf) == slot["rises"]
            assert slot["floor"] == min(slot["phases"]) and slot["high"] == slot["high_phases"][6]
            np.testing.assert_allclose([t["issued"] for t in raw["trace"][16:]],
                                       np.array(slot["issued"])*analysis.STEP)
            if slot["clock"] and name != "average":
                advance = np.diff(np.array(slot["clock"])[:, 0])
                assert np.all((advance <= 1/8+1.e-9) & (advance >= 1/12-1.e-9))
        item = gov["rows"][i]
        original = r["slots"]["average"]
        assert item["seed"] == r["seed"]
        if item["changed"]:
            raw, = analysis.load(analysis.ROOT/f"governed-{i}.json.gz")
            assert item["first"] == analysis.first_write(item["slot"], original)
            contacts = [c for c in raw["contacts"][1:] if c["time"] < item["slot"]["deadline"]]
            assert powered(contacts) == item["slot"]["hits"]
        else:
            assert "slot" not in item and item["first"] is None
    for i in range(24, 28):
        raw, = analysis.load(analysis.ROOT/f"select-{i}.json.gz")
        assert raw["level"] is None
        assert not any(t["started"] or t.get("reserve") for t in raw["trace"])


def test_first_write_movement_and_totals(records):
    _, _, play, gov, stats = records
    rows = play["rows"][:16]
    for r, g in zip(rows, gov["rows"], strict=True):
        s = r["slots"]
        row = dict(r, slots=dict(s, governed=g.get("slot", s["average"])))
        actual = analysis.summarize([row])
        assert all(v["hits"] == stats["roster"][r["seed"]-181801]["scores"][k] for k,v in actual.items())
    for key in ("active", "zero", "reverse", "constant", "frozen", "ordinary", "average"):
        assert sum(r["slots"][key]["hits"] for r in rows) == stats["play"]["totals"][key]["hits"]
        assert stats["matched"][key]["issued"]["pitch"] <= play["full"]["all"][key]["issued"]["pitch"]


def test_legacy_terminal_check_is_recorded(records):
    _, _, play, _, _ = records
    missed = []
    for row in play["rows"][:16]:
        for role, slot in row["slots"].items():
            t = slot["stop"]
            if t is None or t == len(slot["issued"]) or slot["onset"] is None:
                continue
            move = abs(np.diff(np.array(slot["issued"])[t-2:t], axis=0))
            assert move.max() <= 8 and move[:, 1:4].max() <= 4
            if move.max() > 4:
                missed.append((row["seed"], role))
    assert (181808, "average") in missed
    assert len(missed) == len(play["strict_end_failures"])


def test_adapter_uses_past_lesson_before_next_frame(records):
    stats = records[-1]
    assert any(x["count"] > 0 for x in stats["adapter"])
    for rec in stats["adapter"]:
        trace, = analysis.load(analysis.ROOT/f"active-{rec['seed']-181801}.json.gz")
        tr = [r for r in trace["trace"] if r.get("reserve")]
        assert len(tr) == rec["n"]
        prev = 0.
        for r, c, s in zip(tr, rec["coefficient"], rec["adapted"], strict=True):
            assert c == r["steering"]["coefficient"]
            view = r["obs"].get("shaft")
            error = 0.
            if view:
                dt = r["effect"]["request"]["time"]-.5-r["obs"]["now"]
                lead = max(0., dt)+r["discovery"]["period"]/30
                error = -(view["y"]+lead*(view["vy"]+c*view["y"]))/.060
            prev += (np.clip(error, -1., 1.)-prev)/3
            assert s == pytest.approx(prev, abs=1.e-9)


def test_rate_limits_and_expiring_observation():
    raw = np.array([20., -20., 20.])
    u = np.array([0., 0., 31.])
    v = np.array([4., -4., 0.])
    origin = np.zeros(3)
    np.testing.assert_array_equal(analysis.replay_rate(raw, u, v, origin, .020), [8, -8, 34])
    np.testing.assert_array_equal(analysis.replay_rate(raw, u, v, origin, .100), [4, -4, 34])


def test_recovery_does_not_rewrite_the_streak():
    c = [[0, 0, 0, .1], [.04, .08, .01, .3], [.12, .1, .03, .5], [.13, .07, .04, .7],
         [.2, .09, .04, .9]]
    slot = dict(contacts=c, hits=0, deadline=.8)
    result = analysis.after_failure([dict(seed=0, offer=0, slots=dict(active=slot))])["active"]
    assert result["powers"] == result["longest"] == 2
    assert slot["hits"] == 0
