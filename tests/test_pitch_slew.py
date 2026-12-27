"""CL1827 motor and replay checks. No simulator required."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import pitch_slew as motor, pitch_slew_analysis as review
from scripts.continual.cycle_reserve import powered

ROOT = review.ROOT
load = review.audit.load


def test_share_only_the_common_acceleration_change():
    v = np.array([0., 1., -1.])
    previous = np.array([1., -2., 1.])
    target = np.array([3., 1., -4.])
    z = 2*v-previous
    shared = motor.correct(target, v, previous, .2, True)
    axis = motor.correct(target, v, previous, .2, False)
    np.testing.assert_allclose(np.diff(shared), np.diff(target))
    np.testing.assert_allclose(shared.mean()-z.mean(), .8*(target-z).mean())
    np.testing.assert_allclose(axis-z, .8*(target-z))
    np.testing.assert_allclose(motor.correct(z, v, previous, .5, True), z)
    np.testing.assert_allclose(motor.correct(target, v, previous, 0., True), target)


def test_saturate_before_feedback():
    v = np.array([8., -8., 2.])
    previous = np.array([6., -6., 1.])
    raw = np.array([25., -25., -15.])
    capped = np.array([8., -8., -2.])
    for shared in (True, False):
        np.testing.assert_allclose(motor.correct(raw, v, previous, .2, shared),
                                   motor.correct(capped, v, previous, .2, shared))


def test_ramp_and_readout_are_causal_and_preserve_guards():
    f = [dict(obs=dict(now=j/30),
              effect=dict(n=1, ratio=.77, request=dict(time=.5+2/30, incoming=-9.81*p/60)),
              choice=dict(originalH=1.5-j, ratio=.77)) for j,p in enumerate([9]*4+[6, 7]*7)]
    x = np.zeros((len(f), 35))
    x[:, :2] = [4., 8.]
    fit = dict(taps=np.eye(3, 8), base=np.arange(15.))
    settings = (("ordinary", 0, 0), ("shared", 0., 0.), ("shared", .2, -.25), ("axis", .2, -.25))
    y, start, clock = motor.inputs(x, f, fit, settings)
    assert start == 2
    np.testing.assert_allclose(motor.profile(clock), np.minimum(1., np.arange(len(clock))/9))
    np.testing.assert_array_equal(y[0], x)
    np.testing.assert_array_equal(y[:, :, :2], np.broadcast_to(x[:, :2], y[:, :, :2].shape))
    np.testing.assert_allclose(y[2, start:, 10], motor.profile(clock)*.2)
    assert np.all(y[2, start:, 11] == 1.) and np.all(y[3, :, 11] == 0.)
    np.testing.assert_allclose(y[2, :, :11], y[3, :, :11])
    assert np.any(abs(y[1, :, 2]-y[2, :, 2]) > 1.e-4)
    for k in range(1, len(f)):
        prefix, _, _ = motor.inputs(x[:k], f[:k], fit, settings)
        np.testing.assert_allclose(prefix, y[:, :k], rtol=0., atol=1.e-10)
    f[2]["effect"]["request"]["incoming"] = -.7
    inactive, start, clock = motor.inputs(x, f, fit, settings)
    assert start is None and clock is None
    np.testing.assert_array_equal(inactive, np.broadcast_to(x, inactive.shape))
    x[0, 10] = .1
    with pytest.raises(ValueError, match="slots"):
        motor.inputs(x, f, fit, settings)


def test_reversal_frequency_ignores_subthreshold_steps_and_resets():
    wave = np.array([0., 1., .99, 0., 1., 1., 0.])
    x = np.stack([wave, -wave, wave*0], axis=1)
    result = review.frequency(review.rates(x))
    assert result["turns"] == [3, 3, 0] and result["common"] == 0
    assert result["hz"] == pytest.approx(5.)
    assert review.rates(x[:3])[1] == 0 and review.rates(x[2:])[1] == 2
    with pytest.raises(ValueError):
        review.rates(x[:, :2])


@pytest.fixture(scope="module")
def records():
    fit, diag = [json.loads((ROOT/f"{name}.json").read_bytes()) for name in ("fit", "diagnostics")]
    screen, play = [load(ROOT/f"{name}.json.gz") for name in ("screen", "play")]
    checked = [load(ROOT/f"check-{i}.json.gz") for i in review.INDICES]
    return fit, screen, play, diag, checked


def test_record_pins_and_no_reused_offers(records):
    fit, screen, play, diag, checks = records
    confirmed = {}
    for record in (fit, screen, play, diag, *checks):
        for path, digest in record["pins"].items():
            if path not in confirmed:
                confirmed[path] = sha256(Path(path).read_bytes()).hexdigest()
            assert digest == confirmed[path]
    assert len(screen["rows"]) == 224 and len(fit["rows"]) == 16
    prior = {r["seed"] for r in screen["rows"]+fit["rows"]}
    assert [r["row"]["seed"] for r in checks] == [182701+i for i in review.INDICES]
    assert all(item["row"]["seed"] not in prior for item in checks)


def test_pilot_choices_and_costs(records):
    fit = records[0]
    assert len(fit["grid"]) == 91
    v = fit["values"]
    for k, field in fit["best"].items():
        ids = [i for i,(kind,gain,_) in enumerate(fit["grid"]) if gain and k == kind]
        passed = [i for i in ids if all(v[key][i] >= v[key][0] for key in ("hits", "floor", "high"))
                  and all(abs(v[key][i]/v[key][0]-1) <= .05 for key in ("speed", "mspeed"))
                  and not fit["open_loss"][i]]
        assert len(ids) == 42 and len(passed) == field["passed"]
        cost = {i:v["jerk"][i]+v["mjerk"][i]+4*(v["rapid"][i]+v["mrapid"][i])+15*fit["lost"][i]
                for i in passed}
        assert field["index"] == min(cost, key=cost.get)
        assert fit["grid"][field["index"]] == field["setting"]
    assert fit["best"]["shared"]["setting"] == ["shared", .2, -.25]
    assert fit["best"]["axis"]["setting"] == ["axis", .125, -.5]


def test_screen_guard_and_displacements(records):
    screen = records[1]
    total = screen["panels"]["pooled"]["all"]
    assert total["phase"]["hits"] == 298 and total["ordinary"]["hits"] == 286
    assert total["shared"]["hits_vs"]["phase"] == dict(gained=6, lost=7, net=-1, omit=-2, lost_openings=0)
    for row in screen["rows"]:
        at = None if row["switch"] is None else row["onset"]+row["switch"]
        for role,s in row["slots"].items():
            if role != "frozen":
                assert s["issued"][:at] == row["slots"]["ordinary"]["issued"][:at]


def test_commands_clock_scores_stops_and_holds(records):
    _, _, _, diag, checked = records
    failures = []
    for i, item in zip(review.INDICES, checked, strict=True):
        row = item["row"]
        if i >= 24:
            raw, = load(ROOT/f"select-{i}.json.gz")
            assert raw["level"] is None
            assert not any(t["started"] or t.get("slew") for t in raw["trace"])
            continue
        for key,s in row["slots"].items():
            raw, = load(ROOT/f"{'prior' if key == 'ordinary' else key}-{i}.json.gz")
            contacts = [c for c in raw["contacts"][1:] if c["time"] < s["deadline"]]
            assert powered(contacts) == s["hits"] == s["phases"][6]
            assert powered(contacts, .05) == s["high"] == s["high_phases"][6]
            assert powered(contacts, speed=-np.inf) == s["rises"]
            assert min(s["phases"]) == s["floor"]
            tape = np.array(s["issued"])
            np.testing.assert_allclose([t["issued"] for t in raw["trace"][16:]], tape*review.audit.STEP)
            assert abs(np.diff(tape, axis=0)).max() <= 8 and abs(tape).max() <= 34
            if s["stop"] < len(tape) and s["onset"] is not None:
                last = abs(tape[s["stop"]-1]-tape[s["stop"]-2])
                assert last[1:4].max() <= 4
                if last.max() > 4:
                    failures.append([row["seed"], key])
            if s["clock"]:
                steps = np.diff(np.array(s["clock"])[:, 0])
                assert np.all((steps>=1/12-1.e-9) & (steps<=1/8+1.e-9))
            if key != "frozen" and s["first"] is not None:
                assert s["first"] >= s["onset"]+row["switch"]
    assert failures == [f[:2] for f in diag["strict_end_failures"]]


def test_joints_frequency_measured_and_paired_scores(records):
    _, _, play, diag, checked = records
    rows = [c["row"] for c in checked[:12]]
    assert [r["seed"] for r in rows] == [r["seed"] for r in diag["roster"]]
    for key, s in diag["totals"].items():
        assert s["hits"] == sum(r["slots"][key]["hits"] for r in rows)
        assert s["floor"] == sum(r["slots"][key]["floor"] for r in rows)
        q = diag["motion"]["matched"]["measured"]["roles"][key]
        counts = np.zeros(5, int)
        for r in rows:
            slot = r["slots"][key]
            start = slot["onset"]
            if start is not None:
                stop = min(x["stop"] for x in r["slots"].values())
                counts += review.rates(slot["measured"][start-1:stop+1])
        assert review.frequency(counts)["hz"] == pytest.approx(q["rates"]["hz"])
        assert sum(q["jerk"][:5]) == pytest.approx(q["jerk"][-1])
        assert s["hits"] == play["full"]["all"][key]["hits"]
        for ch in ("issued","measured"):
            assert play["matched"]["all"][key][ch]["pitch"] <= s["full"][ch]


def test_whole_cycles_ignore_partial_reversals():
    v = np.repeat([1., -1., 1., -1., 1., -1.], [3, 4, 5, 4, 6, 2])
    pitch = np.repeat(np.r_[0., np.cumsum(v)][:, None], 3, axis=1)
    assert review.periods(pitch) == [9, 10]
    assert review.periods(pitch[:10]) == []
    assert review.periods(pitch*.01) == []


def test_same_length_cycle_subset(records):
    from scripts.continual import pitch_slew_cycles
    stored = json.loads((ROOT/"cycles.json").read_bytes())
    rebuilt = pitch_slew_cycles.compare(records[3])
    assert rebuilt == {k:v for k,v in stored.items() if k != "cpu"}
    assert (rebuilt["common"], rebuilt["equal"], rebuilt["offers"]) == (12, 6, 5)
    assert all(row["same"] == (row["phase"]["length"] == row["shared"]["length"])
               for row in rebuilt["comparisons"])
