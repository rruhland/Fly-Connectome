"""Pure public readout, replay checks and negative-study integrity for CL1801."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import cycle_feedback as motor
from scripts.continual import cycle_feedback_clock as clock
from scripts.continual import cycle_feedback_period as period
from scripts.continual import cycle_reserve as independent


@pytest.fixture(scope="module")
def records():
    def load(stem):
        if stem == "fit":
            return json.loads((clock.ROOT/"fit.json").read_bytes())
        return json.loads(gzip.decompress((clock.ROOT/f"{stem}.json.gz").read_bytes()))
    return tuple(map(load, ("fit", "results", "period", "clock")))


def images(ratio=.78):
    def one(i, n, at, interval):
        req = dict(time=.5+at/30, incoming=-9.81*interval/60)
        return dict(obs=dict(now=i/30), effect=dict(request=req, n=n, ratio=ratio if n else None),
                    choice=dict(ratio=ratio, originalH=1.5-i))
    return [one(0, 0, 1, 7), one(1, 1, 3, 8), one(2, 1, 3.5, 9), one(3, 1, 3, 9),
            one(4, 2, 10, 6), one(5, 2, 11, 7)]


def test_public_onset_and_prefix():
    frames = images()
    a, cues = motor.phase(frames)
    b, _ = motor.phase(frames, renew=False)
    assert cues == {1: 3}
    assert not a[:2].any() and a[2:, 0].all() and not motor.phase(images(.71))[0].any()
    assert not np.allclose(a, b)
    assert period.opportunity(frames, a) == pytest.approx(9.)
    for n in range(1, len(frames)):
        p, _ = motor.phase(frames[:n])
        np.testing.assert_array_equal(a[:n], p)
        for mode in clock.ROLES[2:]:
            x = clock.alternative(frames, a, mode)
            np.testing.assert_array_equal(clock.alternative(frames[:n], p, mode), x[:n])
            np.testing.assert_array_equal(x[:3], a[:3])
    for t in frames:
        t["effect"]["request"] = None
    missing, _ = motor.phase(frames)
    assert not missing.any() and period.opportunity(frames, missing) is None


def test_shortest_correction_across_turn_and_capped_period():
    frames = images()
    # The new estimate is 1.2 cycles later, not a request to jump back a whole cycle.
    frames[3]["effect"]["request"] = dict(time=.5+(3.5+1.2*9)/30, incoming=-9.81*9/60)
    a, _ = motor.phase(frames)
    y = clock.alternative(frames, a, "filter_constant")
    actual = np.arctan2(y[3, 2], y[3, 1])/(2*np.pi)
    assert actual == pytest.approx(-.5/9-.25*.2)
    frames[3]["effect"]["request"]["incoming"] = -5.
    a, _ = motor.phase(frames)
    np.testing.assert_allclose(a[3, 5:7], a[3, 1:3])


def test_rate_slots_and_guard_unchanged():
    x = np.arange(6*35).reshape(6, 35).astype(float)
    w = np.arange(2*3*14).reshape(2, 3, 14).astype(float)
    a = motor.rates(x, motor.phase(images())[0], w)
    for i in range(2):
        np.testing.assert_array_equal(a[i, :, :2], x[:, :2])
        np.testing.assert_array_equal(a[i, :2], x[:2])
        for k, index in enumerate([4, 5, 7, 8], 10):
            np.testing.assert_array_equal(a[i, 2, index::11], w[i, :, k])
        assert not a[i, 2:, 6::11].any() and not a[i, 2:, 9::11].any()


def test_period_gate_preserves_separate_frozen_reference():
    row = dict(slots=[dict(role=str(i), first=20, number=i) for i in range(6)])
    previous = period.gate(row, 7.999)
    assert [s["number"] for s in previous["slots"]] == [0, 0, 0, 0, 4, 4]
    assert previous["slots"][5]["first"] is None
    assert period.gate(row, 8.)["slots"] == row["slots"]


def test_all_source_pins_and_panels(records):
    fit, primary, archive, clocks = records
    for d in records:
        assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in d["pins"].items())
    assert len(fit["cases"]) == 80 and sum(c["enabled"] for c in fit["cases"]) == 52
    assert len(primary["holds"]) == 4 and len(archive["rows"]) == 160
    for key, panel in clocks["panels"].items():
        expected = archive["gated"] if key == "1755" else archive["earlier"][key]
        for kind in ("ordinary", "phase"):
            assert panel["stats"]["all"][kind] == expected["all"][kind]
        assert all(a["hits"] == b["hits"] for a, b in
                   zip([panel["stats"]["weak"]["ordinary"]]*6, panel["stats"]["weak"].values(), strict=True))


def test_independent_joint_trajectory_and_prefix(records):
    _, primary, _, _ = records
    rows = primary["panels"]["1787"]["rows"]
    for (entry, _), r in zip(independent.panel(1787, set()), rows, strict=True):
        p = np.array(entry["film"]["params"])
        tape = np.array(entry["film"]["tape"])
        for i, s in enumerate(r["slots"]):
            tape[:, 1:4] = s["pitch"]
            q = independent.measured(p, tape)
            np.testing.assert_allclose(q, s["measured"], atol=1.e-8, rtol=0.)
            anchor = r["slots"][4 if i >= 4 else 0]
            assert s["pitch"][:r["at"]] == anchor["pitch"][:r["at"]]
            assert len(s["phases"]) == 13 and s["floor"] == min(s["phases"])
            assert motor.heights(np.array(s["contacts"]), r["deadline"]) == s["heights"]


def test_displaced_repeats_and_longest_run(records):
    _, primary, archive, clocks = records
    for p in primary["panels"].values():
        s = p["stats"]["all"]["phase"]
        assert s["vs_original"]["lost"] == s["vs_original"]["gained"] == 4
        assert s["vs_original"]["lost_openings"] == 0
        assert s["depth"][-2:] == [2, 0]
    example, = [r for r in archive["rows"] if r["seed"] == 174902]
    assert [s["hits"] for s in example["slots"]] == [3, 5, 2, 3, 2, 5]
    assert example["slots"][1]["strong"] == 4
    assert example["slots"][1]["motion"]["measured"]["rapid"] == 0
    stats = clocks["panels"]["1755"]["stats"]["all"]
    assert all(stats[k]["floor"] < stats["ordinary"]["floor"] for k in clock.ROLES[1:])


def test_lost_repeats_and_paired_impact_measurements(records):
    from collections import Counter
    _, primary, archive, clocks = records

    def losses(rows):
        result = Counter()
        for r in rows:
            a, b = r["slots"][:2]
            if b["hits"] < a["hits"]:
                v, rise, _, t, _ = b["contacts"][1+b["hits"]]
                if not t or t >= r["deadline"]:
                    result["missing"] += 1
                elif v <= .05 and rise >= .045:
                    result["speed"] += 1
                elif rise < .045 and v > .05:
                    result["rise"] += 1
                else:
                    result["other"] += 1
        return result

    assert losses(primary["panels"]["1770"]["rows"]) == {"speed": 3, "rise": 1}
    assert losses(primary["panels"]["1787"]["rows"]) == {"rise": 4}
    gated = [period.gate(r, r["opportunity"]) for r in archive["rows"]]
    assert losses(gated) == {"speed": 6, "missing": 2}
    check = clock.paired_drift(gated)
    assert check["paired"] == 49
    np.testing.assert_allclose(check["drift"], clocks["panels"]["1755"]["gated_drift"]["drift"])


def test_figure_matches_results():
    from scripts.continual.cycle_feedback_plot import plot
    assert plot() == (clock.ROOT/"motion.svg").read_text()


def test_reissue_active_writes_from_public_history(records):
    fit, primary, _, _ = records
    rows = primary["panels"]["1787"]["rows"]
    checked = 0
    for (_, raw), r in zip(independent.panel(1787, set()), rows, strict=True):
        ticks = raw["trace"][16:]
        frames = ticks[r["onset"]:r["stop"]]
        phase, _ = motor.phase(frames)
        np.testing.assert_array_equal(phase, r["phase"])
        last = -np.inf
        for j, t in enumerate(ticks):
            for sample in t["obs"]["samples"]:
                if sample is not None:
                    last = sample["t"]
            if j < r["at"] or j >= r["stop"]:
                continue
            age = t["obs"]["now"]+.5-last
            assert -1.e-8 <= age <= .12000001
            cap = 4 if age > .12-1/30 else 8
            accel = t["rateReadout"]["limit"]
            for i in (1, 2, 3, 5):
                s = r["slots"][i]
                weights = np.array(fit["fits"]["score" if i == 3 else "recovery"]["weights"])
                encoded = motor.phase(frames[:j-r["onset"]+1], renew=i != 2)[0][-1]
                pitch = np.asarray(s["pitch"])
                origin = pitch[0]
                previous = pitch[j-1]-origin
                rate = np.diff(pitch[j-2:j], axis=0)[0]
                q = np.floor(np.asarray(s["measured"][j-1:j+1])/motor.STEP+.5)
                z = np.clip((np.asarray(s["body"][j])-.45)/.32, -1.5, 1.5)
                requested = weights[:, :7] @ encoded + z*(weights[:, 7:10] @ encoded[:3])
                requested += weights[:, 10]*previous/24 + weights[:, 11]*rate/8
                requested += weights[:, 12]*np.clip((pitch[j-1]-q[1])/16, -2, 2)
                requested += weights[:, 13]*(q[1]-q[0])/8
                target = np.floor(requested+.32*rate-.10*previous+.5)
                lo = 34+previous+np.minimum(0, origin)
                hi = 34-previous-np.maximum(0, origin)
                down = np.minimum(np.minimum(lo, (lo+4)//2), np.minimum(cap, accel-rate))
                up = np.minimum(np.minimum(hi, (hi+4)//2), np.minimum(cap, accel+rate))
                np.testing.assert_array_equal(pitch[j]-pitch[j-1], np.clip(target, -down, up))
                checked += 1
    assert checked == 1332
