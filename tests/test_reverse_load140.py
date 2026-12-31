"""Coverage diagnostics for CL2140. No connection to a live player."""
import json
import random

import numpy as np
import pytest

from scripts.continual import reverse_load140 as audit
from scripts.continual.reverse_load140_budget import Budget


def test_recovery_includes_active_value_and_individual_axis_minima():
    rows = [(0., (-18, 0, -7)), (.20, (-5, -10, 1)), (.23, (-5, -10, 1)),
            (.299, (1, 8, -6)), (.35, (3, 10, -5))]
    assert list(audit.recovery(rows)) == [
        (0., [0, 0, 0]), (.20, [13, 0, 8]), (.23, [13, 0, 8]),
        (.299, [19, 18, 1]), (.35, [8, 20, 1])]


def test_shifted_clock_keeps_boundary():
    for t in (0., .2, .333):
        rows = [(t, (-8,)*3), (t+.02, (0,)*3), (t+.121, (8,)*3), (t+.122, (8,)*3)]
        out = [u for _, u in audit.recovery(rows)]
        assert out[-2:] == [[16]*3, [8]*3]


def test_physical_reference():
    reported = audit.desk()
    assert reported["early"] == [18, 26, 28]
    assert reported["later"] == [16, 28, 22]
    assert reported["rows"] == 413
    assert sum(map(len, reported["later_excess_ms"].values())) == 1


def test_reject_invalid_receipts():
    for end in ((1., [0]*3), (2., [1, 0]), (2., [0., 3.1, 0.]), (float("nan"), [0]*3)):
        with pytest.raises(ValueError):
            list(audit.recovery([(1., (0,)*3), end]))
    b = Budget([18, 28, 28], 6)
    b.record(.050, (9, 3, 0))
    with pytest.raises(ValueError):
        b.project(.04, (3, 6, 7))
    with pytest.raises(ValueError):
        b.record(.060, (35, 0, 0))


@pytest.mark.parametrize("step", [4, 6, 8])
def test_consecutive_active_bounds(step):
    rng = random.Random(2140+step)
    limits = (18, 28, 28)
    b = Budget(limits, step)
    ref = (0,)*3
    rate = (0,)*3
    now = .3
    history = []
    changed = 0
    for _ in range(600):
        raw = []
        for r, q in zip(rate, ref, strict=True):
            lo = max(-step*2, r-step, -34-q, -((34+q+step)//2))
            hi = min(step*2, r+step, 34-q, (34-q+step)//2)
            raw.append(rng.choice((lo, hi, hi, rng.randint(lo, hi))))
        choice = b.project(now, raw)
        changed += int(choice != tuple(raw))
        assert max(abs(x-y) for x, y in zip(choice, rate, strict=True)) <= step
        ref = tuple(q+x for q, x in zip(ref, choice, strict=True))
        rate = choice
        ack = now + rng.uniform(.003, .012)
        history.append((ack, ref))
        b.record(ack, ref)
        now += rng.uniform(.018, .052)
    assert changed > 0
    assert all(not audit.outside(v, limits) for _, v in audit.recovery(history))


def test_identical_laws_on_recorded_motion_and_split_at_larger_demand():
    from scripts.continual import reverse_load140_field as stress
    result = stress.observed()
    assert [len(result[k]) for k in ("early", "later")] == [10, 8]
    law = stress.base.bodies()["coupled"]
    # Simulated negative and positive references only.
    x = np.array([[1, .005, .25, -22, -22, -22], [0, .005, .08, 20, 20, 20]])
    paths = [stress.replay(name, law, x) for name in stress.SIGNS]
    for p in paths[1:]:
        np.testing.assert_array_equal(paths[0][0], p[0])
        assert np.max(abs(paths[0][1]-p[1])) > .05


def test_score_and_exposure():
    pilot = json.loads((audit.ROOT/"pilot.json").read_bytes())
    assert pilot["groups"]["ordinary_12"]["powered"][1] == [14, 15]
    assert pilot["groups"]["higher_16"]["powered"][1] == [38, 38]
    result = json.loads((audit.ROOT/"summary.json").read_bytes())
    assert result["checks"]["offers"] == 3072
    assert result["checks"]["dense_replays"] == 4608
    for groups in result["data"].values():
        for name in ("base", "more", "less", "bounded"):
            assert groups[name]["carry"]["first_counts"] == groups[name]["reset"]["first_counts"]
            assert all(entry["first"] == 0 for entry in groups[name]["learn"]["earned"])
        assert all(x <= y for x, y in zip(groups["agreement"]["carry"]["all"],
                                         groups["base"]["carry"]["all"]["count"][:4] +
                                         groups["base"]["carry"]["all"]["count"][-1:], strict=True))


def test_interruptions_and_last_acknowledgments():
    import gzip

    results = json.loads((audit.ROOT/"interrupts.json").read_text())["data"]
    with gzip.open(audit.ROOT/"interrupts.json.gz") as src:
        history = json.load(src)["cases"]
    assert len(history) == 384 and sum(map(len, history.values())) == 9157
    assert all(results[f"{h}_16"]["better"] == 64 for h in audit.HEIGHTS)
    for i in (6, 7):
        with gzip.open(audit.ROOT/f"bounded-higher-{i}.json.gz") as src:
            row, = [r for r in json.load(src) if (r["j"], r["rate"], r["mode"]) == (7, 12, "carry")]
        assert row["power"] == 3 and row["cut"] == 2
        assert history[f"higher-{i}-7-12"][-1][0] < row["impacts"][3][0] < row["until"]
