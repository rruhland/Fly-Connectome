from pathlib import Path

import numpy as np

from scripts.experimental import tt1510_gentle_feed as pilot, tt1511_table_response as compare
from scripts.experimental.tt4_transfer_trial import _hash, _read


def check(row, shot):
    f = Path(row["source"])
    assert _hash(f) == row["sha256"]
    z = _read(f)
    assert z["shot"] == shot
    assert len(z["rgb_sha256"]) == 64
    # Only triangulated RGB positions and public encoders enter the fit.
    result = pilot.estimate(z["history"])
    assert result == row["fit"]
    assert pilot.audit(z["events"]) == row["physical"]
    physical = row["physical"]
    assert physical["contact_count"] == 1 and physical["clean"]
    assert physical["incoming"] and physical["detached"] and physical["offset_xz_mm"] < 10.
    assert abs(result["pair"][0] - physical["incoming_y_mps"]) < .065
    assert z["events"][-1]["reason"] == "own_half"
    return z["events"][:4]


def test_observations_and_centered_strikes():
    report = _read(pilot.ROOT / "summary.json")
    assert report["code"] == _hash(Path(pilot.__file__))
    assert report["body"] == _hash(pilot.C.A.MODEL)
    assert report["accepted"] == len(report["rows"]) == 12
    for r, shot in zip(report["rows"], pilot.offers(), strict=True):
        check(r, shot)
    assert np.median([r["fit"]["response"] for r in report["rows"]]) == report["median_response"]


def test_missing_departure():
    z = _read(pilot.ROOT / "feed-151000.json.gz")
    h = z["history"]
    t = pilot.estimate(h)["reversal"]
    assert pilot.estimate(h[:t+2]) is None
    assert pilot.estimate([[None, q] for _, q in h]) is None


def test_matched_variants():
    report = _read(compare.ROOT / "summary.json")
    assert report["code"] == _hash(Path(compare.__file__))
    first = {}
    for label, group in report["groups"].items():
        assert np.median([r["fit"]["response"] for r in group["rows"]]) == report["response"][label]
        for i, r in zip(compare.INDICES, group["rows"], strict=True):
            events = check(r, pilot.offers()[i])
            assert [v["kind"] for v in events] == ["bounce", "legal_return", "separation", "contact"]
            incoming = (events[:3], events[3]["incoming"], events[3]["location"])
            assert first.setdefault(i, incoming) == incoming
    for firm, soft in zip(report["groups"]["firm"]["rows"], report["groups"]["soft"]["rows"], strict=True):
        assert firm["fit"]["response"] > soft["fit"]["response"]
