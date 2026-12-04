"""Independently count the two complete 16-streak courses from the native game ledgers."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist, median

ROOT = Path("artifacts/tt507_paid_phase_course/transfer")


def wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    p = k / n
    spread = z * math.sqrt((p * (1 - p) + z*z/(4*n))/n)
    return [max(0., (p + z*z/(2*n) - spread)/(1+z*z/n)),
            min(1., (p + z*z/(2*n) + spread)/(1+z*z/n))]


def audit(role):
    counts = Counter()
    width = {}
    faults = Counter()
    lanes = {}
    streaks = []
    pins = {}
    for i in range(16):
        p = ROOT / f"new-{i:02d}-{role}.json.gz"
        pins[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        with gzip.open(p) as f:
            tape = json.load(f)
        assert tape["role"] == role and tape["complete"]
        streak = 0
        for point in tape["points"]:
            assert point["opening_count"] == streak
            awards = [e for e in point["events"] if e["kind"] == "legal_return"]
            assert all(e["side"] == (1 if j % 2 == 0 else -1) for j, e in enumerate(awards))
            # Side +1's initial delivery belongs to the measured service, not to the arm.
            earned = len(awards[2::2])
            answered = len(awards[3::2])
            offered = len(awards[1::2])
            shots = [v for v in point["placements"]["delivered"] if v["near_bounce"] is not None]
            assert len(shots) == offered == point["offers"]
            assert sum(bool(v["near_landed"]) for v in shots) == earned
            assert all(v["far_contact"] and v["far_contact"]["time"] < v["near_bounce"]["time"] for v in shots)
            streak += earned
            assert point["closing_count"] == streak
            row = Counter(legal=earned, answered=answered, offered=offered, points=1)
            counts.update(row)
            width.setdefault(point["card"]["exposure"], Counter()).update(row)
            for v in shots:
                lane = v["observed_lane"] or "unobserved"
                lane_row = lanes.setdefault(lane, Counter())
                lane_row.update(offered=1, touched=int(v["near_contact"] is not None), legal=int(bool(v["near_landed"])))
            if point["reason"] == "arm_fault":
                assert point is tape["points"][-1] and shots and not shots[-1]["near_landed"]
                faults[point["terminal"]["reason"]] += 1
        assert tape["points"][-1]["reason"] == "arm_fault" and streak == tape["returns"]
        streaks.append(streak)
    assert sum(faults.values()) == len(streaks)
    return dict(streaks=streaks, median=median(streaks), zeros=streaks.count(0), counts=counts,
                by_assigned_width=width, by_observed_lane=lanes, arm_faults=faults,
                opponent_legal_replies_wilson95=wilson(counts["answered"], counts["legal"]), tapes=pins)


if __name__ == "__main__":
    audited = {role: audit(role) for role in ("original", "after18")}
    audited["uncertainty"] = ("Shot-level Wilson intervals are descriptive. Shots within a game are dependent. "
                              "The two policy arms reuse all 16 initial assignments.")
    dest = ROOT / "physical-coverage.json"
    dest.write_text(json.dumps(audited, indent=2) + "\n")
