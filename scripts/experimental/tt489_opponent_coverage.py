"""Recount physical opponent answers conditional on each deployed near policy."""
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np

from . import tt489_direct_streaks as match
from .tt4_transfer_trial import _hash, _read, _write


def coverage(eligible, answered):
    if not eligible:
        return dict(eligible=eligible, answered=answered, misses=0, wilson95=None)
    z = NormalDist().inv_cdf(.975)
    rate = answered / eligible
    den = 1 + z*z/eligible
    center = (rate + z*z/(2*eligible))/den
    half = z * (rate*(1-rate)/eligible + z*z/(4*eligible**2))**.5 / den
    return dict(eligible=eligible, answered=answered, misses=eligible-answered,
                wilson95=[max(0, center-half), min(1, center+half)])


def audit():
    plan = match.seal()
    roles = {}
    receipts = {}
    for role in match.ROLES:
        widths = {}
        points = Counter()
        trajectories = []
        for i, card in enumerate(plan["assessment"]):
            file = match.ROOT / f"streak-{i:02d}-{role}.json.gz"
            data = _read(file)
            receipts[file.name] = _hash(file)
            if not data["complete"] or data["plan"] != _hash(match.PLAN):
                raise ValueError(f"Incomplete or unregistered stream {file}")
            match.match.verify_stream(data, plan, i)
            for point in data["points"]:
                stats = match.native.native_stats(point["events"])
                match.native.verify_draws(point["card"], point["placements"])
                points[point["reason"]] += 1
                width = point["card"]["exposure"]
                counts = widths.setdefault(width, Counter())
                counts.update(eligible=stats["near"], answered=stats["answered"])
                deliveries = point["placements"]["delivered"]
                answered = [d for d in deliveries if d["leg"] > 0 and d["near_bounce"]]
                if len(answered) != stats["answered"]:
                    raise ValueError(f"Physical replies disagree with the referee in {file}")
                for d in answered:
                    x, y, _ = d["near_bounce"]["location"]
                    v = np.linalg.norm(d["near_bounce"]["incoming"] if "incoming" in d["near_bounce"] else d["near_bounce"]["velocity"])
                    trajectories.append((x, y, v))
        total = sum(widths.values(), Counter())
        roles[role] = dict(coverage=coverage(**total), widths={w:coverage(**c) for w,c in widths.items()},
                           endings=dict(points), fresh_streaks=len(plan["assessment"]),
                           legal_reply_landing_p10_p50_p90=dict(zip(("x_m","y_m","speed_at_award_m_s"),
                               np.percentile(trajectories,[10,50,90],axis=0).T.tolist())))
    _write(match.ROOT / "opponent-coverage.json", dict(
        plan_sha256=_hash(match.PLAN), new_simulations=0, roles=roles, receipts=receipts,
        source="Complete preassigned TT489 native event streams. A powered strike and a legal landing are both required. "
               "Initial feeds are excluded. Wilson intervals treat shots as independent. Starts are paired across policies."))


if __name__ == "__main__":
    audit()
