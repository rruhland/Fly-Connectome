"""Offline timing of a repeat stroke using saved moving-paddle image marks.

The benchmark is the next observed local clearance minimum, never a contact
label. A positive lead compares that image timestamp to the host sample that
could first consume the cue. Sensor lag and unobserved trajectory between
frames can make usable time shorter. The initial wrist response is a scale
for comparison, not a model of how quickly a moving wrist can reverse.
"""

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.bouncing.clearance_audit import measure


def next_low(points, peak):
    """Require a continuous descent from peak and at least 2 mm of return.

    A 2 mm change is one tenth of the held ball radius. Do not bridge
    missing marks, an unresolved reversal or a discontinuous frame clock.
    """
    start = next((i for i, (t, _) in enumerate(points) if t == peak), None)
    if start is None:
        return None
    for i in range(start + 1, len(points) - 1):
        (a, prev), (b, gap), (c, after) = points[i-1:i+2]
        if (None in (prev, gap, after) or not 15 <= b-a <= 75
                or not 15 <= c-b <= 75 or gap >= prev):
            return None
        if after > gap:
            return b if prev-gap >= 2 and after-gap >= 2 else None
    return None


def timing(data):
    """Match the rising pair and RiseDrive event to their host read times."""
    summary = data["summary"]
    response = summary["motion"]["response_ms"][3]
    result = dict(wrist_response_ms=response)
    view = measure(data)
    if not view or not view["first"] or not view["first"]["closed"]:
        return result
    first = view["first"]
    low = next_low(view["clearance_mm"], first["peak_ms"])
    if low is None:
        return result
    active = data["active"]

    def ms(t):
        return round(1000 * (t - active))

    samples = {ms(s["stamp"]): s for s in data["samples"]}
    rise = next(t for t in view["rising_ms"] if first["trough_ms"] < t <= first["peak_ms"])
    result.update(first_rise_mm=first["rise_mm"], next_low_ms=low)
    # Subsequent frames are used only to score this first observable rising
    # pair. No peak/return/flight prediction is needed to see the pair.
    events = {"rise": samples[rise]}
    for stamp, *_ in summary.get("rise_feedback", ()):
        row = samples.get(ms(stamp))
        if row and row["stamp"] == stamp and first["peak_ms"] < ms(stamp) <= low:
            events["return"] = row
            break
    for cue, sample in events.items():
        host = ms(sample["sampled"])
        result[cue] = dict(frame_ms=ms(sample["stamp"]), host_ms=host, lead_ms=low-host)
    return result


def stats(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), min=min(values), median=median(values), max=max(values))


def summarize(rows):
    paired = [r for r in rows if "return" in r and "rise" in r]
    result = dict(drops=len(rows), visible_cycles=sum("rise" in r for r in rows),
                  matched=len(paired),
                  earlier_by_ms=stats([r["return"]["host_ms"] - r["rise"]["host_ms"]
                                       for r in paired]))
    for key in ("rise", "return"):
        leads = [r[key]["lead_ms"] for r in paired]
        comparable = [r for r in paired if r["wrist_response_ms"] is not None]
        result[key] = dict(lead_ms=stats(leads), late=sum(t < 0 for t in leads),
                           comparable=len(comparable),
                           at_least_initial_response=sum(
                               r[key]["lead_ms"] >= r["wrist_response_ms"] for r in comparable))
    return result


def audit(folder, profile, damping="feedback1"):
    rows = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if (data.get("strong_wrist") == profile and data.get("damping") == damping
                and data.get("active") is not None
                and not data["summary"]["demo"]):
            rows[path.name] = timing(data)
    return dict(profile=profile, damping=damping, summary=summarize(list(rows.values())), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/ready/drops"))
    parser.add_argument("--profile", default="measured2")
    parser.add_argument("--damping", default="feedback1", choices=("feedback1","glide1"))
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.profile, args.damping), indent=2, allow_nan=False))
