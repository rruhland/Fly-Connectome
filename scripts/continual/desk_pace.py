"""CL1766. Timing resolution of retained relative optical returns, offline only."""
import csv
import gzip
from hashlib import sha256
import json
from math import floor, sqrt
from pathlib import Path
from statistics import mean, median
import subprocess
import time

from . import grant_clock as clock

ROOT = Path("artifacts/cl1766_desk_pace")
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"
MODES = ("host", "learn", "fixed", "phase", "velocity", "reverse")
WINDOWS = ("low", "raw", "cross")
FITS = {"nominal": (3, 20), "small": (3, 16), "large": (3, 24), "secant": (2, 20)}


def load():
    blob = subprocess.check_output(["git", "show", DESK])
    groups = {i: [] for i in range(51, 59)}
    for row in csv.DictReader(blob.decode().splitlines()):
        valid = row["gap_r"] != "" and row["dx_r"] != ""
        kept = (valid and row["retained"] == row["point"] == "1"
                and .65 < float(row["ball_radius_ratio"] or 0.) < 1.45)
        sample = clock.Position(float(row["frame_ms"]), float(row["read_ms"]),
                                float(row["gap_r"]) if valid else None, kept)
        groups[int(row["id"])].append(sample)
    return groups, sha256(blob).hexdigest()


def prefix(points):
    """Freeze the first qualifying rise from available, retained coordinates."""
    accepted = []
    for i, p in enumerate(points):
        if p.read < 0 or not p.kept:
            continue
        accepted.append(i)
        if len(accepted) < 4:
            continue
        before, j, k, end = accepted[-4:]
        if (j+2 == k+1 == end and points[j].gap < min(points[before].gap, 3.8)
                and points[j].gap < points[k].gap < p.gap):
            return points[:end+1]
    return []


def local_times(stamps):
    """CL1761 ordinal fit in milliseconds. Check against its original in tests."""
    n = [0]
    period = clock.TICK
    for i, (a, b) in enumerate(zip(stamps, stamps[1:]), 2):
        if b <= a:
            raise ValueError("Timestamp order")
        n.append(n[-1]+max(1, floor((b-a)/period+.5)))
        center = mean(n)
        x = [j-center for j in n]
        period = (sum(j*t for j, t in zip(x, stamps[:i], strict=True))
                  + 144*clock.TICK)/(sum(j*j for j in x)+144)
    pivot = mean(n[-13:])
    origin = mean(stamps[-13:])
    def smooth(step):
        return [origin+(k-pivot)*step for k in n[-3:]]
    return period, smooth(period), smooth(clock.TICK)


def crossing(times, gaps, level, scale):
    """Descending root of z(t) = a + b*t - g*t²/2 with fixed g in radii/ms²."""
    center = mean(times)
    x = [t-center for t in times]
    g = 9.81e-3/scale
    adjusted = [z+.5*g*t*t for z, t in zip(gaps, x, strict=True)]
    z0 = mean(adjusted)
    slope = sum(t*(v-z0) for t, v in zip(x, adjusted, strict=True))/sum(t*t for t in x)
    disc = slope*slope+2*g*(z0-level)
    if disc < 0:
        raise ValueError("No apparent return")
    return center+(slope+sqrt(disc))/g


def issue(source):
    if not source:
        return None
    t = [p.stamp for p in source]
    period, learn, fixed = local_times(t)
    y = [p.gap for p in source[-3:]]
    assert all(p.kept for p in source[-3:])
    level = (y[0]+y[1])/2
    estimate = {}
    for fit, (k, scale) in FITS.items():
        answers = {}
        for target, h in (("low", y[0]), ("cross", level)):
            a, b, c = [crossing(s[-k:], y[-k:], h, scale) for s in (t, learn, fixed)]
            phase = learn[-1]-t[-1]
            answers[target] = dict(zip(MODES, [a, b, c, a+phase, b-phase, 2*a-b], strict=True))
        estimate[fit] = answers
    return dict(at=source[-1].read, marks=len(source), source=t[-3:], gaps=y, level=level,
                period=period, local=learn, fixed=fixed, long=max(t[-1]-t[-2], t[-2]-t[-3]) > 40,
                estimate=estimate)


def low_event(points, retained):
    eligible = [p for p in points if p.read >= 0 and p.gap is not None and (p.kept or not retained)]
    _, stamp = clock.labels(points, accepted=retained)
    if stamp is None:
        return None
    j = next(i for i, p in enumerate(eligible) if p.stamp == stamp)
    return dict(stamp=stamp, lo=eligible[j-1].stamp, hi=eligible[j+1].stamp,
                confirmation=eligible[j+1].read)


def evaluate(points):
    """Labels use subsequent observations and never enter issue()."""
    source = prefix(points)
    pred = issue(source)
    events = dict(low=low_event(points, True), raw=low_event(points, False), cross=None)
    if pred:
        cutoff = pred["at"]
        y = pred["level"]
        for key in ("low", "raw"):
            if events[key] and events[key]["stamp"] <= cutoff:
                events[key] = None
        stop = events["low"]["stamp"] if events["low"] else float("inf")
        later = [p for p in points if p.kept and cutoff < p.read and p.stamp <= stop]
        for a, b in zip(later, later[1:]):
            if b.stamp-a.stamp <= 85 and a.gap > y >= b.gap:
                value = a.stamp+(y-a.gap)*(b.stamp-a.stamp)/(b.gap-a.gap)
                events["cross"] = dict(stamp=value, lo=a.stamp, hi=b.stamp, confirmation=b.read)
                break
    return dict(pred=pred, target=events)


def advantage(a, b, bounds):
    """Best and worst savings of b vs a. Paired absolute loss difference is monotone in y."""
    return sorted(abs(a-y)-abs(b-y) for y in bounds)


def metrics(rows, fit, event):
    available = [r for r in rows if r["pred"] and r["target"][event]]
    n = len(available)
    if not n:
        return dict(n=0)
    values = {}
    key = "low" if event == "raw" else event
    pairs = [(r["pred"]["estimate"][fit][key], r["target"][event]) for r in available]
    leads = [r["target"][event]["stamp"]-r["pred"]["at"] for r in available]
    for mode in MODES:
        errors = [p[mode]-target["stamp"] for p, target in pairs]
        controls = {}
        for ref in ("host", "fixed"):
            gain = [abs(p[ref]-t["stamp"])-abs(err)
                    for (p, t), err in zip(pairs, errors, strict=True)]
            bounds = [advantage(p[ref], p[mode], [t["lo"], t["hi"]]) for p, t in pairs]
            controls[ref] = dict(gain=mean(gain), omission=(sum(gain)-max(gain))/(n-1) if n > 1 else None,
                                 interval=list(map(mean, zip(*bounds))),
                                 improved=sum(g > 1e-7 for g in gain), worsened=sum(g < -1e-7 for g in gain),
                                 gained=sum(abs(e) <= clock.TICK < abs(e)+g for e, g in zip(errors, gain)),
                                 displaced=sum(abs(e)+g <= clock.TICK < abs(e) for e, g in zip(errors, gain)))
        values[mode] = dict(mae=mean(map(abs, errors)), bias=mean(errors), controls=controls,
                            within=sum(abs(e) <= clock.TICK for e in errors))
    return dict(n=n, lead_ms=median(leads), min_lead_ms=min(leads), modes=values)


def summarize(rows):
    parts = dict(all=rows, first=rows[:1], later=rows[1:],
                 long=[r for r in rows if r["pred"] and r["pred"]["long"]],
                 short=[r for r in rows if r["pred"] and not r["pred"]["long"]])
    return {label: {fit: {key: metrics(group, fit, key) for key in WINDOWS}
                    for fit in FITS} for label, group in parts.items()}


def main():
    traces, digest = load()
    rows = [dict(attempt=key, **evaluate(marks)) for key, marks in traces.items()]
    files = [Path(__file__), ROOT/"PROTOCOL.md", Path(clock.__file__),
             Path(__file__).with_name("exposure_pace.py")]
    pins = {str(f.resolve().relative_to(Path.cwd())): sha256(f.read_bytes()).hexdigest()
            for f in files}
    stats = summarize(rows)
    output = dict(rows=rows, stats=stats, pins={DESK: digest, **pins}, cpu=time.process_time())
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(output, allow_nan=False).encode(), mtime=0))
    for label in ("all", "later", "long", "short"):
        for event, m in stats[label]["nominal"].items():
            if m["n"]:
                print(label, event, m["n"], [round(q["mae"], 2) for q in m["modes"].values()],
                      m["modes"]["learn"]["controls"])
    print("CPU", output["cpu"])


if __name__ == "__main__":
    main()
