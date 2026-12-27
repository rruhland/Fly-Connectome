"""Read saved Ready v3 table centers during a pause. Python 3.10+, no packages."""
import argparse
import json
from math import hypot, isfinite, tau
from pathlib import Path

NOTICE = ("Offline image measurements during recorded attempts only. "
          "No observation of the subsequent stop or return to Ready. "
          "Camera motion can mimic blade motion. A blank or small range cannot establish stillness.")
TICK = tau / 4096
EPS = 1e-8


def check(condition):
    if not condition:
        raise ValueError("Missing or inconsistent measurements")


def number(x):
    check(type(x) in (int, float) and isfinite(x))
    return float(x)


def vector(x, n, limit):
    check(isinstance(x, list) and len(x) == n)
    v = tuple(map(number, x))
    check(max(map(abs, v)) < limit)
    return v


def joints(v):
    check(isinstance(v, list) and len(v) in (5, 6))
    return vector(v[:5], 5, tau*2)


def distance(a, b):
    return max(abs(x-y) for x, y in zip(a, b, strict=True))


def correction(matrix, reference):
    # Already registered marks must never be transformed a second time.
    # Evaluate the saved warp at one common input only as a sensitivity cue.
    check(isinstance(matrix, list) and len(matrix) in (2, 3))
    x, y = reference[:2]
    vals = [a*x+b*y+c for a, b, c in (vector(v, 3, 1e6) for v in matrix)]
    scale = vals[2] if len(vals) == 3 else 1
    check(abs(scale) > 1e-6)
    return vals[0]/scale, vals[1]/scale


def read(data):
    check(isinstance(data, dict) and data.get("version") == 3)
    check(data["summary"]["demo"] is False)
    active = number(data["active"])
    survey = vector(data["survey"]["blade"], 3, 4096)
    check(45 < survey[2] < 178)
    skip = {number(item["sampled"]) for item in data.get("substitutions", [])}
    rows = data["exchanges"]
    check(isinstance(rows, list) and rows and len(rows) <= 10000)
    check(isinstance(data["samples"], list) and isinstance(data["marks"], list))
    terminal = data.get("terminal_feedback")
    by_time, points = {}, []
    for r in rows + ([terminal] if terminal is not None else []):
        t = number(r["sampled"])
        check(not points or t > points[-1][0])
        q, ref = joints(r["q"]), joints(r["ref"])
        sent = joints(r["issued"]) if r is not terminal else ref
        clean = not (r.get("verified_gap") or r.get("late") or t in skip)
        by_time[t] = clean
        points.append((t, q, ref, sent, clean))
    check(active in by_time)
    processed, maps = {}, {}
    for t, end, _ in data.get("table_processing", []):
        t = number(t)
        check(t not in processed and number(end) >= t)
        processed[t] = end
    for t, transform in data.get("table_transforms", []):
        t = number(t)
        check(t not in maps)
        maps[t] = None if transform is None else correction(transform, survey)
    frames = []
    previous = last = float("-inf")
    for sample, mark in zip(data["samples"], data["marks"], strict=True):
        t, sampled = number(sample["stamp"]), number(sample["sampled"])
        check(previous < t <= sampled and last <= sampled)
        previous, last = t, sampled
        check(isinstance(mark, list) and len(mark) == 3)
        usable = by_time.get(sampled, False) and processed.get(t, t) <= sampled
        face = None if mark[0] is None else vector(mark[0], 2, 4096)
        if not usable or (maps and maps.get(t) is None):
            face = None
        frames.append((t, face, maps.get(t)))
    return active, survey[2], [p for p in points if p[0] >= active], frames


def pauses(rows, tolerance):
    """First five joints. q precedes the write, so a new target ends a run here."""
    changed = moved = False
    run = []
    for i, (t, q, ref, sent, clean) in enumerate(rows):
        if i:
            pt, pq, _, prev, ok = rows[i-1]
            clean_link = (clean and ok and .016 <= t-pt <= .055
                          and distance(prev, ref) < EPS)
            if not clean_link:
                changed = moved = False
                run = []
            elif changed and distance(q, pq) > EPS:
                moved = True
        if clean and distance(sent, ref) > EPS:
            changed = True
        if not (moved and clean):
            continue
        run.append((t, q))
        # Keep all overlapping one-count windows. An accumulated sequence
        # of small changes cannot qualify just by comparing neighbors.
        while any(max(v)-min(v) > tolerance+EPS for v in zip(*(a for _, a in run))):
            run.pop(0)
        if len(run) >= 2:
            yield run[0][0], t, len(run)
        if distance(sent, ref) > EPS:
            run = [(t, q)]


def span(x):
    return max(x)-min(x)


def select(runs, frames, low=0., high=.060):
    """Choose by visible time, then count, independently of the marker positions."""
    chosen, best = None, (0., 0)
    for a, b, reads in runs:
        chain = []
        for t, face, shift in frames:
            if t-high < a-EPS or t-low > b+EPS:
                continue
            if face is None:
                chain = []
                continue
            if chain and not .015 <= t-chain[-1][0] <= .085:
                chain = []
            chain.append((t, face, shift))
            rank = (round(t-chain[0][0], 8), len(chain))
            if len(chain) >= 2 and rank > best:
                best, chosen = rank, (a, b, reads, list(chain))
    return chosen


def measure(selection, active, radius):
    if selection is None:
        return None
    begin, end, count, chain = selection
    stamps, faces, maps = zip(*chain)
    y = [v for _, v in faces]
    scale = 76/radius
    travel = span(y)
    outside = max(0, max(y)-max(y[0], y[-1]), min(y[0], y[-1])-min(y))
    jitter = None
    if len(y) >= 3:
        ordered = sorted(y)
        jitter = min(ordered[-1]-ordered[1], ordered[-2]-ordered[0])
    registration = None
    if all(maps):
        x0, y0 = maps[0]
        registration = max(hypot(x-x0, v-y0) for x, v in maps)
    return dict(start_ms=(begin-active)*1000, end_ms=(end-active)*1000, reads=count,
                face_ms=[(t-active)*1000 for t in stamps], marks=len(y),
                up_mm=[(y[0]-v)*scale for v in y],
                span_ms=(stamps[-1]-stamps[0])*1000, vertical_px=travel,
                vertical_mm=travel*scale, return_mm=outside*scale if len(y) >= 3 else None,
                omit_min_mm=None if jitter is None else jitter*scale,
                half_pixel_mm=max(0., travel-1)*scale, map_px=registration)


def inspect(data):
    active, radius, rows, frames = read(data)
    exact = list(pauses(rows, 0))
    near = list(pauses(rows, TICK))

    def result(runs, *ages):
        return measure(select(runs, frames, *ages), active, radius)
    return dict(exact=result(exact, 0., .1), one_count=result(near, 0., .1),
                short_60=result(exact), near_60=result(near), fixed_40=result(exact, .04, .04),
                longest_equal_ms=1000*max((b-a for a, b, n in exact), default=0.))


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def explain(n, row):
    if row is None:
        return [f"Drop {n}   Skipped. Check the format and recorded timing."]
    lines = [f"Drop {n}   Longest equal readings {row['longest_equal_ms']:.0f} ms"]
    for k, label in (("exact", "Equal, 0–100 ms age"),
                     ("one_count", "Within one count, 0–100 ms age")):
        r = row[k]
        if not r:
            lines.append(f"  {label}   Insufficient matching images or readings")
            continue
        lines.append(f"  {label}   {r['reads']} reads at +{r['start_ms']:.0f} to "
                     f"+{r['end_ms']:.0f} ms   {r['marks']} marks over {r['span_ms']:.0f} ms")
        lines.append(f"    Vertical range {fmt(r['vertical_px'])} px ≈ {fmt(r['vertical_mm'])} mm    "
                     f"Return {fmt(r['return_mm'])} mm    Registration change {fmt(r['map_px'])} px")
        lines.append(f"    Minimum omitting one mark {fmt(r['omit_min_mm'])} mm    "
                     f"Allowing ±0.5 px {fmt(r['half_pixel_mm'])} mm")
        if k == "exact" and r["marks"] <= 16:
            lines.append("    Relative heights in mm   " + "  ".join(map(fmt, r["up_mm"])))
    tests = [fmt(row[k]["vertical_mm"]) if row[k] else "—"
             for k in ("short_60", "fixed_40")]
    lines.append(f"  Shorter age assumptions only, equal readings   0–60 ms {tests[0]} mm   "
                 f"fixed 40 ms {tests[1]} mm")
    return lines


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    try:
        files = sorted(options.path.glob("*.json")) if options.path.is_dir() else [options.path]
    except OSError:
        files = []
    reports = []
    for path in files:
        try:
            check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32_000_000)
            row = inspect(json.loads(path.read_bytes()))
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
            row = None
        reports.append(row)
    if options.json:
        print(json.dumps(dict(notice=NOTICE, drops=reports), allow_nan=False))
    else:
        print(NOTICE)
        if not reports:
            print("No JSON files found.")
        for i, row in enumerate(reports, 1):
            print(*explain(i, row), sep="\n")
    return int(not reports or None in reports)


if __name__ == "__main__":
    raise SystemExit(main())
