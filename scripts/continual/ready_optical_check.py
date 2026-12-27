"""Inspect optical evidence in saved, activated Ready v3 drops. Standard library only."""
import argparse
from dataclasses import dataclass
import json
from math import atan, atan2, degrees, hypot, isfinite, sqrt
from pathlib import Path
from statistics import median

NOTICE = ("Offline image measurements only. Right is positive for drift. "
          "No contact verification, grip calibration or motor adjustment.")
VALUES = ("drift_mm_s", "gravity_deg", "blade_minus_gravity_deg")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and isfinite(x), "Expected finite numeric values")
    return float(x)


def vector(x, n):
    require(isinstance(x, list) and len(x) == n, "Invalid measurement dimensions")
    return tuple(map(number, x))


def center(x, n):
    if x is None:
        return None
    values = vector(x, n)
    require(max(map(abs, values[:2])) < 4096 and (n == 2 or 0 < values[2] < 512),
            "Invalid detector coordinates")
    return values


def outline(shape, radius):
    """Major axis of a squared-semiaxis matrix, in registered image coordinates."""
    require(isinstance(shape, list) and len(shape) == 2, "Invalid outline")
    (a, b), (c, d) = (vector(r, 2) for r in shape)
    require(abs(b-c) < 1.e-5 and max(abs(a), abs(d), abs(b)) < 1.e6, "Invalid outline")
    gap = hypot(a-d, b+c)
    hi, lo = (a+d+gap)/2, (a+d-gap)/2
    if not (lo > 0 and .10 < sqrt(lo/hi) < .84 and abs(sqrt(hi)-radius) < .15*radius):
        return None
    angle = .5*degrees(atan2(b+c, a-d))
    return angle if abs(angle) < 40 else None


@dataclass(frozen=True)
class Frame:
    t: float
    read: float
    face: tuple | None
    ball: tuple | None
    supported: bool
    angle: float | None


def parse(record):
    require(isinstance(record, dict) and record.get("version") == 3, "Expected Ready v3 numeric JSON")
    summary = record.get("summary")
    require(isinstance(summary, dict) and summary.get("demo") is False, "Expected a non-demo drop")
    require(record.get("active") is not None, "No recorded activation")
    active = number(record["active"])
    survey = record.get("survey")
    require(isinstance(survey, dict) and "blade" in survey, "Missing resting blade survey")
    x, y, r = vector(survey["blade"], 3)
    require(45 < r < 178, "Invalid resting blade radius")
    samples, marks = record.get("samples"), record.get("marks")
    require(isinstance(samples, list) and isinstance(marks, list) and samples
            and len(samples) == len(marks), "Need aligned samples and marks")
    onset = record.get("onset", {})
    require(isinstance(onset, dict), "Invalid onset record")
    clocks = onset.get("wrist", [None]*len(samples))
    require(isinstance(clocks, list) and len(clocks) == len(samples), "Invalid wrist clock count")
    shapes = {}
    for stamp, shape in record.get("table_outlines", []):
        t = number(stamp)
        require(t not in shapes, "Duplicate outline stamp")
        shapes[t] = outline(shape, r)
    processed = {}
    for stamp, finished, _ in record.get("table_processing", []):
        t = number(stamp)
        require(t not in processed, "Duplicate processing stamp")
        processed[t] = number(finished)
    frames = []
    for sample, mark, clock in zip(samples, marks, clocks, strict=True):
        require(isinstance(sample, dict), "Invalid sample")
        t, read = number(sample.get("stamp")), number(sample.get("sampled"))
        require(t <= processed.get(t, t) <= read, "Table measurement was unavailable at read")
        require(not frames or (t-active > frames[-1].t and read-active >= frames[-1].read),
                "Table measurements out of order")
        require(isinstance(mark, list) and len(mark) == 3, "Need face, table ball and wrist entries")
        f, b, hand = center(mark[0], 2), center(mark[1], 3), center(mark[2], 3)
        valid = False
        if clock is not None:
            wt, end = vector(clock, 2)
            require(wt <= end <= read, "Wrist measurement was unavailable at read")
            valid = bool(hand and read-wt <= .068)
        frames.append(Frame(t-active, read-active, f, b, valid, shapes.pop(t, None)))
    require(not shapes, "Outline without a matching frame")
    require(any(p.read == 0 for p in frames), "Missing activation sample")
    return [p for p in frames if -.9 <= p.read <= .85], (x, y, r)


def span(values):
    return max(values)-min(values)


def anchor(frames, survey, wrist=False):
    x, y, r = survey
    for i in range(len(frames)-4):
        run = frames[i:i+5]
        if run[-1].read >= 0:
            break
        if any(not (p.face and p.ball and (p.supported or not wrist)) for p in run):
            continue
        if any(q.t-p.t > .085 for p, q in zip(run, run[1:])):
            continue
        radius = median(p.ball[2] for p in run)
        if not .12*r < radius < .50*r:
            continue
        if any(hypot(p.face[0]-x, p.face[1]-y) > max(.12*r, 10.)
               or abs(p.ball[0]-p.face[0]) >= .75*r for p in run):
            continue
        if max(span([p.ball[j] for p in run]) for j in (0, 1)) >= .18*radius:
            continue
        u, v = (median(p.face[j] for p in run) for j in (0, 1))
        if v-median(p.ball[1] for p in run) > 4*radius:
            return i, u, v, radius
    return None


def lateral(frames, lock):
    """CL1726's first nearly equal-height chord in fixed image coordinates."""
    i, u, v, radius = lock
    previous = last = None
    arc = []
    falling = False
    for p in frames[i+5:]:
        if not p.ball or not .5*radius < p.ball[2] < 1.85*radius:
            previous = None
            continue
        x = 20.*(p.ball[0]-u)/radius
        z = 20.*(v-p.ball[1])/radius
        before, previous = previous, (p.t, z)
        if before is None or p.t-before[0] > .085:
            continue
        speed = (z-before[1])/(p.t-before[0])
        if arc and p.t-last > .115:
            break
        last = p.t
        if speed < -250.:
            falling = True
        if falling and speed > 100.:
            if arc:
                break
            if not -.08 <= p.t <= .42:
                return None
            falling = False
            arc.append((p.t, x, z, speed))
        elif arc:
            arc.append((p.t, x, z, speed))
    if len(arc) < 3:
        return None
    choices = []
    for i, (t, x, z, speed) in enumerate(arc):
        if speed < 100.:
            continue
        for a, b in zip(arc[i:], arc[i+1:]):
            if b[3] > -100.:
                continue
            if b[2] <= z <= a[2] and a[2] > b[2]:
                f = (a[2]-z)/(a[2]-b[2])
            elif abs(b[2]-z) <= 15.:
                f = 1.
            else:
                continue
            dt = a[0]+f*(b[0]-a[0])-t
            if dt >= .096:
                choices.append((dt, (a[1]+f*(b[1]-a[1])-x)/dt))
    return max(choices) if choices else None


def component(points, radius):
    """CL1724's curvature after removing time and intercept separately per flight."""
    n = len(points)
    if n < 5 or any(q.t-p.t > .085 for p, q in zip(points, points[1:])):
        return None
    def centered(x):
        avg = sum(x)/n
        return [v-avg for v in x]
    t = centered([p.t for p in points])
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y, strict=True))
    def residual(x):
        slope = dot(x, t)/dot(t, t)
        return [a-slope*b for a, b in zip(centered(x), t, strict=True)]
    u, v = (residual([p.ball[j] for p in points]) for j in (0, 1))
    s = residual([a*a for a in t])
    den = dot(v, v)
    if den < n*(.12*radius)**2:
        return None
    acceleration = .04*dot(v, s)/dot(s, s)/radius
    k = dot(u, v)/den
    err = sqrt(sum((a-k*b)**2 for a, b in zip(u, v, strict=True))/n)/radius
    if not (4 < acceleration < 17 and abs(k) < .28 and err < .08):
        return None
    return k*den, den


def windows(frames, lock):
    i, _, face, radius = lock
    points = [p for p in frames[i:] if p.face and p.ball]
    y = median(p.ball[1] for p in points[:5])
    start = next((j for j, p in enumerate(points) if p.ball[1] > y+.14*radius), None)
    if start is None or start < 5 or not -.30 <= points[start].t <= .25:
        return {}
    lows = [j for j in range(start, len(points)-1)
            if points[j].ball[1] > max(points[j-1].ball[1], points[j+1].ball[1], .5*(face+y))]
    if not lows or not -.08 <= points[lows[0]].t <= .40:
        return {}
    segments = {"descent":points[start-1:lows[0]]}
    if len(lows) > 1:
        segments["rebound"] = points[lows[0]+1:lows[1]]
    return segments


def combine(parts):
    num, den = map(sum, zip(*parts))
    return -degrees(atan(num/den))


def sensitivity(segments, radius):
    parts = {k:pair for k, rows in segments.items() if (pair := component(rows, radius))}
    if not parts:
        return None
    angle = combine(parts.values())
    shifts = []
    lost = 0
    # Keep the original flight boundaries. Never replace a missing mark.
    for name in parts:
        others = [v for k, v in parts.items() if k != name]
        rows = segments[name]
        for j in range(len(rows)):
            new = component(rows[:j]+rows[j+1:], radius)
            after = others + ([new] if new else [])
            if after:
                shifts.append(abs(combine(after)-angle))
            else:
                lost += 1
    return dict(gravity_deg=angle, supported_segments=list(parts),
                supported_omissions=len(shifts), lost_omissions=lost,
                largest_shift_deg=max(shifts, default=None))


def inspect(record):
    frames, survey = parse(record)
    out = dict.fromkeys(VALUES)
    notes = []
    out.update(notes=notes, supported_segments=[], held_outlines=0, chord_ms=None)
    lock = anchor(frames, survey)
    if not lock:
        notes.append("No five steady table marks before activation")
        return out
    wrist = anchor(frames, survey, True)
    chord = lateral(frames, wrist) if wrist else None
    if chord:
        dt, out["drift_mm_s"] = chord
        out["chord_ms"] = dt*1000
    else:
        notes.append("No supported equal-height arc" if wrist else "No wrist-confirmed held reference")
    estimate = sensitivity(windows(frames, lock), lock[-1])
    if estimate:
        out.update(estimate)
        if estimate["lost_omissions"]:
            notes.append("Removing one mark can erase gravity support")
        if (estimate["largest_shift_deg"] or 0) > 1.:
            notes.append("Removing one mark can change gravity by over 1 degree")
    else:
        notes.append("No supported flight curvature")
    angles = [p.angle for p in frames[lock[0]:lock[0]+5] if p.angle is not None]
    out["held_outlines"] = len(angles)
    if len(angles) < 3:
        notes.append("Need three usable held table outlines")
    elif span(angles) > 2.:
        notes.append("Held blade outlines disagree")
    elif estimate:
        out["blade_minus_gravity_deg"] = median(angles)-out["gravity_deg"]
    return out


def check(path):
    try:
        require(path.is_file() and not path.is_symlink(),
                "Expected an ordinary numeric JSON file")
        return inspect(json.loads(path.read_bytes()))
    except (OSError, UnicodeError, json.JSONDecodeError, OverflowError, RecursionError):
        return {"error":"Cannot read numeric JSON"}
    except ValueError as e:
        return {"error":str(e)}
    except (TypeError, AttributeError, KeyError, IndexError, ArithmeticError):
        return {"error":"Invalid measurement structure"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="a saved drop JSON or one drops folder")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    args = parser.parse_args()
    p = args.input
    try:
        paths = sorted(p.glob("*.json")) if p.is_dir() else [p]
    except OSError:
        parser.error("Cannot read input")
    if not paths:
        parser.error("Expected numeric JSON files directly in the specified folder")
    rows = [check(f) for f in paths]
    if args.json:
        print(json.dumps(dict(notice=NOTICE, drops=rows), allow_nan=False, indent=2))
    else:
        print(NOTICE)
        print("Drop    Drift mm/s    Gravity deg    Blade minus gravity deg")
        for i, row in enumerate(rows, 1):
            if "error" in row:
                print(f"{i:4}    Skipped. {row['error']}")
                continue
            def value(k, width):
                return f"{row[k]:{width}.2f}" if row[k] is not None else "-".rjust(width)
            print(f"{i:4} {value(VALUES[0],13)} {value(VALUES[1],14)} {value(VALUES[2],26)}")
            detail = [*row["supported_segments"]]
            if row.get("largest_shift_deg") is not None:
                detail.append(f"largest one-mark shift {row['largest_shift_deg']:.2f} deg")
            detail.extend(row["notes"])
            print("      " + ", ".join(detail))
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
