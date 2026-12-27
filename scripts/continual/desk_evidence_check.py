"""Offline side-search checks on existing non-demo Ready v3 JSON records."""
import argparse
import json
from math import hypot
from pathlib import Path
from statistics import median

if __package__:
    from . import ready_optical_check as reader
else:
    import ready_optical_check as reader

NOTICE = ("Offline host timing and descent only. A missing mark can have several causes. "
          "No pixel check, contact verification, identity check or permission for movement.")


def forecast(history, frame, radius):
    """Use the CL1792 two-position model, in seconds and pixels. No NumPy needed."""
    if len(history) < 2:
        return dict(gate="too few detections")
    a, b = history[-2:]
    dt, age = b.t-a.t, frame.t-b.t
    if not (.012 <= dt <= .085 and 0 < age <= .115):
        return dict(gate="spacing")
    u, v = a.ball, b.ball
    if v[1]-u[1] <= .35*radius:
        return dict(gate="no descent")
    out = dict(gate="descent")
    if frame.ball:
        x, y = (v[j]+(v[j]-u[j])*(age/dt) for j in (0, 1))
        y += 9.81*radius/.020*.5*(frame.t-a.t)*age
        out["distance_radii"] = hypot(x-frame.ball[0], y-frame.ball[1])/radius
    return out


def review(record):
    frames, _ = reader.parse(record)
    prior = [p.ball for p in frames if p.read < 0 and p.ball][:5]
    windows = dict(active_samples=sum(p.read >= 0 for p in frames),
                   missing=sum(p.read >= 0 and not p.ball for p in frames))
    if len(prior) < 5:
        return dict(**windows, status="no reference", events=[])
    radius = median(b[2] for b in prior)
    reader.require(radius > 1.e-6, "Degenerate reference radius")
    moved = any(reader.span([b[j] for b in prior]) >= .18*radius for j in range(2))
    seen, smaller, events = [], [], []
    for f in frames:
        large = f.ball is not None and f.ball[2] >= 1.45*radius
        if f.read >= 0 and (f.ball is None or large):
            age = (f.read-f.t)*1000
            event = dict(kind="large" if large else "missing",
                         read_ms=round(f.read*1000, 6), age_ms=round(age, 6),
                         timing=f.read > 0 and age >= 9.,
                         all_marks=forecast(seen, f, radius),
                         exclude_large=forecast(smaller, f, radius))
            if large:
                event.update(ratio=f.ball[2]/radius,
                             repeated_radius=bool(seen and seen[-1].ball[2] == f.ball[2]))
            events.append(event)
        if f.ball:
            seen.append(f)
            if not large:
                smaller.append(f)
    return dict(**windows, status="moving reference" if moved else "reference", events=events)


def read(path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*1024*1024:
            raise ValueError("Unsupported input")
        return review(json.loads(path.read_bytes()))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError, IndexError, OverflowError):
        return dict(skipped=True)


def label(result):
    gate = result["gate"]
    if "distance_radii" in result:
        return f"{gate} ({result['distance_radii']:.2f} radii)"
    return gate


def lines(report):
    if report.get("skipped"):
        yield "Skipped unreadable or unsupported file"
        return
    yield f"{report['active_samples']} samples, {report['missing']} missing, {report['status']}"
    if report["status"] == "no reference":
        yield "  Fewer than five preactivation ball detections. No further check."
    if report["status"] == "moving reference":
        yield "  Initial centers moved. Scale and descent checks can be unreliable."
    for event in report["events"]:
        what = event["kind"]
        if "ratio" in event:
            what += f" ({event['ratio']:.3f}x)"
            if event["repeated_radius"]:
                what += " repeated radius"
        clock = "within test" if event["timing"] else "outside test"
        yield (f"  +{event['read_ms']:.1f} ms  {what}  stamp age {event['age_ms']:.1f} ms  "
               f"{clock}  prior marks {label(event['all_marks'])}  "
               f"excluding large {label(event['exclude_large'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="One existing JSON record or directory")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    paths = []
    try:
        p = args.path
        if not p.is_symlink():
            paths = sorted(p.glob("*.json")) if p.is_dir() else [p]
    except OSError:
        pass
    reports = [read(p) for p in paths]
    if args.json:
        print(json.dumps(dict(notice=NOTICE, reports=reports), allow_nan=False))
    else:
        print(NOTICE)
        if not reports:
            print("No input selected")
        for j, r in enumerate(reports, 1):
            print(f"File {j}", *lines(r), sep="\n")
    return int(not reports or any(r.get("skipped") for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
