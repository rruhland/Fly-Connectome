"""CL1778. Offline review of stored table-camera coordinates. Python 3.10+."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import desk_sideways_ready as fields, drop_response_check as eye

NOTICE = ("Saved marks only. This assumes a fixed upright view and one vertical impact. "
          "A visible low need not be a hit. No motion, safety assessment or motor advice.")
DRIFT = 60.


def samples(frames, radius):
    """Keep rejected marks as explicit empty slots, including missing point evidence."""
    out = []
    for stamp, read, f, b, ok in frames:
        gap = dx = height = None
        if ok and f and b and .65 < b[2]/radius < 1.75:
            gap = (f[1]-b[1])/radius
            dx = (b[0]-f[0])/radius
            height = -b[1]/radius
        out.append(eye.Mark(1000*stamp, 1000*read, gap, dx, height))
    return out


def describe(result):
    if result["status"] != "estimated":
        return dict(status=result["status"])
    lo, hi = result["lower"], result["upper"]
    return dict(status=result["status"], launch_mm_s=[1000*lo, 1000*hi],
                extra_min_mm_s=result["extra_min"], above_50=result["above_50"],
                extra_min_allow_drift_mm_s=eye.extra(hi+DRIFT/1000.),
                above_50_allow_drift=eye.extra(hi+DRIFT/1000.) > 50.,
                extra_mm_s_by_constant_restitution=result["by_e"])


def inspect(data):
    frames, survey, points = fields.read(data)
    radius = fields.held(frames, survey)
    common = dict(point_field=points, scale_px=radius)
    if radius is None:
        return dict(status="no steady scale", **common)
    marks = samples(frames, radius)
    common["usable"] = sum(m.gap is not None for m in marks if m.read >= 0)
    if not any(m.read == 0 and m.gap is not None for m in marks):
        return dict(status="no activation mark", **common)
    raw = eye.analyze(marks)
    wide = eye.analyze(marks, scales=(18., 20., 22.), error=3.)
    return dict(status=raw["status"], primary=describe(raw), wide=describe(wide),
                offset_radii=raw.get("dx"), projected_outside=raw.get("beyond_disk"), **common)


def packet(rows):
    summary = dict(files=len(rows), by_status=dict(Counter(
        r["status"] if r else "unsupported record" for r in rows)))
    for mode in ("primary", "wide"):
        estimates = [r[mode] for r in rows if r and mode in r and r[mode]["status"]=="estimated"]
        summary[mode] = dict(estimated=len(estimates), above_50=sum(c["above_50"] for c in estimates),
                             above_50_allow_drift=sum(c["above_50_allow_drift"] for c in estimates))
    return dict(notice=NOTICE, rise_mm=45, apparent_drift_mm_s=DRIFT, drops=rows, summary=summary)


def explain(i, r):
    if not r:
        return [f"Drop {i}   Unsupported record"]
    out = [f"Drop {i}   {r['status']}   " + ("point check" if r["point_field"] else "no point field")]
    if r.get("offset_radii") is not None:
        out.append(f"  Second low offset {r['offset_radii']:+.2f} held radii (image right positive)")
        if r["projected_outside"]:
            out.append("  Projected beyond nominal disk. Check the view and possible edge or miss.")
    for mode in ("primary", "wide"):
        if mode not in r:
            continue
        v = r[mode]
        if v["status"] != "estimated":
            out.append(f"  {mode:7s}   {v['status']}")
            continue
        lo, hi = v["launch_mm_s"]
        out.append(f"  {mode:7s}   launch {lo:.1f} to {hi:.1f}   "
                   f"minimum extra {v['extra_min_mm_s']:.1f}   "
                   f"allowing drift {v['extra_min_allow_drift_mm_s']:.1f}")
    return out


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        files = sorted(args.path.glob("*.json")) if args.path.is_dir() else [args.path]
    except OSError:
        files = []
    rows = []
    for path in files:
        try:
            fields.check(not args.path.is_symlink() and path.is_file() and not path.is_symlink()
                         and path.stat().st_size <= 32_000_000)
            row = inspect(json.loads(path.read_bytes()))
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError):
            row = None
        rows.append(row)
    result = packet(rows)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(NOTICE)
        print("Ball launch and minimum extra local blade speed in mm/s for a 45 mm rise.")
        print("A zero lower bound leaves the required change unresolved.")
        for i, r in enumerate(rows, 1):
            print(*explain(i, r), sep="\n")
        for label in ("primary", "wide"):
            s = result["summary"][label]
            print(f"{label:7s}   estimated {s['estimated']}/{len(rows)}   "
                  f"minimum above 50 on {s['above_50']}   "
                  f"allowing {DRIFT:.0f} mm/s drift on {s['above_50_allow_drift']}")
    return int(not rows or None in rows)


if __name__ == "__main__":
    raise SystemExit(main())
