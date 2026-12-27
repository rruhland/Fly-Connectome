"""Inspect sideways marks in saved Ready v3 drops. Standard library only, Python 3.10+."""
import argparse
from dataclasses import dataclass
import json
from math import hypot, isfinite, radians, sqrt, tan
from pathlib import Path
from statistics import mean, median

NOTICE = ("Saved table images only. Right is positive, in held ball radii. "
          "A low is an image event. Physical contact, camera age and motor response are unknown.")
STAGES = ("grant", "rise", "two", "decline")
AGES = (10, 40, 70)
SHEAR = tan(radians(8))


def check(ok):
    if not ok:
        raise ValueError("Inconsistent Ready measurements")


def number(x):
    check(type(x) in (int, float) and isfinite(x) and abs(x) < 1e12)
    return float(x)


def center(x, n):
    if x is None:
        return None
    check(isinstance(x, list) and len(x) == n)
    v = tuple(map(number, x))
    check(max(map(abs, v)) < 4096 and (n == 2 or 0 < v[2] < 512))
    return v


def read(data):
    check(isinstance(data, dict) and data["version"] == 3 and data["summary"]["demo"] is False)
    active = number(data["active"])
    survey = center(data["survey"]["blade"], 3)
    check(survey and 45 < survey[2] < 178)
    processed = {}
    for stamp, finish, _ in data.get("table_processing", []):
        t = number(stamp)
        check(t not in processed)
        processed[t] = number(finish)
    samples, marks = data["samples"], data["marks"]
    check(isinstance(samples, list) and isinstance(marks, list) and 0 < len(samples) <= 10000)
    check(all(isinstance(r, dict) for r in samples))
    points = "point" in samples[0]
    out = []
    for sample, entry in zip(samples, marks, strict=True):
        check(("point" in sample) == points)
        t, at = number(sample["stamp"]), number(sample["sampled"])
        check(t <= processed.get(t, t) <= at)
        check(not out or (out[-1][0] < t-active and out[-1][1] <= at-active))
        check(isinstance(entry, list) and len(entry) == 3)
        valid = not points or sample["point"] is not None
        if valid and points:
            v = sample["point"]
            check(isinstance(v,list) and len(v) == 3)
            tuple(map(number, v))
        out.append((t-active, at-active, center(entry[0], 2), center(entry[1], 3), valid))
    check(any(r[1] == 0. for r in out))
    return [r for r in out if -.9 <= r[1] <= .85], survey, points


def held(frames, survey):
    x, y, width = survey
    for i in range(len(frames)-4):
        run = frames[i:i+5]
        if run[-1][1] >= 0.:
            break
        if any(f is None or b is None for _, _, f, b, _ in run):
            continue
        if any(q[0]-p[0] > .085 for p,q in zip(run,run[1:])):
            continue
        radius = median(b[2] for _,_,_,b,_ in run)
        if not .12*width < radius < .50*width:
            continue
        if any(hypot(f[0]-x,f[1]-y) > max(.12*width,10.) or abs(b[0]-f[0]) >= .75*width
               for _,_,f,b,_ in run):
            continue
        if any(max(v)-min(v) >= .18*radius for v in zip(*(m[3][:2] for m in run))):
            continue
        if median(r[2][1] for r in run)-median(r[3][1] for r in run) > 4*radius:
            return radius
    return None


@dataclass(frozen=True)
class Mark:
    stamp: float
    read: float
    g: float
    x: float


def coordinates(frames, radius):
    return [Mark(1000*t, 1000*read, (face[1]-ball[1])/radius, (ball[0]-face[0])/radius)
            for t,read,face,ball,ok in frames if read >= 0 and ok and face and ball
            and .65 < ball[2]/radius < 1.45]


def arrival(arc):
    # Fit g(t) = h + v*t - gravity*t*t/2 around the average stamp.
    center_ms = mean(p.stamp for p in arc)
    times = [p.stamp-center_ms for p in arc]
    gravity = .00981/20
    height = [p.g+gravity*t*t/2 for p,t in zip(arc,times)]
    h = mean(height)
    v = sum(t*(y-h) for t,y in zip(times,height))/sum(t*t for t in times)
    disc = v*v+2*gravity*(h-arc[0].g)
    return None if disc < 0. else center_ms+(v+sqrt(disc))/gravity


def project(arc, target=None):
    a, b = arc[0], arc[-1]
    f = 0. if target is None else (target-b.stamp)/(b.stamp-a.stamp)
    x = b.x+f*(b.x-a.x)
    noise = .10*(abs(1+f)+abs(f))
    wide = noise+SHEAR*abs(b.g+f*(b.g-a.g))
    return dict(read_ms=b.read, stamp_ms=b.stamp, offset=x, noise=noise, wide=wide,
                stable=abs(x)>wide)


def analyze(marks):
    forecast = dict.fromkeys(STAGES)
    if not marks or marks[0].read != 0:
        return forecast, None
    forecast["grant"] = project([p for p in marks if p.read == 0][-1:])
    lows = [i for i in range(1,len(marks)-1)
            if marks[i].g < min(3.8, marks[i-1].g, marks[i+1].g)]
    target = None
    if len(lows) >= 2:
        j = lows[1]
        target = project([marks[j]])
        target.update(confirm_ms=marks[j+1].read, drift=marks[j].x-marks[lows[0]].x)
    if lows:
        i = lows[0]
        arc = [marks[i]]
        for q in marks[i+1:]:
            if q.stamp-arc[-1].stamp > 85.:
                break
            arc.append(q)
            if len(arc)==2:
                forecast["rise"] = project(arc, arc[0].stamp+250.)
            elif len(arc)==3 or q.g < arc[-2].g:
                t = arrival(arc)
                if t is None and q.g < arc[-2].g:
                    break
                if t is not None:
                    item = project(arc,t)
                    if len(arc)==3:
                        forecast["two"] = item
                    if q.g < arc[-2].g:
                        forecast["decline"] = item
                        break
    if target:
        for c in forecast.values():
            if c:
                lead = target["stamp_ms"]-c["read_ms"]
                c.update(lead_ms=[lead-age for age in AGES], same_side=c["offset"]*target["offset"]>0)
    return forecast, target


def inspect(data):
    frames, survey, points = read(data)
    radius = held(frames, survey)
    marks = coordinates(frames, radius) if radius else []
    forecast, target = analyze(marks)
    return dict(point_check=points, scale_px=radius, usable=len(marks), forecast=forecast,
                target=target)


def summary(rows):
    valid = [r for r in rows if r]
    labeled = [r for r in valid if r["target"]]
    out = dict(files=len(rows), valid=len(valid), labeled=len(labeled),
               left=sum(r["target"]["offset"]<0 for r in labeled),
               right=sum(r["target"]["offset"]>0 for r in labeled), stages={})
    for k in STAGES:
        comparisons = [(r["forecast"][k],r["target"]) for r in labeled if r["forecast"][k]]
        early = [(c,y) for c,y in comparisons if c["lead_ms"][1] >= 100.]
        firm = [c for c,y in early if c["stable"] and y["stable"]]
        out["stages"][k] = dict(comparable=len(comparisons), early=len(early),
            same=sum(c["same_side"] for c,_ in early), stable=len(firm),
            stable_same=sum(c["same_side"] for c in firm))
    return out


def interval(c):
    return (f"{c['offset']:+.2f}   +/-{c['noise']:.2f}   +/-{c['wide']:.2f}   "
            f"{'one side' if c['stable'] else 'uncertain'}")


def explain(i,r):
    if not r:
        return [f"Drop {i}   Unreadable, unsupported or inconsistent record"]
    mask = "point check" if r["point_check"] else "no point field"
    out = [f"Drop {i}   {mask}   {r['usable']} usable marks"]
    if r["scale_px"] is None:
        return out+["  Missing steady scale before activation"]
    if r["forecast"]["grant"] is None:
        return out+["  No usable activation mark"]
    target = r["target"]
    out.append("  Second low   " + (f"{interval(target)}   drift {target['drift']:+.2f}"
                                     if target else "unconfirmed"))
    for k,c in r["forecast"].items():
        if c is None:
            out.append(f"  {k:8s}   unavailable")
            continue
        lead = "  ".join(f"{v:.1f}" for v in c.get("lead_ms", [])) or "unknown"
        out.append(f"  {k:8s}   read {c['read_ms']:5.1f} ms   {interval(c)}   lead {lead}")
    return out


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    try:
        files = sorted(options.path.glob("*.json")) if options.path.is_dir() else [options.path]
    except OSError:
        files = []
    rows = []
    for p in files:
        try:
            check(not options.path.is_symlink() and p.is_file() and not p.is_symlink()
                  and p.stat().st_size <= 32_000_000)
            result = inspect(json.loads(p.read_bytes()))
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            result = None
        rows.append(result)
    s = summary(rows)
    if options.json:
        print(json.dumps(dict(notice=NOTICE, ages_ms=AGES, summary=s, drops=rows),allow_nan=False))
    else:
        print(NOTICE)
        print("Offset   +/-image error   +/-with axis error   sign under both")
        print("Lead in ms to the later visible low assuming 10, 40 and 70 ms of image age")
        for i,row in enumerate(rows,1):
            print(*explain(i,row),sep="\n")
        print(f"Second low observed in {s['labeled']}/{s['files']}   left {s['left']}   right {s['right']}")
        print("Side agreements at 100+ ms lead assuming 40 ms age   all and both signs stable")
        for k,v in s["stages"].items():
            print(f"  {k:8s}   {v['same']}/{v['early']}   stable {v['stable_same']}/{v['stable']}")
    return int(not rows or None in rows)


if __name__ == "__main__":
    raise SystemExit(main())
