"""CL1470. Read-only comparison of first and second optical flight cues."""
import csv
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import process_time

from . import handle_reach

ROOT = Path("artifacts/cl1470_desk_impulse")
ARCHIVE = Path("artifacts/cl1442_renew_motion")
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/"
# From blade_learning.TANGENT, mm/deg. Sign relative to Desk image is unknown.
TANGENT = (3.963492, 1.969584, -.030927)


class Marks:
    """Time in seconds, coordinates in metres, vertical positive up."""
    def __init__(self):
        self.last = self.previous = None

    def observe(self, t, point):
        if not isfinite(t) or self.last is not None and t <= self.last:
            raise ValueError("Expected increasing frame stamps")
        self.last = t
        last = self.previous
        self.previous = None
        if point is None:
            return
        y, z = point
        if not all(map(isfinite, point)):
            raise ValueError("Invalid point")
        self.previous = (t, z)
        if last and t-last[0] <= .085:
            return dict(t=t+.5, y=y, z=z, vz=(z-last[1])/(t-last[0]))


def position(samples, at, now):
    """Reconstruct relative blade travel in mm using already received readings."""
    if at <= 0:
        return 0., 0.
    for (t,y,z), (u,b,c) in zip(samples, samples[1:]):
        if t <= at <= u and u <= now:
            w = (at-t)/(u-t)
            return y+w*(b-y), z+w*(c-z)
    raise ValueError("Missing bracket by consuming read")


def desk_stream(frames, joints, flag="point", age=None, sign=1):
    samples = []
    for r in joints:
        y = sum(a*float(r["enc_"+k+"_deg"]) for a,k in zip(TANGENT, ("shoulder","elbow","wrist")))
        samples.append((float(r["read_ms"]), y, float(r["lift_mm"])))
    clocks = {s[0] for s in samples}
    marks = Marks()
    for r in frames:
        t, now = float(r["frame_ms"]), float(r["read_ms"])
        if t > now or now >= 0 and now not in clocks:
            raise ValueError("Unknown read")
        point = None
        ok = flag == "all" or r["point"] == "1" and r[flag] == "1"
        if ok and r["dx_r"] and r["gap_r"] and .5 < float(r["ball_radius_ratio"] or 0) < 1.85:
            y, z = (0., 0.) if age is None else position(samples, t-age, now)
            point = (.020*float(r["dx_r"])+sign*.001*y, .020*float(r["gap_r"])+.001*z)
        yield now*.001, now >= 0, [marks.observe(t*.001, point)]


def windows(marks):
    """List the CL1469 fit windows to explain missing results."""
    falling, arcs = False, []
    for m in marks:
        if not m:
            continue
        if m["vz"] < -.28:
            falling = True
        if falling and m["vz"] > .28:
            if len(arcs) == 2:
                break
            arcs.append([])
            falling = False
        if arcs and (not arcs[-1] or m["t"]-arcs[-1][0] <= .125):
            arcs[-1].append(m["t"])
    return [[round(1000*(t-.5), 4) for t in arc] for arc in arcs]


def recorded(frames, joints, change, **options):
    stream = list(desk_stream(frames, joints, **options))
    marks = [m for _, active, batch in stream if active for m in batch if m]
    return dict(n=len(marks), first=handle_reach.read_arc(stream) is not None,
                delta=change(marks), windows_ms=windows(marks))


def compare(row, change):
    """Check reconstruction of every fixed packet before changing the reference."""
    frames = iter(row["detections"])
    setup, fixed, moving = [], Marks(), Marks()
    lock = None
    a, b = [], []
    for sample in row["trace"]:
        now = sample["obs"]["now"]
        for mark in sample["obs"]["samples"]:
            d = next(frames)
            t = d["gate"]["stamp"]
            ball, face, w = d["ball"], d["face"], d["wrist"]
            if lock is None:
                if (ball and face and w and w["ball"] and now-w["stamp"] <= .068
                        and abs(ball[0]-face[0]) < .75*face[2]):
                    setup.append((*face[:2],ball[2]))
                    if len(setup) == 5:
                        lock = tuple(map(median, zip(*setup)))
                else:
                    setup.clear()
                assert mark is None
                continue
            u,v,r = lock
            visible = ball and .5*r < ball[2] < 1.85*r
            p = fixed.observe(t, (.020*(ball[0]-u)/r, .020*(v-ball[1])/r) if visible else None)
            q = moving.observe(t, (.020*(ball[0]-face[0])/r, .020*(face[1]-ball[1])/r)
                               if visible and face else None)
            assert (p is None) == (mark is None)
            if p:
                assert all(isclose(p[k], mark[k], abs_tol=1e-10) for k in p)
            if sample["started"] and not sample["stopped"]:
                a.append(mark)
                b.append(q)
    assert next(frames, None) is None
    return dict(seed=row["seed"], held=row["level"] is None,
                active=len(a), fixed=change(a), moving=change(b))


def summary(rows):
    both = [(r["fixed"],r["moving"]) for r in rows if None not in (r["fixed"],r["moving"])]
    return dict(drops=sum(not r["held"] for r in rows), held=sum(r["held"] for r in rows),
                held_signals=sum(r["held"] and (r["fixed"] is not None or r["moving"] is not None)
                                 for r in rows),
                fixed=sum(r["fixed"] is not None for r in rows),
                moving=sum(r["moving"] is not None for r in rows),
                shared=len(both), same_sign=sum(a*b > 0 for a,b in both),
                mean_absolute_error=mean(abs(a-b) for a,b in both) if both else None)


def main():
    # Only the offline comparison imports the original experiment adapter.
    from .second_impulse import change
    start = process_time()
    pins = {}
    def pin(path):
        raw = path.read_bytes()
        pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(raw).hexdigest()
        return raw

    def desk(name):
        path = DESK+name+".csv"
        raw = subprocess.check_output(["git", "show", path])
        pins[path] = sha256(raw).hexdigest()
        return list(csv.DictReader(raw.decode().splitlines()))

    for path in (Path(__file__), Path(handle_reach.__file__), ROOT/"PROTOCOL.md",
                 Path("scripts/continual/second_impulse.py"), Path("scripts/continual/blade_learning.py"),
                 Path("scripts/continual/flexible_desk.py")):
        pin(path)
    frames, joints = desk("optical"), desk("readings")
    desk_results = {}
    cases = {k:dict(flag=k) for k in ("point", "all", "retained", "wrist")}
    cases.update({str(k):dict(age=k) for k in (20, 40, 60)})
    cases["opposite40"] = dict(age=40, sign=-1)
    for name, options in cases.items():
        rows = []
        for i in range(51, 59):
            f, j = ([r for r in data if r["id"] == str(i)] for data in (frames, joints))
            rows.append(dict(id=i, **recorded(f,j,change,**options)))
        desk_results[name] = dict(packets=sum(r["n"] for r in rows), first=sum(r["first"] for r in rows),
                                  usable=sum(r["delta"] is not None for r in rows), rows=rows)
        print(name, desk_results[name]["packets"], desk_results[name]["first"],
              [None if r["delta"] is None else round(r["delta"],4) for r in rows])
    expected = json.loads(pin(ARCHIVE/"results.json"))["pins"]
    panels = {}
    for name in ("cl1420", "cl1434"):
        rows = []
        for g in range(4):
            path = ARCHIVE/name/f"vision/local/part-{g}.json.gz"
            data = pin(path)
            assert pins[str(path)] == expected[str(path)]
            rows.extend(compare(row, change) for row in json.loads(gzip.decompress(data)))
        assert len(rows) == 36
        panels[name] = dict(summary=summary(rows), rows=rows)
        print(name, panels[name]["summary"])
    result = dict(desk=desk_results, panels=panels, cpu=process_time()-start, pins=pins)
    print("CPU", result["cpu"])
    if sys.argv[1:] == ["--verify"]:
        old = json.loads((ROOT/"results.json").read_text())
        assert dict(result, cpu=old["cpu"]) == old
    elif sys.argv[1:]:
        raise SystemExit("Expected --verify or no arguments")
    else:
        with (ROOT/"results.json").open("x") as output:
            json.dump(result, output, indent=1, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
