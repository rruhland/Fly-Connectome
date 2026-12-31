"""CL1954. Desk 65 timing and size check, and matched CL1953 image observations."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from . import field_cameras as cameras
from . import field_court as court

ROOT = Path("artifacts/cl1954_field_cameras")
SOURCE = Path("artifacts/cl1938_steady_sessions")
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"
DIGEST = "a7e384daead46b4610fbd3bc2dbfeda9fc7d6a2a8bd225dc283c314d50ecdce8"
PLAN = "2dbc078edcc340f5c7988ce1690ebee142b57c94cd241b7dcfabe0d47e73ed97"
RIGS = dict(ordinary=cameras.optics.Rig(),
            moved=cameras.optics.Rig(table_at=(.543, .014, .201), table_aim=(-1., .06, -.162),
                                     table_f=510., wrist_at=(.011, -.173, .047),
                                     wrist_aim=(.05, 1., .41), wrist_f=264.))


def percentile(values):
    return np.percentile(values, [0, 50, 95, 100]).tolist() if len(values) else None


def desk():
    raw = subprocess.check_output(["git", "show", DESK])
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected optical archive")
    rows = list(csv.DictReader(StringIO(raw.decode("utf8"))))
    data, periods, ages = [], [], []
    for i in range(51, 59):
        group = [r for r in rows if int(r["id"]) == i]
        for k, r in enumerate(group):
            read = float(r["read_ms"])
            ages.append(read-float(r["frame_ms"]))
            if not k:
                continue
            prev = group[k-1]
            dt = float(r["frame_ms"])-float(prev["frame_ms"])
            periods.append(dt)
            if r["gap_r"] and prev["gap_r"] and r["ball_radius_ratio"]:
                x = max(0., float(prev["gap_r"])-float(r["gap_r"]))*31./dt
                data.append([i, read, x, float(r["ball_radius_ratio"])])
    ids, read, x, y = np.array(data).T
    early = (read >= 0) & (read < 150)
    fit = early & (ids < 55)
    coefficient = x[fit] @ (y[fit]-1) / (x[fit] @ x[fit])
    if abs(coefficient-cameras.CLOSING) > 1.e-12:
        raise ValueError("Size fit changed")
    def score(test):
        prediction = 1 + coefficient*x[test]
        actual, estimated = y[test] > 1.45, prediction > 1.45
        return dict(n=test.sum(), raw_mae=np.mean(abs(y[test]-1)),
                    fitted_mae=np.mean(abs(y[test]-prediction)),
                    observed_ids=sorted(set(ids[test][actual].astype(int))),
                    predicted_ids=sorted(set(ids[test][estimated].astype(int))),
                    enlarged=actual.sum(), misses=(actual & ~estimated).sum(),
                    extras=(estimated & ~actual).sum())
    return dict(n=len(rows), period_ms=percentile(periods), lag_ms=percentile(ages),
                long=(np.array(periods) > 40).sum(), wrist=sum(int(r["wrist"]) for r in rows),
                missing=sum(not r["ball_radius_ratio"] for r in rows), coefficient=coefficient,
                training=score(fit), later=score(early & ~fit),
                outside=score(~early & (ids >= 55)))


def traces(files):
    path = SOURCE / "results.json.gz"
    files.append(path)
    records = json.loads(gzip.decompress(path.read_bytes()))["rows"][:6]
    params, movements, labels = [], [], []
    for rec in records:
        path, = (SOURCE / "rehearsal" / rec["panel"]).glob(f"*-{rec['i']}.json.gz")
        files.append(path)
        film, = json.loads(gzip.decompress(path.read_bytes()))
        counts = np.array([r["issued"] for r in film["trace"][16:]])/(360./4096)
        np.testing.assert_allclose(counts, np.rint(counts), atol=1.e-12, rtol=0.)
        movements.append(np.rint(counts))
        params.append(court.config(rec["rehearsal"]["params"]))
        labels.append(f"{rec['panel']}-{rec['i']}")
    world = court.Court(params)
    dense = world.advance(movements, dense=True)
    for j, name in enumerate(labels):
        yield name, world.start[j], dense[j]
    stationary = np.broadcast_to(world.start[0], dense[0].shape).copy()
    stationary[:, :, court.TIME] = dense[0, :, :, court.TIME]
    yield "held", world.start[0], stationary


def play(start, dense, mode, seed, rig):
    side = cameras.SIDE if mode != "size_off" else replace(cameras.SIDE, closing=0.)
    clock = perf_counter()
    pair = cameras.Cameras(seed, mode="mjpg" if mode == "mjpg" else "proxy", side=side, rig=rig)
    held = pair.step(start)
    startup = perf_counter()-clock
    data, times = [], []
    for interval in dense:
        t0 = perf_counter()
        batch = pair.step(interval)
        times.append(1000*(perf_counter()-t0))
        now = interval[-1, court.TIME]
        for f in batch:
            if not (f.stamp <= f.processed <= now
                    and (f.wrist is None or f.wrist_stamp <= f.wrist_processed <= now)):
                raise ValueError("Clock violation")
            data.append(dict(now=now, **asdict(f)))
    marks = [f.ball[2] for f in held if f.ball]
    radius = np.median(marks) if marks else None
    return (dict(blade=pair.blade, held_frames=len(held), held_radius=radius, frames=data),
            dict(start_ms=startup*1000, ms=times))


def compare(records, mode):
    source = [r["mjpg"] for r in records]
    candidate = [r[mode] for r in records]
    pairs = []
    sizes = []
    for x, y in zip(source, candidate, strict=True):
        for a, b in zip(x["frames"], y["frames"], strict=True):
            if any(a[k] != b[k] for k in ("now", "stamp", "processed")):
                raise ValueError("The two side clocks differ")
            pairs.append((a, b))
            if a["ball"] and b["ball"] and x["held_radius"] and y["held_radius"]:
                sizes.append((a["ball"][2]/x["held_radius"], b["ball"][2]/y["held_radius"]))
    sizes = np.array(sizes).reshape(-1, 2)
    def metric(name):
        p = [(x[name], y[name]) for x, y in pairs]
        common = [(a, b) for a, b in p if a and b]
        diffs = np.array([np.subtract(a, b) for a, b in common]).reshape(-1, 2 if name == "face" else 3)
        errs = np.linalg.norm(diffs[:, :2], axis=1)
        return dict(n=len(common), missed=sum(a is not None and b is None for a, b in p),
                    extra=sum(a is None and b is not None for a, b in p),
                    agreement=np.mean([(a is None) == (b is None) for a, b in p]),
                    distance_px=percentile(errs),
                    radius_px=percentile(abs(diffs[:, 2])) if name != "face" else None)
    marks = {k: metric(k) for k in ("ball", "wrist", "face")}
    return dict(frames=len(pairs), registration=[sum(r["blade"] is not None for r in group)
                for group in (source, candidate)], **marks,
                proxy_screen=bool(all(marks[k]["distance_px"] and marks[k]["distance_px"][1] < limit
                                      for k, limit in (("ball", 5), ("face", 5), ("wrist", 10)))
                                  and marks["ball"]["agreement"] >= .90),
                common_large=(sizes > 1.45).sum(axis=0), radius_mae=np.mean(abs(sizes[:, 1]-sizes[:, 0]))
                if len(sizes) else None,
                repeat=[sum(a[k]["wrist_repeated"] for a in pairs) for k in range(2)],
                lag_ms=percentile([1000*(a["now"]-a["stamp"]) for a, _ in pairs]),
                exposure_to_read_ms=percentile([1000*(a["now"]-a["stamp"]+cameras.SIDE.age_s)
                                                for a, _ in pairs]),
                period_ms=percentile([1000*dt for r in source
                                      for dt in np.diff([f["stamp"] for f in r["frames"]])]))


def evaluate():
    import cv2
    cv2.setNumThreads(1)
    plan = ROOT / "PROTOCOL.md"
    if sha256(plan.read_bytes()).hexdigest() != PLAN:
        raise ValueError("Unexpected study plan")
    files = [plan, *(Path("scripts/continual")/name for name in
                     ("field_cameras_score.py", "field_cameras.py", "field_court.py", "field_court.cpp",
                      "fast_impact.cpp", "sliding_impact.inc", "desk_cameras.py", "desk_marks.py",
                      "field_receipts.py"))]
    audit = desk()
    rows, costs = [], {k: [] for k in ("proxy", "size_off", "mjpg")}
    for j, (tag, start, dense) in enumerate(traces(files)):
        for label, rig in RIGS.items():
            entry = dict(lane=tag, view=label, seed=195401+j)
            for mode in costs:
                entry[mode], timing = play(start, dense, mode, entry["seed"], rig)
                costs[mode].append(timing)
            rows.append(entry)
    scores = {}
    for key in RIGS:
        subset = [r for r in rows if r["view"] == key]
        scores[key] = dict(moving=compare(subset[:-1], "proxy"), held=compare(subset[-1:], "proxy"),
                           no_size=compare(subset[:-1], "size_off"))
    report = dict(desk=audit, scores=scores, pins={str(p): sha256(p.read_bytes()).hexdigest()
                  for p in files} | {DESK: DIGEST}, numpy=np.__version__, cv2=cv2.__version__)
    benchmark = {k: dict(warmup_ms=percentile([v["start_ms"] for v in t]),
                         tick_ms=percentile([dt for v in t for dt in v["ms"]]),
                         over_30hz=sum(dt > 1000/30 for v in t for dt in v["ms"]),
                         ticks=sum(len(v["ms"]) for v in t)) for k, t in costs.items()}
    return report, rows, benchmark


def dumps(data):
    return json.dumps(data, allow_nan=False, default=lambda a: a.tolist(),
                      sort_keys=True, separators=(",", ":")).encode() + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print all frames and scores")
    args = parser.parse_args()
    report, rows, benchmark = evaluate()
    if args.json:
        sys.stdout.buffer.write(dumps(dict(report=report, rows=rows, benchmark=benchmark)))
    else:
        if ((ROOT / "summary.json").read_bytes() != dumps(report) or
                gzip.decompress((ROOT / "frames.json.gz").read_bytes()) != dumps(rows)):
            raise ValueError("Replay differs")
        print("Verified cameras, paired frames, availability and calibrated response")
        print(dumps(benchmark).decode().strip())


if __name__ == "__main__":
    main()
