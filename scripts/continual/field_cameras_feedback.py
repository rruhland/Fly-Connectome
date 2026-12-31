"""CL1954. Diagnostic of initial input conventions, issuing no joint rates."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import field_drops, field_rates
from .field_cameras_score import ROOT, SOURCE, court, cameras, dumps

PLAN = "1a418f60dafe1efc9655123ebdd3e1622d5e0e02eb2812b323f8033a67a4d9ab"
MOTORS = ("desk-195602", "quick-195601")
SEED = 1954091


def passive(files):
    path = SOURCE / "results.json.gz"
    files.append(path)
    source = json.loads(gzip.decompress(path.read_bytes()))["rows"][:6]
    u = np.random.default_rng(SEED).uniform
    params = []
    for i in range(96):
        p = source[i % 6]["rehearsal"]["params"]
        params.append(court.stationary(p, [*u(-.012, .012, 2), u(.195, .248)],
                                       [*u(-.045, .045, 2), 0.], u(-9., 9., 3),
                                       tilt=np.deg2rad(u(-2.5, 2.5))))
    world = court.Court(params)
    samples = world.advance(np.zeros((96, 8, 5)), dense=True)
    return zip(world.start, samples, strict=True)


def reference(history, stamp):
    times = stamp - cameras.SIDE.age_s - np.array([1/30, 0.])
    idx = np.maximum(0, np.searchsorted(history[:, 0], times, side="right")-1)
    gap = np.round(field_drops.Side.project(history[idx])) * (.49/565)
    if np.isfinite(gap).all():
        return gap[1], (gap[1]-gap[0])*30


def measured(blade, radius, prev, frame, read_dt):
    if not all((blade, radius, prev, frame, prev.face, prev.ball, frame.face, frame.ball)):
        return {}
    dt = frame.stamp - prev.stamp
    if not 0 < dt <= .085:
        return {}
    px = frame.face[1]-frame.ball[1]
    delta = px-(prev.face[1]-prev.ball[1])
    estimates = {}
    for label, scale in (("ball", .02/radius), ("blade", .076/blade[2])):
        gap, speed = px*scale, delta*scale/dt
        estimates[label] = (gap, speed)
        estimates[label+"_center"] = (gap+.006, speed)
        estimates[label+"_gravity"] = (gap, speed-.5*dt*9.81)
        if read_dt > 0:
            estimates[label+"_read"] = (gap, delta*scale/read_dt)
    return estimates


def eligible(pair):
    return pair is not None and -.005 < pair[0] < .24 and pair[1] < -.45


def opening(i, start, dense):
    pair = cameras.Cameras(SEED+i)
    warmup = pair.step(start)
    radius = np.median([f.ball[2] for f in warmup if f.ball])
    history = np.vstack((start, dense.reshape(-1, 26)))
    prev, prior_read = warmup[-1], start[court.TIME]
    out, onset = {}, {}
    for j, tick in enumerate(dense, 1):
        batch = pair.step(tick)
        if not batch:
            continue
        t = tick[-1, court.TIME]
        f = batch[-1]
        estimate = measured(pair.blade, radius, prev, f, t-prior_read)
        target = reference(history, f.stamp)
        for k, val in dict(estimate, reference=target).items():
            if eligible(val):
                onset.setdefault(k, j)
        if not out and eligible(target):
            out = dict(reference=target, measured=estimate, read=j)
        prev, prior_read = f, t
    return dict(i=i, onset=onset, **out)


def rate(weights, series):
    gap, speed = np.array(series).T
    zero = np.zeros((len(gap), 3))
    return field_rates.rates(weights[None], zero, zero, zero, zero, gap, speed)


def evaluate():
    plan = ROOT / "FEEDBACK.md"
    if sha256(plan.read_bytes()).hexdigest() != PLAN:
        raise ValueError("Unexpected protocol")
    files = [plan, *(Path("scripts/continual")/name for name in
                    ("field_cameras_feedback.py", "field_cameras_score.py", "field_cameras.py",
                     "field_drops.py", "field_rates.py", "field_court.py", "field_court.cpp",
                     "fast_impact.cpp", "sliding_impact.inc", "desk_cameras.py", "field_receipts.py"))]
    rows = [opening(i, a, b) for i, (a, b) in enumerate(passive(files))]
    valid = [r for r in rows if "reference" in r]
    names = sorted(set().union(*(r["measured"] for r in valid)))
    models = {}
    for name in MOTORS:
        path = ROOT.parent / "cl1956_field_rates" / (name+".npz")
        files.append(path)
        with np.load(path, allow_pickle=False) as data:
            models[name] = data["weights"]
    result = {}
    for key in names:
        matched = [r for r in valid if key in r["measured"]]
        truth = [r["reference"] for r in matched]
        estimates = [r["measured"][key] for r in matched]
        differences = {}
        for name, weights in models.items():
            difference = np.abs(rate(weights, truth)-rate(weights, estimates))
            differences[name] = dict(mae=difference.mean(), altered=np.any(difference > 0, axis=1).sum(),
                                     axes=difference.mean(axis=0))
        gates = np.array([r["onset"].get(key, np.nan)-r["read"] for r in valid])
        result[key] = dict(n=len(matched), mae=np.mean(abs(np.subtract(truth, estimates)), axis=0),
                           earlier=(gates < 0).sum(), later=(gates > 0).sum(), equal=(gates == 0).sum(),
                           missing=np.isnan(gates).sum(), models=differences)
    return dict(trials=len(rows), eligible=len(valid), conditions=result, records=rows,
                pins={str(p): sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print complete results")
    args = parser.parse_args()
    payload = dumps(evaluate())
    if args.json:
        sys.stdout.buffer.write(payload)
    elif gzip.decompress((ROOT / "feedback.json.gz").read_bytes()) != payload:
        raise ValueError("Reference comparison differs")
    else:
        print("Verified optical convention comparison")


if __name__ == "__main__":
    main()
