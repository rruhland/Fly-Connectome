"""CL1978. Offline paired changes to the arm, contact and release. No motion interface."""
from dataclasses import replace
from functools import lru_cache
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import field_court as court, field_drops as drops, field_rates_score as audit

ROOT = Path("artifacts/cl1978_desk_physics")
GRID = Path("artifacts/cl1538_arrival_posture/poses.json.gz")
PILOT = ("base", "reach", "loaded", "reach_loaded", "elastic", "high", "level",
         "center", "center_level", "rigid", "faster")


@lru_cache(maxsize=1)
def geometry():
    source = json.loads(gzip.decompress(GRID.read_bytes()))
    rows = source["rows"]
    old = rows[0]
    new = max((r for r in rows if r["usable"] and r["q"][0] == old["q"][0]
               and np.linalg.norm(r["center"]) <= .070 and abs(r["center"][2]) <= .025),
              key=lambda r: sum(r["lever"]))
    keys = ("q", "center", "lever", "torque", "load", "clearance", "tilt")
    cap = np.array(source["rated"])[1:4]
    def margin(r):
        return cap - abs(np.array(r["torque"])[1:4])
    factor = margin(new)/margin(old)
    return dict(base={k: old[k] for k in keys}, reach={k: new[k] for k in keys},
                ratio=factor.tolist(), cap=cap.tolist())


def transient(params, *, load=False, advance=0.):
    """Transform all three signed step responses, preserving common final gain."""
    x = params.copy()
    p = np.repeat(x[:, None, 31:58].reshape(-1, 1, 3, 9), 3, axis=1)
    p[:, 1:, :, :8] += x[:, 144:].reshape(-1, 2, 3, 8)
    if advance:
        p[..., :-1] += advance*np.diff(p, axis=-1)
    if load:
        ratio = np.array(geometry()["ratio"])[None, None, :, None]
        # Stress only. Interpolate a one-read delay by the lost headroom
        # fraction, then reduce joint gain by the same relative amount.
        last = np.concatenate([np.zeros_like(p[..., :1]), p[..., :-1]], axis=-1)
        p[..., :-1] += (1.-ratio)*(last[..., :-1]-p[..., :-1])
        p *= ratio
    x[:, 31:58] = p[:, 0].reshape(len(p), -1)
    x[:, 144:] = (p[:, 1:, :, :8]-p[:, :1, :, :8]).reshape(len(p), -1)
    return x


def modify(params, name):
    """Same stationary, centered coordinate convention as CL1956."""
    if name not in PILOT:
        raise ValueError(name)
    a = params.copy()
    if name == "elastic":
        a[:, 109] += .12
    if name == "high":
        a[:, 117] += .04
    if name in ("center", "center_level"):
        a[:, 115:117] = a[:, 118:120] = a[:, 138:141] = 0.
    if name == "rigid":
        a[:, [130, 135]] = 0.
    if name in ("reach", "reach_loaded", "level", "center_level"):
        if name.startswith("reach"):
            a[:, :5] = geometry()["reach"]["q"]
        else:
            a[:, 108] = 0.
        for p in a:
            p[121:124] = court.stationary(p, p[115:118])[121:124]
    if name == "faster":
        a = transient(a, advance=.2)
    if name in ("loaded", "reach_loaded"):
        a = transient(a, load=True)
    return a


def weights(motor):
    return np.load(audit.MOTORS[motor])["weights"]


def fast(group, w):
    _, (dense, u, active, *_) = audit.train.play(group, w, trace=True)
    world = court.Court(group.params)
    nominal = world.advance(u)
    np.testing.assert_array_equal(dense[:, :, -1, court.Q], nominal[:, :, court.Q])
    extra = world.advance(np.repeat(u[:, -1:], 15, axis=1))
    return audit.measured(dense, u, active, extra)


def pair(left, right):
    """Gains/losses going left to right. Keep both all attempts and matched motion."""
    def change(key, threshold):
        a, b = (np.array([r[key] >= threshold for r in s]) for s in (left, right))
        return [int((~a & b).sum()), int((a & ~b).sum())]
    out = {key: [change(key, j) for j in (1, 2, 3, 4, 8)] for key in ("power", "strict")}
    for label in ("issued", "measured"):
        a, b = (np.array([r[label] for r in s]) for s in (left, right))
        ok = (a[:, 0] > 0.) & (abs(b[:, 0]-a[:, 0]) <= .1*a[:, 0])
        out[label] = dict(n=int(ok.sum()), means=[m[ok].mean(axis=0).tolist()
                                                   for m in (a, b)] if ok.any() else None)
    return out


def store(path, data):
    with (ROOT/path).open("xb") as f:
        enc = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write(gzip.compress(enc.encode(), mtime=0))


def pilot():
    t0 = process_time()
    seed = 197801
    base = drops.draw(np.random.default_rng(seed), 192, 60, "desk")
    rows, stats, changes = {}, {}, {}
    for motor in ("desk", "broad"):
        rows[motor], stats[motor], changes[motor] = {}, {}, {}
        for tag in PILOT:
            group = replace(base, params=modify(base.params, tag))
            data = fast(group, weights(motor))
            rows[motor][tag] = data
            stats[motor][tag] = s = audit.summary(data)
            changes[motor][tag] = pair(rows[motor]["base"], data)
            print(motor, tag, s["armed"], s["runs"], s["strict"], s["powers"],
                  np.round(s["measured"], 2), round(s["coast"], 2), flush=True)
    store("pilot.json.gz", dict(geometry=geometry(), rows=rows, summary=stats, paired=changes,
                                seed=seed, cpu=process_time()-t0))


if __name__ == "__main__":
    pilot()
