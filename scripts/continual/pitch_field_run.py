"""CL2031. Responsive simulation only. Each group and actuator gets new memories."""
from contextlib import nullcontext
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import pitch_echo_panel as echo, pitch_field as score
from .pitch_echo_panel import delivery, live
from . import field_court as c, field_cameras as cameras

ROOT = Path("artifacts/cl2031_pitch_field")
STATIC = echo.ROOT / "static.npz"
PLAN = ROOT / "PROTOCOL.md"
GROUPS = 16
OFFERS = 8
BODIES = ("same", "early", "late", "desk")
MOTORS = ("stock", "static")
ROLES = tuple(m+"_"+k for m in MOTORS for k in ("online", "frozen", "wrong"))
STUDY = 203100


def locked():
    for path, expected in (
        (STATIC, "0a58fa658895616605e9e7d7bc869bbe01fe6abfa84eb3c51cbf1d93c3399764"),
        (PLAN, "595125926bfb2acbf0957c0cc5ec89b4e7d5c9305f331acab9c1808661f66f8f"),
        (delivery.fit.FIT, "2f763f64350643fa35663f8f2ddccc15eb4e358673a3bd09e1187eb0755a4644")):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected study input")


def room(i, body):
    seed = STUDY+i
    label = delivery.GROUPS[i % 4]
    p = delivery.worlds.earlier.make(np.random.default_rng(seed), label, OFFERS)
    if body != "desk":
        p[:, 106] = 0.
    return p


def lenses(i, j):
    """Vary both the installation and actual exposure phase. B has added timing skew."""
    moved = j in (4, 5)
    scene = (STUDY+i)*100 + (50 if moved else 0)
    model = live.s.view(scene, True, "proxy")
    side, wrist = model._streams
    r = np.random.default_rng(scene+25)
    rig = replace(side.rig, wrist_at=(r.uniform(-.012, .012), r.uniform(-.202, -.173),
                                     r.uniform(.038, .052)))
    table = replace(side.cfg, jitter_s=.0025 if moved else .0015,
                    closing=cameras.CLOSING, noise_px=1.2 if moved else .6,
                    age_s=.060 if moved else side.cfg.age_s)
    hand = replace(wrist.cfg, jitter_s=.002 if moved else .001, noise_px=.9 if moved else .5,
                   age_s=.034 if moved else wrist.cfg.age_s)
    return cameras.Cameras((STUDY+i)*100+j, side=table, wrist=hand, rig=rig)


def audit(p, law, row, dense):
    """Independent full replay of the tape and 500 ms held-reference continuation."""
    u = np.asarray(row["command"], float)[None]
    arm = c.Court(p) if law is None else delivery.sim.Court(p, law)
    witness = arm.advance(u, dense=True)
    np.testing.assert_array_equal(dense, witness)
    assert c.contacts(witness).tolist() == row["hits"]
    end = row["end"]
    valid = dense[0, :end]
    hits = c.contacts(valid)
    heights = score.common_heights(valid, c)
    row["clearance"] = heights
    row["combined"] = score.streak(hits, heights, .045)
    row["combined50"] = score.streak(hits, heights, .050)
    assert row["combined50"] <= row["combined"] <= row["power"]
    assert row["combined50"] <= row["strict"]
    extra = arm.advance(np.repeat(u[:, -1:], 15, axis=1))
    q = np.concatenate((np.zeros((1, 1, 5)), dense[:, :, -1, c.Q], extra[:, :, c.Q]), axis=1)
    held = q[0, end:end+16]
    row["held_axes"] = np.abs(np.diff(held, axis=0)).sum(axis=0).tolist()
    np.testing.assert_allclose(np.linalg.norm(np.diff(held, axis=0), axis=1).sum(), row["coast"])
    start = row["start"]
    if end-start >= 15:
        row["early"] = live.s.audit.motion(q[:, start:start+16])[0].tolist()
    row["observed_pitch"] = q[0, :, 1:4].tolist()


def episode(p, law, i, j, weights, state, static):
    params, cues = live.coefficients("side")
    actor = (live.Perturbed if static is None else echo.Echo)(
        weights, params, state, cues=cues, empty=None)
    if static is not None:
        actor.attach(static, False)
    actor.noise = 0.
    actor.vision = live.replay.Optics("paired")
    view = live.Camera(lenses(i, j), actor)
    backend = (nullcontext() if law is None else
               patch.object(live.s, "c", delivery.Apparatus(law)))
    with backend:
        row, log, dense = live.s.run(p, actor, view, details=True)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    audit(p, law, row, dense)
    return row


def experiment(body, static, law):
    t0 = process_time()
    settings = [room(i, body) for i in range(GROUPS)]
    actors = {k: [live.prior.player("curve") for _ in settings] for k in ROLES}
    histories = {k: [] for k in ROLES}
    count = 0
    for j in range(OFFERS):
        batch = {k: [] for k in ROLES}
        for i, setup in enumerate(settings):
            cache = {}
            for k in ROLES:
                actor = actors[k][i]
                motor = k.split("_")[0]
                w, state = actor.weights(), actor.estimate().values()
                token = motor, w.tobytes(), state.tobytes()
                if token not in cache:
                    cache[token] = episode(setup[j], law, i, j, w, state,
                                           static if motor == "static" else None)
                    count += 1
                batch[k].append(dict(cache[token], before=actor.save(), i=i, j=j))
            for motor in MOTORS:
                if j == 0:
                    assert batch[motor+"_online"][-1] == batch[motor+"_frozen"][-1]
                    assert batch[motor+"_online"][-1] == batch[motor+"_wrong"][-1]
            assert len({(v["start"], v["registered"]) for v in cache.values()}) == 1
        for k, rows in batch.items():
            rotate = score.rotate(rows)
            for i, row in enumerate(rows):
                source = i if k.endswith("_online") else rotate.get(i) if k.endswith("_wrong") else None
                if source is not None:
                    # Only the prior public record enters the learning interface.
                    actor = live.prior.advance(actors[k][i], {"reading": rows[source]["reading"]})
                    actors[k][i] = actor
                row.update(after=actors[k][i].save(), source=source)
            histories[k].extend(rows)
        print(body, j+1, count, round(process_time()-t0, 2), flush=True)
    return dict(body=body, offers=OFFERS, seed=STUDY, count=count, histories=histories)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--body", choices=BODIES)
    args = parser.parse_args()
    locked()
    kernels = delivery.read(delivery.fit.FIT)["kernels"]
    static = np.load(STATIC, allow_pickle=False)["params"]
    for body in BODIES:
        if args.body and body != args.body:
            continue
        start = process_time()
        result = experiment(body, static, kernels.get(body))
        packed = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        path = ROOT / (body+".json.gz")
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(gzip.compress(packed, mtime=0))
        if gzip.decompress(path.read_bytes()) != packed:
            raise ValueError("Trajectory mismatch")
        print("Verified", body, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
