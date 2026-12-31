"""CL2092 responsive evaluation. Training state and actuator parameters stay outside the actor."""
from dataclasses import replace, asdict, dataclass
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import sys

import numpy as np

from . import pitch_share127_screen as screen, motion_school122_panel as base
from .pitch_share127_screen import ROOT, fit, learned
from .motion_school122_panel import prior, sim, active, physics
from .pitch_share127_fit import motor

ROOMS = {"desk": 8, "delayed": 8, "fresh": 16, "mjpg": 2}
ROLES = screen.ROLES+("blind",)
PLAN = ROOT/"TRANSFER.md"


def room(name, i):
    if name not in ROOMS or i not in range(ROOMS[name]):
        raise ValueError("unknown installation")
    if name != "fresh":
        return base.room("render" if name == "mjpg" else name, i)
    rng = np.random.default_rng(2127950+i)
    params = fit.bank.generate(2127900+i, 1, 8, 1., True).params[0].copy()
    r = rng.uniform
    params[:, 116] += r(-.008, .008)
    params[:, 119] += r(-.04, .04)
    params[:, 117] += r(-.016, .031)
    scene = base.source.play.sample.dev.cameras
    side = replace(scene.SIDE, age_s=r(.027, .060), shutter_s=r(.018, .031), process_s=.00481,
                   jitter_s=r(.0002, .0018), skip_probability=r(.025, .14), noise_px=r(.3, .95))
    wrist = replace(scene.WRIST, age_s=r(.030, .056), shutter_s=r(.017, .031),
                    jitter_s=r(.0003, .0015))
    setup = replace(scene.optics.Rig(), table_f=r(544., 581.), wrist_f=r(230., 267.),
                    table_at=(r(.475, .511), r(-.07, -.026), r(.138, .166)))
    def camera(j):
        return scene.Cameras(21279800+i*8+j, mode="proxy", side=side, wrist=wrist, rig=setup)
    def response(change):
        law = physics.rig.body.bodies()[f"omit_{46+(i+change*2)%5}"].copy()
        law[[1, 9, 17]] *= (.84, 1.16)[(i+change)%2]
        if change:
            law[7] = (-.25, .85)[(i//2)%2]
        return law, bool(change)
    return params, camera, [response(int(j in (4, 5))) for j in range(8)]


def evidence(attempt, past):
    # Only active observations with a matching receipt. No terminal measurement,
    # future grade, hidden field state, expiration or response label.
    if not attempt.eligible:
        return past
    speeds = []
    previous = first = attempt.steps[0].observation.q
    for step in attempt.steps:
        if not step.receipt:
            break
        q = step.observation.q
        if step.observation.active:
            x, y = (active.base.counts(a, first)[1:4] for a in (previous, q))
            speeds.append(tuple(v-u for u, v in zip(x, y, strict=True)))
        previous = q
    for a, b in zip(speeds, speeds[1:]):
        past = past.update(b[0]-a[0], b[1]-a[1])
    return past


@dataclass(frozen=True)
class Session:
    curve: active.Curve = active.Curve()
    history: motor.Evidence = motor.Evidence()

    def issue(self, role, model):
        if role not in ROLES:
            raise ValueError("unknown role")
        key = "frozen" if role == "blind" else role
        mode = key if key in fit.fast.MODES else "carry"
        if key in ("fixed", "prior"):
            mode = "frozen"
        return dict(model, coordination=(learned()[key], self.history, mode))

    def next(self, role, row, updated):
        if role == "blind":
            return self
        h = self.history
        if row["record"] and role in ("carry", "reverse", "share", "lift", "opposite", "common"):
            h = evidence(active.reader.parse(row["record"]), h)
        return Session(updated, h)


def path(mode, i):
    return ROOT/f"{mode}-{i}.json.gz"


def pins():
    return dict(local=screen.files() | fit.src.pin([PLAN, Path(__file__), Path(base.__file__),
                        screen.SUMMARY, ROOT/"verification.json", ROOT/"reaction.json"]),
                previous=prior.pins())


def study(mode, i):
    params, camera, config = room(mode, i)
    sessions = {k: Session() for k in ROLES}
    model = prior.settings()
    results = []
    for j, p in enumerate(params):
        cache, joint = {}, {}
        for role, owner in sessions.items():
            actor = owner.issue(role, model)
            w, h, m = actor["coordination"]
            key = tuple(w), h, m, owner.curve
            if key not in cache:
                with patch.object(active, "Actor", motor.Actor):
                    cache[key] = base.simulate(p, camera(j), j, actor, owner.curve, config[j])
            row, updated = cache[key]
            after = owner.next(role, row, updated)
            joint[role] = dict(index=list(cache).index(key), before=asdict(owner), after=asdict(after))
            sessions[role] = after
        if j == 0:
            assert (cache[list(cache)[joint["carry"]["index"]]][0] ==
                    cache[list(cache)[joint["reset"]["index"]]][0])
        results.append(dict(roles=joint, paths=[v[0] for v in cache.values()]))
    return results


def main(mode):
    import cv2
    cv2.setNumThreads(1)
    if mode not in ROOMS:
        raise ValueError("unknown panel")
    if mode != "desk":
        assert json.loads(screen.SUMMARY.read_bytes())["extend"]
    if mode == "mjpg":
        assert all(json.loads((ROOT/(n+".json")).read_bytes())["promising"] for n in ("desk", "fresh"))
    files = pins()
    for i in range(ROOMS[mode]):
        t = process_time()
        results = study(mode, i)
        dest = path(mode, i)
        doc = dict(pins=files, mode=mode, i=i, trials=results, cpu=process_time()-t)
        payload = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        if dest.exists():
            old = json.load(gzip.open(dest))
            old["cpu"] = doc["cpu"]
            assert old == json.loads(payload), dest
        else:
            with dest.open("xb") as f:
                f.write(gzip.compress(payload, compresslevel=6, mtime=0))
        print(mode, i, round(doc["cpu"], 2), [sum(r["paths"][r["roles"][k]["index"]].get("power", 0)
                                            for r in results) for k in ROLES], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    for name in sys.argv[1:]:
        main(name)
