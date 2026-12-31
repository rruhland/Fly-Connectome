"""Between-offer virtual practice and evaluation on separate fields, offline only."""
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_school122_fit as fit, ready_clock92_panel as prior
from .motion_school122_fit import ROOT, body, FAMILIES
from .ready_clock92_panel import sim, active, physics, source

MODES = ("table", "calibrated", "static", "unadapted", "cold", "wrong", "earlier", "fixed")
ROOMS = {"desk": 8, "delayed": 8, "render": 2, "change": 12}
PLAN = ROOT/"ROSTER.md"
NAMES = ("original", *FAMILIES)


@lru_cache(maxsize=1)
def weights():
    archive = json.loads(fit.FIT.read_bytes())
    assert archive["pins"] == fit.pin(fit.sources())
    return np.array([[0.]*36, *(archive["fits"][k]["weights"] for k in FAMILIES)])


@lru_cache(maxsize=1)
def bank():
    return fit.course(2122808, 24, 4, **fit.setup("table"))


def rehearse(learner):
    # Independent practice offers. The simulator sees the fitted pulse
    # response only. No evaluation release, frame, grade or court parameters.
    course = bank()
    kernel = np.broadcast_to(learner.kernels(), course.k.shape).copy()
    scores = fit.objective(fit.trial(replace(course, k=kernel), weights()))
    return scores.tolist()


class Session:
    def __init__(self, role):
        if role not in MODES:
            raise ValueError("unrecognized session")
        self.role = role
        self.curve = active.Curve()
        self.arm = fit.start("table" if role == "unadapted" else role)
        self.utility = None
        self.choice = 0

    def next(self, replay):
        if self.role != "fixed":
            self.curve = replay.memory
        path = body.observations(replay.attempt)
        if path is None:
            return {}
        estimate = self.arm.measure(path, learn=self.role not in
                    ("static", "unadapted", "earlier", "fixed"), wrong=self.role == "wrong")
        error = np.array(estimate)-np.array(path.positions[1:])
        train = self.role not in ("earlier", "fixed")
        if train:
            self.utility = rehearse(self.arm)
            self.choice = int(np.argmax(self.utility))
        return dict(n=len(error), abs_error=abs(error).sum(axis=0).tolist(), train=train,
                    utility=self.utility, choice=self.choice, updates=self.arm.updates,
                    kernel=self.arm.kernels() if train else None)


class Delayed(sim.Cadence):
    def stages(self, wrote):
        sense, pick, convert, write = super().stages(wrote)
        return sense, pick, convert, write + (.009 if wrote else 0.)


def room(mode, i):
    if i not in range(ROOMS[mode]):
        raise ValueError("unknown installation")
    if mode != "change":
        panels = "mjpg" if mode == "render" else "proxy"
        params, view, _ = source.play.practice.prepare(panels+"-same", i)
        return params, view, [(None, mode == "delayed")]*8
    rng = np.random.default_rng(2122940+i)
    draw = fit.bank.generate(2122900+i, 1, 8, 1., True)
    params = draw.params[0].copy()
    u = rng.uniform
    params[:, 116] += u(-.008, .008)
    params[:, 119] += u(-.04, .04)
    params[:, 117] += u(-.016, .031)
    s = source.play.sample.dev.cameras
    side = replace(s.SIDE, age_s=u(.027, .060), shutter_s=u(.018, .031), process_s=.00481,
                   jitter_s=u(.0002, .0018), skip_probability=u(.025, .14), noise_px=u(.3, .95))
    wrist = replace(s.WRIST, age_s=u(.03, .056), shutter_s=u(.017, .031), jitter_s=u(.0003, .0015))
    rig = replace(s.optics.Rig(), table_f=u(544., 581.), wrist_f=u(230., 267.),
                  table_at=(u(.475, .511), u(-.07, -.026), u(.138, .166)))
    def camera(j):
        return s.Cameras(21229600+i*8+j, mode="proxy", side=side, wrist=wrist, rig=rig)
    bodies = physics.rig.body.bodies()
    def model(shift):
        name = f"omit_{46+(i+shift*2)%5}"
        response = bodies[name].copy()
        response[[1, 9, 17]] *= (.82, 1.17)[(i+shift)%2]
        return response, bool(shift)
    return params, camera, [model(int(j in (4, 5))) for j in range(8)]


def simulate(p, view, j, model, curve, config):
    law, late = config
    world = physics.Field(p, law=law)
    schedule = Delayed if late else sim.Cadence
    with patch.object(physics, "Field", lambda params: world), patch.object(sim, "Cadence", schedule):
        row, updated = sim.play(p, view, "ready", j, model, curve)
    return row, updated


def study(mode, i):
    params, camera, config = room(mode, i)
    sessions = {k: Session(k) for k in MODES}
    model = prior.settings()
    outcomes = []
    for j, p in enumerate(params):
        cache, joint = {}, {}
        for role, player in sessions.items():
            choice, curve = player.choice, player.curve
            key = choice, curve
            if key not in cache:
                policy = body.install(model, weights()[choice])
                row, updated = simulate(p, camera(j), j, policy, curve, config[j])
                replay = None
                if row["record"] is not None:
                    replay = active.replay(row["record"], policy, curve)
                    sim.verify(replay)
                    assert replay.memory == updated
                cache[key] = row, replay
            row, replay = cache[key]
            lesson = player.next(replay) if replay else {}
            joint[role] = dict(index=list(cache).index(key), choice=choice, before=asdict(curve),
                               after=asdict(player.curve), lesson=lesson)
        assert j or len(cache) == 1
        outcomes.append(dict(roles=joint, paths=[r[0] for r in cache.values()]))
        if mode == "render":
            print("completed", mode, i, j, len(cache), flush=True)
    return outcomes


def pins():
    files = fit.sources() | {PLAN, fit.FIT, Path(__file__), Path(prior.__file__)}
    return dict(files=fit.pin(files), ready=prior.pins())


def path(mode, i):
    return ROOT/f"{mode}-{i}.json.gz"


def main(mode):
    import cv2
    cv2.setNumThreads(1)
    check = pins()
    for i in range(ROOMS[mode]):
        t = process_time()
        data = study(mode, i)
        file = path(mode, i)
        doc = dict(pins=check, trials=data, mode=mode, i=i, cpu=process_time()-t)
        payload = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        if file.exists():
            stored = json.load(gzip.open(file))
            stored["cpu"] = doc["cpu"]
            assert stored == json.loads(payload), file
        else:
            with file.open("xb") as f:
                f.write(gzip.compress(payload, compresslevel=6, mtime=0))
        print(mode, i, round(doc["cpu"], 2), "totals",
              [sum(d["paths"][d["roles"][k]["index"]].get("power", 0) for d in data) for k in MODES],
              "picks", [d["roles"]["table"]["choice"] for d in data], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("must run with assertions")
    for group in sys.argv[1:]:
        main(group)
