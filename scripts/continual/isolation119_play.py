"""Responsive repeat with CL2111 motor, chronology, expiry and camera exposures."""
from dataclasses import asdict
from time import process_time

import numpy as np

from . import reversal111_images as earlier
from .isolation119_trials import ROOT, Views, app, public, source, trial, delivery, play

ROLES = ("carry", "fixed")


def room(i, params, w, observer=public.Observer, prefix=""):
    start = process_time()
    dst = ROOT/f"{prefix}mjpg-{i}.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    p, k, _, cfg = source.source(i, 160)
    _, view, _ = play.practice.prepare("mjpg-same", i)
    old = delivery.read(app.ROOT/f"mjpg-{i}.json.gz")["groups"]
    agents = {key: app.Skill(w, key) for key in ROLES}
    groups = {key: [] for key in agents}
    with trial.exchange(cfg["delay"]):
        for j, x in enumerate(p):
            for key, a in agents.items():
                before, trace = a.save()
                actor = a.session(params)
                actor.vision = observer()
                r, reading = trial.play_one(x, k, Views(view(j)), np.zeros(3), cfg, actor)
                final = earlier.finish(key, a, actor, reading)
                r.update(i=i, j=j, before=before, trace=trace, **final)
                e = actor.vision.evidence
                assert list(e.turn) == old[key][j]["turn"]
                if key == "fixed":
                    assert (before, trace) == a.save()
                groups[key].append(dict(r, evidence=asdict(e)))
            assert groups["carry"][-1]["start"] == groups["fixed"][-1]["start"]
            print(i, j, [[r["start"], r["combined"], old[key][j]["combined"]]
                         for key, g in groups.items() for r in [g[-1]]],
                  round(process_time()-start, 2), flush=True)
    delivery.store(dst, dict(groups=groups, i=i, cpu=process_time()-start))


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(1)
    _, weights, _, parameters = earlier.materials()
    for n in earlier.ROOMS:
        room(n, parameters, weights)
