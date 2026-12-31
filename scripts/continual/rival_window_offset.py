"""CL2015. An earlier empirical map from command changes to relative approach."""
from pathlib import Path
import sys

import numpy as np

from . import rival_window_medial as prior
from .rival_window_medial import ROOT, PANELS, actor, match, old, main

PLAN = ROOT/"OFFSET.md"
OUT = ROOT/"offset.json.gz"


def response(p):
    a, z, e, legal = (p[k] for k in ("approach", "z", "exit", "legal"))
    side = np.sign(p["f"][:, :1])
    area = abs(p["f"][:, :1]) < .18
    delta = a[..., 1:4] - a[..., 4:7]
    pose = np.stack((side*delta[..., 0], delta[..., 2], delta[..., 1],
                     side*a[..., 7], a[..., 9]), axis=-1)
    velocity = np.stack((side*e[..., 2], e[..., 3], e[..., 4]), axis=-1)

    def fit(y, valid):
        pair = valid & valid[:, :1] & area
        x = z[pair]
        b = (y-y[:, :1])[pair]
        return np.linalg.solve(x.T@x+3.*np.eye(11), x.T@b)

    return np.column_stack([fit(pose, a[...,18]>0), fit(velocity, legal>0)])


def direction(effect, medial=True):
    scale = [.016, .020, .05, .10, .10, .55, .50, .55]
    target = np.array([.038 if medial else 0., -.030, 0., 0., 0., 0., .24, .10])
    penalty = np.diag([.03, .03, .03, .12, .16]+[.03]*6)
    j = effect/scale
    z = np.linalg.solve(j@j.T+penalty, j@(target/scale))
    return np.clip(z, -4., 4.)


def actions(f, ref, code, limits, velocity, amplitude, offset, vertical):
    bank = main.policy.motor
    def corrected(z):
        goal = bank.transform(f, code, z)
        return bank.motion.approach(goal, ref, limits, lag=1.5)
    changed = corrected(offset)
    t = bank.transform(f, code, offset)
    full = actor.command(changed, t, limits[0], velocity, amplitude, np.sign(f[0]), brief=True)
    return dict(stock=corrected(np.zeros(11)), offset=changed, combined=full,
                reverse=corrected(-offset), vertical=corrected(vertical))


def trial():
    path = main.live.PRACTICE
    files = {path, PLAN, prior.OUT, Path(__file__)}
    files.update(Path(m.__file__) for m in (prior, main, main.prior, actor, main.policy.motor,
                                           main.policy.motor.motion, main.prior.lattice))
    with np.load(path) as data:
        effect = response(data)
        perturbations = data["z"][0]
    offset, vertical = direction(effect), direction(effect, False)
    history = old.read(prior.OUT)
    assert history["pins"]==old.pins(history["pins"])
    records = {}
    with match.native(files) as court:
        for panel in PANELS:
            path = ROOT/f"{panel}.json.gz"
            files.add(path)
            base = old.read(path)
            anchors = {tuple(r["index"]):r for r in history["panels"][panel]}
            queries = {tuple(r["index"]):r for r in base["rows"] if prior.active(r["f"])}
            speed = np.array(base["speed"])
            rows = []
            for (_, _, cut), p, t, m, _ in main.cases(panel, files):
                key = m["i"], m["p"], m["j"]
                if key not in anchors:
                    continue
                a, r = anchors.pop(key), queries.pop(key)
                f, code, ref = np.array(r["f"]), np.array(r["code"]), np.array(m["trial"]["ref"])
                u = actions(f, ref, code, court.limits, speed, r["strength"]["carry"], offset, vertical)
                result = court.run(cut, {k:match.env.fixed(v) for k,v in u.items()})
                assert result["stock"] == a["result"]["stock"]
                # Offline feasibility bound. No selection from this batch.
                comparison = np.stack([main.policy.motor.issue(z,code,ref,f,court.limits)
                                       for z in perturbations])
                np.testing.assert_array_equal(comparison[0],u["stock"])
                grades = main.prior.native(court,cut,comparison)
                assert bool(grades["legal"][0])==a["native"]
                oracle = grades["legal"].astype(int).tolist()
                rows.append(dict(index=key, result=result, oracle=oracle))
                print(panel,key,*[int(x["grades"][0]["win"]) for x in result.values()],sum(oracle),
                      flush=True)
            assert not anchors and not queries
            records[panel] = rows
        match.store(OUT, files, panels=records, checks=court.checks, effect=effect.tolist(),
                    offset=offset.tolist(), vertical=vertical.tolist())


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    trial()
