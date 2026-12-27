"""CL1723. Privileged forecast substitutions on fixed prior prefixes, offline only."""
from pathlib import Path

import numpy as np

from . import opening_effect_score as score
from .opening_effect_score import fit, actor, source, ROOT, MENU

ROLES = ("prior", "full", "intercept", "true_vy", "true_y", "true_base", "true_delta",
         "true_both", "future_cue", "late_cue")


def observed(frames):
    first = None
    for j, frame in enumerate(frames):
        for p in frame["obs"]["samples"]:
            if not p or p["vz"] is None or p["vz"] <= 0:
                continue
            if first is None:
                first = p
            elif p["t"] > first["t"]:
                dt = p["t"] - first["t"]
                if dt > .112:
                    return None
                speed = (p["y"] - first["y"]) / dt
                return dict(at=j, vy=speed, y=first["y"] + .5*speed)
    return None


def choices(y, x, model, cue):
    scores = np.repeat((x @ np.array(model["policy"][1]) @ x)[None], len(ROLES), axis=0)
    checks = {}
    for key, scale in actor.SCALES.items():
        values = y[key]
        weights = model["fitted"][key]
        predicted = float(np.array(weights["base"]) @ x)
        intercept = np.array(weights["delta"])[:, 0]
        delta = np.array(weights["delta"]) @ x
        target = values - values[0]
        known = np.isfinite(target)
        if known[0]:
            include = known.copy()
            include[0] = False
            checks[key] = dict(intercept=float(abs(intercept[include] - target[include]).mean()),
                               effect=float(abs(delta[include] - target[include]).mean()),
                               zero=float(abs(target[include]).mean()))
        for j, name in enumerate(ROLES):
            start, change = predicted, delta
            if name == "intercept":
                change = intercept
            if name in ("true_both", "true_base", "true_" + key) and known[0]:
                start = values[0]
            if name in ("true_both", "true_delta"):
                change = np.where(known, target, delta)
            if name in ("future_cue", "late_cue") and cue:
                start = cue[key]
            scores[j] -= .5 * change * (change + 2 * start) / scale**2
    indices = np.argmax(scores, axis=1).tolist()
    indices[0] = 0
    if not cue:
        indices[-1] = 0
    return indices, checks


def inspect(base, sim, play, state, case, raw, model, expected):
    e, p, x, _, signal = case
    features = fit.context(raw["trace"], e, signal)
    n = len(ROLES)
    cue = observed(e["frames"])
    checks = {}
    if features is not None:
        m = np.repeat(state, len(MENU), axis=0)
        u, _ = play(p, e, actor.rates(x, range(len(MENU))), m)
        indices, checks = choices(fit.labels(sim(p, u)), features, model, cue)
        assert indices[1] == expected["indices"][1]
    else:
        indices = [0]*n
    rates = actor.rates(x, indices)
    if cue is not None:
        shift = cue["at"]
        rates[-1] = x
        rates[-1, shift:] = actor.rates(x[shift:], [indices[-1]])[0]
    states = np.repeat(state, n, axis=0)
    commands, q = play(p, e, rates, states)
    base.motor.check_commands(e, commands)
    if cue:
        stop = e["r"]["start"] + cue["at"]
        np.testing.assert_array_equal(commands[-1, :stop], commands[0, :stop])
    state[:] = states[:1]
    h = [sim(base.timing.desynchronize(p, t), commands) for t in (0, -6, 6)]
    hits, high = [source.counts(h[0], e["deadline"], mm) for mm in (45, 50)]
    floor = np.minimum.reduce([source.counts(a, e["deadline"]) for a in h])
    if expected["diagnostic"]:
        assert hits[1] == expected["diagnostic"]["hits"]
    assert hits[0] == expected["hits"][0]
    turns, issued, _ = (base.motion.motion(e, q, commands)[1:] if features is not None
                         else [np.zeros(n)]*3)
    keys = ("seed", "room", "arm", "offer", "level", "active")
    return dict(**{k: expected[k] for k in keys}, indices=indices, tests=checks, cue=cue, hits=hits.tolist(),
                high=high.tolist(), floor=floor.tolist(), turns=turns.tolist(), issued=issued.tolist())


def main():
    from . import delay_readout as base
    inputs = [ROOT / "fit.json.gz", ROOT / "results.json.gz", ROOT / "DIAGNOSIS.md", Path(__file__)]
    model = source.read(inputs[0])["model"]
    screen = source.read(inputs[1])
    assert source.pins(map(Path, screen["pins"])) == screen["pins"]
    data = {k: [] for k in screen["data"]}
    with base.run.runtime() as play, fit.physics() as sim:
        for panel, g, a, cases, raw in score.batches(base, inputs):
            key = "original" if a < 0 else "switch"
            state = base.run.start(1)
            for case, r in zip(cases, raw, strict=True):
                ref = screen["data"][key][len(data[key])]
                assert ref["seed"] == r["seed"] and ref["arm"] == a
                data[key].append(inspect(base, sim, play, state, case, r, model, ref))
    out = dict(roles=ROLES, rows=data, cpu=base.ref.job.cpu(), pins=source.pins(inputs))
    fit.write("diagnosis.json.gz", out)
    print(out["cpu"])


if __name__ == "__main__":
    main()
