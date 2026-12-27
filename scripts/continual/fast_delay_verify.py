"""CL1878. Reissue every scored pitch write in Python from the public prefix."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import fast_delay_fit as train
from .fast_delay_fit import ROOT, motor, fit, pair, study

RESULT = ROOT/"results.json.gz"
OUTPUT = ROOT/"reissue.json"


def rate(mode, state, g, position, previous):
    """The signed correction before rounding and inherited motion limits."""
    d, r = state[:3], state[3:]
    if mode == "landing":
        return np.zeros(3)
    if mode == "fixed":
        return np.clip(g[0]+g[1]*previous/8+g[2]*position/24, -2., 2.)
    if mode == "rotate":
        d, r = np.roll(d, -1), np.roll(r, -1)
    lag = g[0]*d+g[1]*np.mean(d)
    residual = g[2]*r
    term = (mode != "no_lag")*lag+(mode != "no_residual")*residual
    return (-1. if mode == "reverse" else 1.)*np.clip(term, -2., 2.)


def limit(desired, current, previous, origin, acceleration, age):
    """Read these bounds directly from the prefix without using future targets."""
    def room(counts):
        return np.minimum(counts, np.floor((counts+4)/2))
    cap = 4. if age > .120-1./30 else 8.
    low = np.maximum(previous-acceleration, -room(34+current+np.minimum(0., origin)))
    high = np.minimum(previous+acceleration, room(34-current-np.maximum(0., origin)))
    return np.clip(np.floor(desired+.5), np.maximum(-cap, low), np.minimum(cap, high))


def replay(e, row, models, mode):
    start, stop = row["start"], row["stop"]
    actual = np.asarray(row[mode]["pitch"])
    if start is None:
        np.testing.assert_array_equal(actual, e["tape"][:, 1:4])
        return 0, 0
    observation = np.floor(np.array(row[mode]["measured"])/motor.STEP+.5)
    command = actual[start-1:stop]
    count = stop-start
    change = np.diff(observation[start:stop], axis=0)
    history = np.zeros((3, 8))
    memory = np.array(row["state"])
    np.testing.assert_array_equal(memory, e["state"])
    w = memory[:24].reshape(3, 8).copy()
    p = memory[24:].reshape(24, 24).copy()
    observer = motor.Transient()
    position = np.zeros(3)
    previous = np.zeros(3)
    np.testing.assert_array_equal(command[0], e["origin"])
    gain = e["basis"]@np.array(models["fixed" if mode == "fixed" else "fast"]["w"]).reshape(4, 3)
    locked = row["revision"] if mode == "lock" else None
    assert not e["x"][:, 2:].reshape(-1, 3, 11)[:, :, 4:].any()
    changed = 0
    for tick, features in enumerate(e["x"]):
        if tick:
            if locked is None or tick <= locked:
                observer.observe(change[tick-1])
            # The persistent model sees every available prior movement.
            for j in range(3):
                g = p[:, 8*j:8*j+8] @ history[j]*motor.STEP
                den = 1+history[j]@g[8*j:8*j+8]*motor.STEP
                delta = (change[tick-1, j] - history[j]@w[j])*motor.STEP
                w += (g*(delta/den)).reshape(3,8)
                p -= np.outer(g, g)/den
        scale = np.clip((w[:, :3].sum(1)-.45)/.32, -1.5, 1.5)
        a = features[2:].reshape(3, 11)
        raw = a[:, 0] + a[:, 1]*scale + a[:, 2]*position/24 + a[:, 3]*previous/8
        base = raw+.32*previous-.10*position
        extra = rate(mode, np.r_[observer.delay, observer.residual], gain[tick],
                     position, previous) if tick else 0.
        step = limit(base+extra, position, previous, e["origin"], features[0], features[1])
        changed += int(np.any(step != limit(base, position, previous, e["origin"], features[0], features[1])))
        position += step
        previous = step
        if not np.array_equal(position+e["origin"], command[tick+1]):
            raise ValueError((row["seed"], mode, tick, position+e["origin"], command[tick+1]))
        history[:, 1:] = history[:, :-1].copy()
        history[:, 0] = step
        if tick+1 < count and (locked is None or tick < locked):
            observer.predict((history*w).sum(1))
    assert len(e["x"]) == count
    assert np.all(actual[stop:] == command[-1])
    return count, changed


def verify():
    saved = pair.read(RESULT)
    models = json.loads(train.FIT.read_bytes())["models"]
    panels = {}
    examples = list(fit.batch(test=True))
    for e, _ in examples:
        e["basis"] = study.PLAYER.fit.basis(e)
    for k, rows in saved["panels"].items():
        details = []
        for (e, r), row in zip(examples, rows, strict=True):
            assert row["seed"] == r["seed"]
            details.append([replay(e, row, models, role) for role in motor.ROLES])
        panels[k] = np.array(details).sum(0)
    return dict(pins=train.pins(RESULT, train.FIT, Path(__file__)), roles=motor.ROLES,
                totals=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    train.check(OUTPUT, verify(), parser.parse_args().record)
