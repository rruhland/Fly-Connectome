"""CL1978. Paired development screens and acquired feedback adapters."""
from time import process_time
import sys

import numpy as np

from . import desk_physics_train as train
from .desk_physics_train import study, motor, drops, audit, ROOT


def load(tag):
    if tag in audit.MOTORS:
        return motor.extend(study.weights(tag)), "normal"
    if tag == "passive":
        return np.zeros(motor.DIM), "blind"
    name, mode = tag.rsplit("_", 1)
    source = "blind" if mode == "blind" else "normal"
    return np.load(ROOT/f"{name}_{source}.npz")["weights"], "blind" if mode == "mask" else mode


def tags(names):
    return ["desk", "broad", *(f"{x}_{mode}" for x in names
                              for mode in ("blind", "normal", "mask", "reverse"))]


class Feedback:
    """One per offer. Only delivered camera marks and receipt-driven state."""
    def __init__(self, w, mode):
        self.w = w.copy()
        self.memory = motor.Drift(1, mode)
        self.last = -np.inf

    def infer(self, ref, rate, q, dq, cue):
        x = self.memory.read(np.array([cue.lateral]), np.array([cue.side_speed]),
                             np.array([cue.stamp > self.last]))
        self.last = cue.stamp
        return motor.action(self.w, ref[None], rate[None], q[None], dq[None],
                            np.array([cue.height]), np.array([cue.speed]), x)[0]


def screen(names, path, *, seed=197803):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    source = drops.draw(rng, 192, 60, "desk")
    errors = rng.normal(0., 1.4, source.errors.shape)
    rows, stats, pairs = {}, {}, {}
    for law in ("base", "elastic"):
        group = train.material(source, law)
        rows[law], stats[law], pairs[law] = {}, {}, {}
        for tag in tags(names):
            w, mode = load(tag)
            rows[law][tag] = data = train.play(group, errors, w, mode, trace=True)
            if tag in audit.MOTORS:
                assert data == study.fast(group, study.weights(tag))
            stats[law][tag] = s = audit.summary(data)
            print(law, tag, s["runs"], s["strict"], s["powers"],
                  np.round(s["measured"], 2), round(s["coast"], 2), flush=True)
        for name in names:
            pairs[law][name] = {tag: study.pair(rows[law][tag], rows[law][name+"_normal"])
                                for tag in rows[law]}
    study.store(path, dict(seed=seed, rows=rows, summary=stats, paired=pairs,
                           cpu=process_time()-t0))


if __name__ == "__main__":
    screen(sys.argv[2:], sys.argv[1])
