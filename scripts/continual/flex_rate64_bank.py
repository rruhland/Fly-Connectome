"""CL2064. Offline paired motion and calibration in synthetic rooms."""
import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import flex_rate64 as motor, response_rate39_live as old
from .response_rate39_live import live, dev, delivery

ROOT = Path("artifacts/cl2064_flex_rate")
TICKS = 50
PLAN = ROOT/"PROTOCOL.md"
SEEDS = {"pilot": (640050, 8), "practice": (640100, 96), "test": (641100, 24)}
ZERO = np.zeros(motor.DIM)


class Session(live.Perturbed):
    def attach(self, params, theta):
        self.prior = np.asarray(params, float)
        self.theta = np.asarray(theta, float)
        self.noise = 0.
        self.vision = live.replay.Optics("paired")
        if (self.theta.shape != (motor.DIM,) or self.prior.shape != (old.motor.DIM,)
                or not all(np.isfinite(x).all() for x in (self.theta, self.prior))):
            raise ValueError("invalid acquired readout")

    def infer(self, ref, rate, q, dq, cue):
        saved = self.weights
        self.weights = motor.modify(self.theta, self.prior, saved, ref[None], rate[None],
                                    q[None], dq[None], np.array([cue.height]), np.array([cue.speed]))[0]
        try:
            return super().infer(ref, rate, q, dq, cue)
        finally:
            self.weights = saved


def episode(p, law, i, j, state, params, theta):
    steer, cues = live.coefficients("side")
    agent = Session(state.weights(), steer, state.estimate().values(), cues=cues, empty=None)
    agent.attach(params, theta)
    camera = live.Camera(dev.lenses(i, j), agent)
    with patch.object(live.s, "c", delivery.Apparatus(law)):
        row, log, dense = live.s.run(p, agent, camera, details=True)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    dev.audit(p, law, row, dense)
    return row, motor.optical_cost(log)


def room(name, i, swap=0.):
    seed = SEEDS[name][0]+i
    variant = "test" if name == "test" else "train"
    p = old.launches(seed, 8 if name == "test" else 9, variant)
    law = old.profile(seed, variant)
    # Balance tools across each block of four material families. Partner order
    # changes across blocks. Both partners keep identical launches and arm.
    k = (i//4+i%4) % 4
    other = (k+1+(i//16) % 3) % 4
    library = motor.optical.TOOLS
    mode = (1.-swap)*library[k]+swap*library[other]
    p[:, 128:138].reshape(len(p), 2, 5)[:, :, :3] = mode
    np.testing.assert_array_equal(p[0, 128:138].reshape(2, 5)[:, :3], mode)
    return p, law, k, other


def build(name):
    base, n = SEEDS[name]
    params = old.screen.models()["unconditional"]
    groups = []
    first = []
    with patch.object(dev, "STUDY", base):
        for i in range(n):
            for swapped in (0., 1.):
                p, law, k, other = room(name, i, swapped)
                actor = live.prior.player("curve")
                row, cost = episode(p[0], law, i, 0, actor, params, ZERO)
                actor = live.prior.advance(actor, {"reading": row["reading"]})
                opt = motor.optical.Evidence()
                opt.add(cost)
                first.append([row["active"], row["reading"] is not None, opt.samples, row["combined"],
                              k if not swapped else other, opt.weights().argmax()])
                groups.extend((p_j, law, actor.weights(), actor.estimate().values(), opt.weights(),
                               not opt.samples, base+i) for p_j in p[1:])
    p, kernel, w, state, context, missing, seed = [np.array(a) for a in zip(*groups, strict=True)]
    rng = np.random.default_rng([base, 64])
    def share(x):
        return np.repeat(x.reshape(n, 8, *x.shape[1:]), 2, axis=0).reshape(2*len(x), *x.shape[1:])
    values = old.screen.bank.Bank(p, kernel, w, state, context, missing, seed,
              share(rng.integers(23, 52, n*8)), share(rng.uniform(.96, 1.04, n*8)),
              share(rng.normal(0., 1.15, (n*8, TICKS))), share(rng.normal(0., .95, (n*8, TICKS))))
    return dict(**vars(values), first=np.array(first))


def read(name):
    with np.load(ROOT/(name+".npz"), allow_pickle=False) as saved:
        return old.screen.bank.Bank(**{k: saved[k] for k in old.screen.bank.Bank.__annotations__})


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("name", choices=("pilot", "practice"))
    arg.add_argument("--record", action="store_true")
    args = arg.parse_args()
    start = process_time()
    dev.locked()
    data = build(args.name)
    path = ROOT/(args.name+".npz")
    if args.record:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(path, allow_pickle=False) as d:
        for key, a in data.items():
            np.testing.assert_array_equal(a, d[key])
    print(args.name, data["first"].sum(axis=0), "CPU", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
