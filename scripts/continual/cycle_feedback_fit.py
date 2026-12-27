"""CL1801. Paired parameter search using mechanical outcomes on practice films only."""
from pathlib import Path

import numpy as np

from .cycle_feedback_data import (FIRST, ROOT, common, cpu, engine, examples, fit, inputs,
                                  motor, prepare, verify, write)


def reward(h, end):
    """Consecutive heights and powers, with some credit for near misses while still in play."""
    v, z, radius, t = np.moveaxis(h[:, :, 1:7, :4], -1, 0)
    valid = (t > 0) & (t < end)
    rises = np.cumprod(valid & (z >= .045), axis=-1)
    powers = np.cumprod(valid & (z >= .045) & (v > .05), axis=-1)
    high = np.cumprod(valid & (z >= .050) & (v > .05), axis=-1)
    previous = np.concatenate([np.ones_like(powers[:, :, :1]), powers[:, :, :-1]], axis=-1)
    extra = np.minimum((v-.05)/.12, (z-.045)/.035).clip(-1., 1.)
    margin = np.where(valid, extra+.2*(1.-radius/.076), -1.)
    x = (.56*powers+.27*rises+.24*high+.08*margin*previous).sum(axis=-1)
    x += .85*powers[:, :, 0]+.3*powers[:, :, 2:].sum(axis=-1)
    d = x-x[:, :1]
    value = .40*d[0]+.25*d.mean(axis=0)+.35*(x.min(0)-x[:, :1].min())
    return value+1.20*value.clip(max=0.), powers[0].sum(axis=-1)


def evaluate(batch, weights, play, sim):
    score, restore, hits = [], [], []
    for e in batch:
        p, = e["p"]
        inputs = motor.rates(e["x0"], e["phase"], weights)
        inputs[0] = e["x0"]
        u, q = play(p, e, inputs, np.repeat(e["state"][None], len(weights), axis=0))
        np.testing.assert_array_equal(u[0], e["tape"])
        common.validate(e, u)
        h = np.stack([sim(law, u, e["setup"]) for law in e["times"]])
        v, n = reward(h, e["deadline"])
        cost = common.base.motion.motion(e, q, u)[0]
        score.append(v-.42*(cost-cost[0]))
        drift = motor.forecast_drift(e, u, q)
        if drift.shape[1]:
            restore.append((drift[0]-drift).mean(axis=(1, 2))/12)
        hits.append(n)
    base = np.mean(score, axis=0)-.00035*np.mean(weights**2, axis=(1, 2))
    return base, np.mean(restore, axis=0), np.sum(hits, axis=0)


def search(batch, initial, play, sim, bonus):
    mean, best = initial.copy(), initial.copy()
    scale = np.array([1., 2., 2., 1., 1., 1.3, 1.3, 1.2, 1.5, 1.5, .85, 1., 1., 1.])
    sigma = np.broadcast_to(scale, motor.DIM)
    log = []
    rng = np.random.default_rng(180101)
    for epoch in range(28):
        noise = rng.normal(size=(24, *motor.DIM))+.65*rng.normal(size=(24, 1, motor.DIM[1]))
        w = np.concatenate(([np.zeros(motor.DIM), best, mean], mean+noise*sigma, mean-noise*sigma))
        w = w.clip(-14., 14.)
        score, delta, n = evaluate(batch, w, play, sim)
        value = score+bonus*delta
        rank = np.argsort(-value[1:], kind="stable")+1
        j = rank[0]
        elite = w[rank[:8]]
        best = w[j]
        mean = .3*mean+.7*elite.mean(0)
        sigma = np.maximum(.075*scale, .50*sigma+.50*elite.std(0))
        log.append(dict(epoch=epoch+1, objective=value[j], score=score[j], drift=delta[j],
                        baseline=n[0], best=n[j], cpu=cpu()))
        if epoch % 3 == 0 or epoch == 27:
            print(bonus, log[-1], flush=True)
        if cpu() > 470:
            raise TimeoutError("Practice CPU limit")
    return dict(weights=best, bonus=bonus, log=log)


def main():
    files = inputs() | {Path(__file__)}
    demo, cases = [], []
    with engine.runtime() as (play, sim):
        for panel in FIRST:
            for f, row, _ in examples(panel, files):
                e = prepare(panel, f, row)
                q = verify(e, row, play, sim)
                flag = bool(e["phase"].any())
                cases.append(dict(panel=panel, seed=row["seed"], enabled=flag, level=row["level"],
                                  forecasts=len(e["cross"])))
                if flag:
                    p, = e["p"]
                    e["times"] = [fit.timing.desynchronize(p, k) for k in (0, -6, 6)]
                    demo.append((e, q))
        assert len(cases) == 80
        print("Practice", len(cases), "enabled", len(demo), "CPU", cpu(), flush=True)
        initial = motor.imitate(demo)
        batch = [e for e, q in demo]
        fits = {label: search(batch, initial, play, sim, bonus)
                for label, bonus in (("recovery", .7), ("score", 0.))}
    write("fit.json", dict(cases=cases, initial=initial, fits=fits), files)


if __name__ == "__main__":
    main()
