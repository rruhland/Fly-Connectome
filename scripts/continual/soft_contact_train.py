"""CL1959 derivative-free motor practice on soft releases. Simulator only."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from . import field_court as c, field_drops as d, field_rates_train as train
from . import soft_contact as motor

ROOT = Path("artifacts/cl1959_soft_contact")
PARENT = train.ROOT / "desk-195602.npz"


def play(drops, weights, *, history=True, trace=False, mode="normal", parent=None, launch=False, reserve=False, deferred=False):
    n, total = drops.errors.shape
    if mode not in ("normal", "no_ball", "no_body"):
        raise ValueError(mode)
    correction = motor.Reserve if reserve else motor.Residual
    if deferred:
        correction = motor.Deferred
    policy = (motor.Motor(weights, n, history=history) if parent is None else
              correction(weights, n, history=history, parent=parent))
    world = c.Court(drops.params)
    camera = d.Side(drops, world.start)
    sample = world.start
    ref = np.zeros((n, 3))
    rate, prev = ref.copy(), ref.copy()
    cmd = np.zeros((n, 5))
    score = np.zeros(n)
    carry = np.ones(n)
    cost = np.zeros(n)
    logs = []
    for t in range(total):
        gap, speed, active = camera.read(t)
        q = ref if mode == "no_body" else np.rint(sample[:, 2:5])
        if mode == "no_ball":
            gap, speed = np.full(n,.065), np.zeros(n)
        step = policy.step(ref, rate, q, q-prev, gap, speed, active)
        prev = q
        cost += .00032 * ((step-rate)**2).mean(axis=1) + .000075 * (step**2).mean(axis=1)
        rate = step
        ref = ref + step
        cmd[:, 1:4] = ref
        dense = world.step(cmd, dense=True)
        if trace:
            logs.append((dense, cmd.copy(), active.copy()))
        sample = dense[:, -1]
        camera.record(dense)
        ix, k = np.nonzero(dense[:, :, c.CLOSING] > 0)
        if not len(ix):
            continue
        hit = dense[ix, k]
        number = hit[:, c.NUMBER].astype(int)
        # Smooth credit for near misses in training. Scoring measures actual
        # completed peaks before loss, expiry or the time limit.
        rise = np.maximum(hit[:, 17], 0.)**2 / (2*9.81)
        lift = hit[:, c.LIFT]
        near = np.maximum(1.-(hit[:, c.RADIUS]/.076)**2, 0.)
        credit = np.clip((lift+.01)/.13, 0., 1.) * np.clip((rise-.030)/.024, 0., 1.)
        value = (.35*np.clip(rise/.060, 0., 1.4) + .26*np.clip(lift/.28, -.3, 1.25)
                 + .08*near + 1.15*credit)
        factor = np.choose(np.minimum(number, 6), [0., .025, .89, 1.55, 1.85, .75, .25])
        if reserve:
            credit = np.clip((rise-.037)/.015, 0., 1.) * np.clip(lift/.06, 0., 1.)
            value = .14*value + 1.2*credit + .6*np.clip((rise-.044)/.003,0.,1.)*np.clip(lift/.055,0.,1.)
            factor = np.choose(np.minimum(number, 6), [0., .01, .8, 2.6, 3.8, .9, .25])
            if deferred:
                factor = np.choose(np.minimum(number, 6), [0., .01, 1.5, 1.9, 2.8, .9, .25])
        score[ix] += factor * carry[ix] * value
        if launch:
            score[ix] += (number==1)*1.1*np.clip(lift/.085, -.9, 1.25)
        carry[ix] *= np.where(number==1, 1., .17+.83*credit)
    if trace:
        return score-cost, tuple(np.stack(a, axis=1) for a in zip(*logs))
    return score-cost


def fit(seed, *, epochs=100, count=24, size=28, steps=28, history=True,
        start=PARENT, sigma=1.15, group="desk", curriculum=False, residual=False, launch=False, reserve=False, deferred=False):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    prior = np.load(start)["weights"]
    reserve = reserve or deferred
    residual = residual or reserve
    parent = prior if residual else None
    if residual:
        prior = np.zeros(motor.DIM)
    if prior.size != motor.DIM:
        prior = motor.inherit(prior)
    es = train.Population(prior, rng, sigma=sigma, size=size)
    log, waves = [], []
    for epoch in range(epochs):
        drops = d.draw(rng, count, steps, group)
        if curriculum:
            drops.params[:,109] += .15*np.clip(1.1-1.35*epoch/epochs,0.,1.)
        if reserve:
            k = (2*count)//3
            drops.params[:k,109] = rng.uniform(.59,.65,k)
        drops = drops.repeat(size+1)
        w = np.vstack([es.mean, es.proposals()])
        scores = play(drops, np.repeat(w, count, axis=0), history=history, parent=parent, launch=launch, reserve=reserve, deferred=deferred).reshape(-1, count)
        quality = scores.mean(axis=1)
        waves.append(es.mean.copy())
        log.append([epoch, quality[0], np.mean(quality[1:]), np.max(quality), es.scale])
        es.update(quality[1:])
        if epoch%10==0 or epoch==epochs-1:
            print("%03d mean %.3f population %.3f max %.3f sigma %.2f cpu %.2f" %
                  (*log[-1], process_time()-t0), flush=True)
    return dict(log=np.array(log), weights=es.mean, waves=np.array(waves), cpu=process_time()-t0,
                seed=seed, group=group, count=count, steps=steps, population=size, history=history,
                prior=str(start), sigma=sigma, curriculum=curriculum, residual=residual, launch=launch, reserve=reserve, deferred=deferred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--start", type=Path, default=PARENT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--size", type=int, default=28)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--sigma", type=float, default=1.15)
    parser.add_argument("--group", default="desk")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("--deferred", action="store_true")
    parser.add_argument("--no-history", dest="history", action="store_false")
    args = parser.parse_args()
    path = ROOT / f"motor-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = fit(**vars(args))
    with path.open("xb") as out:
        np.savez_compressed(out, **result)


if __name__ == "__main__":
    main()
