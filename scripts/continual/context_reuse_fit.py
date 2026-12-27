"""CL1820. Fit direct feedback on older weak-material training examples only."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import context_reuse as motor, rate_message_fit as practice

ROOT = Path("artifacts/cl1820_context_reuse")
FIT = ROOT/"fit.json"
PROTOCOL = ROOT/"PROTOCOL.md"
LOCK = "2e162465f6059d61ac256e91fd9d0177651e9ee938f0b08645454cc048c6c13a"


def features(frames, origin):
    side = practice.player.fit.projection(frames)
    if not len(frames):
        return motor.design(0., 2., origin, side)
    o = frames[0]["opening"]
    return motor.design(frames[0]["choice"]["originalH"], o["rise"]/o["ratio"], origin, side)


def reward(h, end):
    v, z, _, t = np.moveaxis(h[:, :, :4, :4], -1, 0)
    valid = (t > 0) & (t < end)
    power = np.cumprod((valid & (v > .05) & (z >= .045))[..., 1:], axis=2)
    high = np.cumprod((valid & (v > .05) & (z >= .050))[..., 1:], axis=2)
    # A short return teaches the learner even if it failed the discrete gate.
    margin = np.minimum((v[..., 1:3]-.05)/.18, (z[..., 1:3]-.045)/.028)
    margin = np.where(valid[..., 1:3], margin.clip(-1., 1.), -1.)
    opening = np.where(valid[..., 0], (v[..., 0]/.11).clip(-1., 1.), -1.)
    score = (.30*opening+.54*margin.min(2)+.26*margin.sum(2)+1.2*power.sum(2)
             +.40*high.sum(2)+.52*power[..., 0])
    return .40*score[0]+.30*score.min(0)+.30*score.mean(0), power[0].sum(1)


def value(batch, w, play, sim):
    scores, hits, speeds = [], [], []
    for e in batch:
        a = motor.rates(e["landing"], e["design"], w)
        a[0] = e["landing"]
        u, q = play(e["p"][0], e, a, np.repeat(e["state"][None], len(a), axis=0))
        practice.common.validate(e, u)
        h = np.stack([sim(p, u, e["setup"]) for p in e["times"]])
        r, n = reward(h, e["deadline"])
        cost = practice.common.base.motion.motion(e, q, u)[0]
        scores.append(r-.47*cost)
        hits.append(n)
        speeds.append(h[0, :, 0, 0])
    score = np.mean(scores, 0)-.0005*np.mean(w*w, axis=(1, 2, 3))
    return score-score[0], np.sum(hits, 0), np.mean(speeds, 0)


def main():
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == LOCK
    files = practice.inputs() | {PROTOCOL, Path(__file__), Path(motor.__file__), Path(practice.__file__)}
    batch = list(practice.prepare(files))
    assert len(batch) == 160
    selected = [e for e in batch if e["frames"] and e["p"][0][109] < .7]
    for e in selected:
        e["design"] = features(e["frames"], e["origin"])
    mean = best = zero = np.zeros(motor.SHAPE)
    # Joint-common and axis-specific perturbations. Explore both signs of initial velocity.
    start = np.array([8., 2.1, 2., 2., 3., 2., 2.])
    spread = np.broadcast_to(start, motor.SHAPE)
    rng = np.random.default_rng(1820001)
    log = []
    with practice.engine.runtime() as (play, sim):
        practice.verify(batch, play)
        for i in range(36):
            z = (.58*rng.normal(size=(26, *motor.SHAPE))
                 +.82*rng.normal(size=(26, motor.SHAPE[0], 1, 7)))
            w = np.concatenate(([zero, best, mean], mean+spread*z, mean-spread*z)).clip(-20., 20.)
            score, n, speed = value(selected, w, play, sim)
            elite = np.argsort(-score[1:], kind="stable")[:8]+1
            j = elite[0]
            best = w[j]
            mean = .25*mean+.75*w[elite].mean(0)
            spread = np.maximum(.04*start, .45*spread+.55*w[elite].std(0))
            row = dict(i=i, score=score[j], n=n[[0, j]], speed=speed[[0, j]], cpu=practice.cpu())
            log.append(row)
            print(row, flush=True)
    payload = dict(w=best, history=log, seeds=[e["r"]["seed"] for e in selected],
                   pins=practice.pins(files), cpu=practice.cpu())
    with FIT.open("x") as f:
        f.write(json.dumps(payload, default=lambda x:x.tolist(), allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
