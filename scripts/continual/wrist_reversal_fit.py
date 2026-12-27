"""CL1828. Paired practice for a monotone joint clock under timing shifts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import wrist_reversal as motor, context_reuse_play as previous
from .context_reuse_fit import practice

ROOT = Path("artifacts/cl1828_wrist_reversal")
FIT = ROOT/"fit.json"
PROTOCOL = ROOT/"PROTOCOL.md"
LOCK = "a3d2373f26dfd512723903c978842e8de6f8d49897ffdb2103006192fe457c8a"


def features(e, state):
    response = state[:24].reshape(3, 8)[:, :3].sum(1)
    side = practice.player.fit.projection(e["frames"])
    return motor.features(e["frames"], e["origin"], response, side)


def reward(h, end):
    v, z, radius, t = np.moveaxis(h[:, :, 1:4, :4], -1, 0)
    valid = (t > 0) & (t < end)
    good = valid & (v > .05)
    n = np.cumprod(good & (z >= .045), axis=-1)
    high = np.cumprod(good & (z >= .050), axis=-1)
    # Reward the weaker of the two lifts and incremental progress on a short second rise.
    margin = np.minimum((v-.05)/.12, (z-.045)/.025).clip(-1.25, 1.)
    margin = np.where(valid, margin-.10*radius/.076, -1.40)
    first, second = margin[..., 0], margin[..., 1]
    score = (1.1*n.sum(2)+.6*high.sum(2)+.6*n[..., 0]+.6*n[..., 1]
             +.55*np.minimum(first, second)+.22*first+.45*second)
    return .32*score[0]+.38*score.min(0)+.30*score.mean(0), n[0].sum(1)


def score(batch, feedback, w, play, sim):
    total, nominal = [], []
    for e in batch:
        z = motor.rates(e["x"], e["clock"], feedback, w)
        u, q = play(e["p"][0], e, z, np.repeat(e["state"][None], len(w), axis=0))
        practice.common.validate(e, u)
        h = np.stack([sim(p, u, e["setup"]) for p in e["times"]])
        value, n = reward(h, e["deadline"])
        cost = practice.common.base.motion.motion(e, q, u)[0]
        total.append(value-.23*cost)
        nominal.append(n)
    return np.mean(total, 0)-.002*np.mean(w*w, axis=(1, 2, 3)), np.sum(nominal, 0)


def main():
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == LOCK
    feedback = previous.load()
    files = practice.inputs() | set(previous.inputs()) | {PROTOCOL, Path(motor.__file__), Path(__file__)}
    records = list(practice.prepare(files))
    batch = [e for e in records if e["frames"] and e["p"][0][109] < .7]
    assert len(batch) == 79
    for e in batch:
        e["clock"] = features(e, e["state"])
    zero = mean = best = np.zeros(motor.SIZE)
    initial = np.broadcast_to([1.65, .84, .85, 1.35], motor.SIZE)
    sigma = initial
    rng = np.random.default_rng(1828001)
    trace = []
    with practice.engine.runtime() as (play, sim):
        practice.verify(records, play)
        for i in range(40):
            d = .65*rng.normal(size=(23, *motor.SIZE))+.76*rng.normal(size=(23, 1, 4, 4))
            w = np.concatenate(([zero, best, mean], mean+sigma*d, mean-sigma*d)).clip(-7., 7.)
            value, n = score(batch, feedback, w, play, sim)
            elite = np.argsort(-value, kind="stable")[:7]
            j = elite[0]
            best = w[j]
            mean = .30*mean+.70*w[elite].mean(0)
            sigma = np.maximum(.07*initial, .42*sigma+.58*w[elite].std(0))
            trace.append(dict(i=i, gain=value[j]-value[0], n=n[[0, j]], cpu=practice.cpu()))
            if (i+1) % 4 == 0:
                print(trace[-1], flush=True)
    payload = dict(w=best, history=trace, seeds=[e["r"]["seed"] for e in batch],
                   pins=practice.pins(files), cpu=practice.cpu())
    with FIT.open("x") as f:
        f.write(json.dumps(payload, default=lambda x:x.tolist(), allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
