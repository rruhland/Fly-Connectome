"""CL1855. Fit shared feedback gains on past weak rebound practice."""
from pathlib import Path
import numpy as np

from . import rate_message_fit as practice, travel_rate as motor
from .kernel_recall_film import base, src, pair

ROOT = Path("artifacts/cl1855_travel_rate")
FIT = ROOT/"fit.json.gz"
CENTER = np.array([.85, 6., .95, -.25, 0., 1.3, 0., 0., 0., 0., 0., 0.])
SPREAD = np.array([.24, 1.6, .33, 1.35, 1.4, 1.5, .7, 1., 2., 1., 1., 1.])


def reward(h, end):
    v, z, t = (h[:, :, 1:4, k] for k in (0, 1, 3))
    valid = (t>0) & (t<end)
    power = np.cumprod(valid & (v>.05) & (z>=.045), axis=-1)
    high = np.cumprod(valid & (v>.05) & (z>=.050), axis=-1)
    low = np.minimum((z-.045)/.017, (v-.05)/.14)
    margin = np.where(valid, low.clip(-1., 1.), -1.)[:, :, :2].min(2)
    score = (1.2*power.sum(2)+.4*high.sum(2)+.6*margin+.55*power[:, :, 0])
    value = .45*score[0]+.3*score.min(0)+.25*score.mean(0)
    return value, power.sum(2)


def score(batch, w, play, sim):
    result = []
    for e in batch:
        a = motor.rates(e["landing"], e["available"], w)
        u, q = play(e["p"][0], e, a, np.repeat(e["state"][None], len(w), axis=0))
        practice.common.validate(e, u)
        h = np.stack([sim(p, u, e["setup"]) for p in e["times"]])
        value, n = reward(h, e["deadline"])
        cost, turn, issue, tail = practice.common.base.motion.motion(e, q, u)
        v = (value-.13*turn-.095*issue-.2*cost-.13*np.maximum(0., tail-tail[0])
             -.45*((n[0]==0)&(n[0, 0]>0)))
        result.append([v, n[0], n[0]>0, n[0]>=2, n.min(0), turn, issue])
    return np.sum(result, axis=0)


def main():
    files = practice.inputs()|{ROOT/"PROTOCOL.md", Path(__file__), Path(practice.__file__),
                               Path(motor.__file__), pair.run.CPP}
    batch = list(practice.prepare(files))
    weak = [e for e in batch if e["frames"] and e["p"][0][109]<.7]
    assert (len(batch), len(weak)) == (160, 79)
    for e in weak:
        e["available"] = motor.describe(e["frames"], e["origin"], e["state"])
    rng = np.random.default_rng(1855001)
    mean, sd, keep, log = CENTER, SPREAD, CENTER[None], []
    with pair.runtime() as (play, sim):
        practice.verify(batch, play)
        for k in range(32):
            n = max(9, round(29*.92**k))
            z = rng.normal(size=(n, len(CENTER)))*sd
            w = np.concatenate((np.zeros_like(CENTER)[None], keep, mean[None], mean+z, mean-z))
            w = np.clip(w, CENTER-3*SPREAD, CENTER+3*SPREAD)
            w[0] = 0.
            w[:, 0] = w[:, 0].clip(0., 1.)
            stats = score(weak, w, play, sim)
            order = np.argsort(-stats[0, 1:], kind="stable")+1
            keep = w[order[:3]]
            elite = w[order[:max(5, n//3)]]
            mean = .21*mean+.79*elite.mean(0)
            sd = np.maximum(.05*SPREAD, .35*sd+.65*elite.std(0))
            log.append(dict(k=k, n=len(w), w=keep[0], base=stats[:, 0], best=stats[:, order[0]]))
            print(k, stats[:, 0].round(2), stats[:, order[0]].round(2), pair.cpu(), flush=True)
    base.write(FIT, dict(w=keep[0], log=log, pins=src.pins(list(files)), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
