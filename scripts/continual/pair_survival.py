"""CL1856. Compare point rewards with survival across heights."""
from pathlib import Path
import numpy as np

from . import travel_rate_fit as previous, travel_rate_score as screen
from .travel_rate_fit import motor, pair, practice, src, base, CENTER, SPREAD

ROOT = Path("artifacts/cl1856_pair_survival")
ROLES = ("survival", "point")


def feedback(h, end, role):
    if role not in ROLES:
        raise ValueError("Unrecognized power credit")
    v, z, t = (h[:, :, 1:4, k] for k in (0, 1, 3))
    mm = np.where((v>.05)&(t>0)&(t<end), z*1000., 0.)
    minimum = np.minimum.accumulate(mm, axis=2)
    n = (minimum>=45.).sum(2)
    pair_mm = minimum[:, :, 1]
    survival = np.clip((pair_mm-18.)/44., 0., 1.) if role=="survival" else (pair_mm>=45.)
    score = .8*(n>=1)+1.25*(n>=2)+3.3*survival-.98*((n==0)&(n[:, :1]>0))
    value = .54*score[0]+.25*score.min(0)+.21*score.mean(0)
    return value, n


def objective(batch, w, play, sim, role):
    result = []
    for e in batch:
        a = motor.rates(e["landing"], e["available"], w)
        u, q = play(e["p"][0], e, a, np.repeat(e["state"][None], len(w), axis=0))
        practice.common.validate(e, u)
        h = np.stack([sim(p, u, e["setup"]) for p in e["times"]])
        value, n = feedback(h, e["deadline"], role)
        cost, turn, issue, tail = practice.common.base.motion.motion(e, q, u)
        v = value-.032*(turn+issue)-.15*cost-.15*np.maximum(0., tail-tail[0])
        result.append([v, n[0], n[0]>0, n[0]>=2, n.min(0), turn, issue])
    stats = np.sum(result, axis=0)
    floor, measured, issued = stats[4:]
    stats[0] -= (.65*np.maximum(0, floor[0]-floor)+.18*np.maximum(0, measured-measured[0])
                 +.14*np.maximum(0, issued-issued[0]))
    return stats


def learn(batch, play, sim, role):
    rng = np.random.default_rng(1855001)
    mean, sd, keep, log = CENTER, SPREAD, CENTER[None], []
    for k in range(32):
        n = max(9, round(29*.92**k))
        z = rng.normal(size=(n, len(CENTER)))*sd
        w = np.concatenate((np.zeros_like(CENTER)[None], keep, mean[None], mean+z, mean-z))
        w = np.clip(w, CENTER-3*SPREAD, CENTER+3*SPREAD)
        w[0] = 0.
        w[:, 0] = w[:, 0].clip(0., 1.)
        stats = objective(batch, w, play, sim, role)
        order = np.argsort(-stats[0, 1:], kind="stable")+1
        keep = w[order[:3]]
        elite = w[order[:max(5, n//3)]]
        mean = .21*mean+.79*elite.mean(0)
        sd = np.maximum(.05*SPREAD, .35*sd+.65*elite.std(0))
        log.append(dict(k=k, n=len(w), w=keep[0], base=stats[:, 0], best=stats[:, order[0]]))
        print(k, stats[:, 0].round(2), stats[:, order[0]].round(2), pair.cpu(), flush=True)
    last = log[-1]
    winner = last["w"] if last["best"][0]>last["base"][0] else np.zeros_like(CENTER)
    return dict(w=winner, log=log)


def main():
    files = practice.inputs()|{ROOT/"PROTOCOL.md", Path(__file__), Path(practice.__file__),
                               Path(previous.__file__), Path(screen.__file__), previous.FIT,
                               Path(motor.__file__), pair.run.CPP}
    batch = list(practice.prepare(files))
    weak = [e for e in batch if e["frames"] and e["p"][0][109]<.7]
    assert (len(batch), len(weak)) == (160, 79)
    for e in weak:
        e["available"] = motor.describe(e["frames"], e["origin"], e["state"])
    with pair.runtime() as (play, sim):
        practice.verify(batch, play)
        models = {r:learn(weak, play, sim, r) for r in ROLES}
    base.write(ROOT/"fit.json.gz", dict(models=models, pins=src.pins(list(files)), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
