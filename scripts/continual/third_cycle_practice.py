"""CL1911. Offline regression and mixed-material physical practice."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import third_cycle_search as study, third_cycle_distill as actor
from .third_cycle_search import ROOT, pair, train, films, sessions, envelope

PLAN = ROOT/"DISTILL.md"
TEACHERS = ROOT/"results.json.gz"
MODEL = ROOT/"distill.json.gz"


def warmup():
    rows, labels = [], []
    for row in pair.read(TEACHERS)["rows"]:
        if row["law"] != "speed" or row["i"]%6 >= 4:
            continue
        trial = row["revision"]["best"]
        if trial["floor"] < 3:
            continue
        n, h, cut = row["stop"]-row["start"], row["horizon"], trial["cut"]
        rows.append(actor.basis(n, h)[cut:])
        rates = envelope.rates(n, h, np.asarray(trial["w"])[None])
        labels.append(rates[0,cut:].mean(axis=1))
    def solve(x, y):
        out = np.linalg.solve(x.T@x+.018*np.eye(actor.N), x.T@y)
        return np.r_[out, np.zeros_like(out)]
    return np.stack([np.zeros(2*actor.N), solve(np.vstack(rows), np.concatenate(labels)),
                     *(solve(x, y) for x, y in zip(rows, labels, strict=True))])


def scores(batch, w, play, sim, shift):
    all_scores = []
    for law, film, e in batch:
        x = actor.apply(e["control"], e["horizon"], e["revision"], w)
        p, = e["p"]
        u, q = play(p, e, x, np.repeat(e["state"][None], len(w), axis=0))
        pair.common.validate(e, u)
        h = sim(pair.fit.timing.desynchronize(p, shift), u, e["setup"])
        n = train.menu.counts(h, e["deadline"])[0]
        high = train.menu.counts(h, e["deadline"], 50)[0]
        measured, issued, speed, jerk = train.metrics(e, q, u, film)
        m, i, s, j = e["motions"][:,1]
        a = (n+.35*high+1.6*(n>=3)+.55*(high>=3)-2.5*(n==0)
             -.8*np.maximum(0, e["scores"][shift+6]-n)-.19*np.maximum(measured-m, 0)
             -.12*np.maximum(issued-i, 0)-2.1*np.maximum(jerk/j-1, 0)
             -2.1*np.maximum(abs(speed/s-1)-.04, 0))
        all_scores.append([a, n, n>=3])
    mask = [law == "speed" for law, _, _ in batch]
    return np.asarray([np.mean(all_scores, axis=0), np.mean(np.asarray(all_scores)[mask], axis=0)])


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "7d97bb92d8a71dea252463a151ce22295486baea69d62785ad489266f445a200"
    files = [PLAN, TEACHERS, Path(__file__), Path(study.__file__), Path(actor.__file__), Path(envelope.__file__),
             study.prior.RESULT, study.prior.fitpath("rehearsal"), *train.inputs()]
    rng = np.random.default_rng(1911102)
    batch = []
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in study.examples(files):
            if i%6 < 4:
                study.verify(e, film, ref, play, sim)
                e["scores"] = ref["rehearsal"]["shifts"]
                batch.append((law, film, e))
        assert len(batch) == 32
        def score(w):
            return np.mean([scores(batch, w, play, sim, shift) for shift in (-6, 0, 6)], axis=0)
        starts = warmup()
        first = score(starts)
        mean = starts[first[0,0].argmax()]
        scale = np.repeat([2.8, 1.35], actor.N)
        std = scale.copy()
        pool = [mean]
        for it in range(30):
            pop = np.vstack([mean, mean+rng.normal(size=(39, len(mean)))*std]).clip(-28., 28.)
            a = scores(batch, pop, play, sim, (0, -4, 0, 4)[it%4])
            top = pop[np.argsort(-a[0,0], kind="stable")[:9]]
            pool.extend([top[0], pop[a[1,0].argmax()]])
            mean = .24*mean+.76*top.mean(axis=0)
            std = np.maximum(.06*scale, .28*std+.72*top.std(axis=0))
        w = np.vstack([starts, pool])
        values = score(w)
        picks = dict(regression=pool[0], mixed=w[values[0,0].argmax()], damping=w[values[1,0].argmax()])
        print(values[0,:,values[0,0].argmax()], values[1,:,values[1,0].argmax()], pair.cpu())
    sessions.base.write(MODEL, dict(w=w, values=values, starts=first, picks=picks,
                                    pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
