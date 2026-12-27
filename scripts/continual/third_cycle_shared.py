"""CL1911. Compare training with the same budget after one or two public lows."""
from pathlib import Path
from hashlib import sha256

import numpy as np

from . import third_cycle_search as study, third_cycle_response as actor
from .third_cycle_search import ROOT, pair, train, films, sessions

PLAN = ROOT/"SHARED.md"
MODEL = ROOT/"shared.json.gz"


def evaluate(e, film, n, w, play, sim, shift):
    p, = e["p"]
    cut = actor.available(e["frames"], n)
    x = actor.apply(e["control"], e["horizon"], cut, w)
    u, q = play(p, e, x, np.repeat(e["state"][None], len(w), axis=0))
    pair.common.validate(e, u)
    end = e["r"]["start"]+cut
    assert (u[:,:end] == e["rehearsal"][:end]).all()
    h = sim(pair.fit.timing.desynchronize(p, shift), u, e["setup"])
    powers = train.menu.counts(h, e["deadline"])[0]
    high = train.menu.counts(h, e["deadline"], 50)[0]
    margin = study.margin(h[None], e["deadline"])[0]
    measured, issued, speed, jerk = train.metrics(e, q, u, film)
    m, i, s, j = e["motions"][:,1]
    missed = np.maximum(0, e["scores"][shift+6]-powers)
    return (powers+.45*high+1.4*(powers>=3)+.038*margin.min(axis=1)+.016*margin[:,2]
            -2.2*missed-4.*(powers == 0)-.29*np.maximum(measured-m, 0)-.18*np.maximum(issued-i, 0)
            -1.8*np.maximum(jerk/j-1, 0)-2.*np.maximum(abs(speed/s-1)-.04, 0))


def learn(batch, n, play, sim):
    def score(w, shift):
        return np.mean([evaluate(e, film, n, w, play, sim, shift) for film, e in batch], axis=0)
    rng = np.random.default_rng(1911101)
    scale = np.repeat([10., 3.], actor.N)
    std = scale.copy()
    mean = np.zeros_like(std)
    best = [mean]
    for j in range(26):
        pop = np.vstack([mean, mean+std*rng.normal(size=(39, len(std)))]).clip(-25., 25.)
        value = score(pop, (0, -4, 0, 4)[j%4])
        top = pop[np.argsort(-value, kind="stable")[:8]]
        best.append(top[0])
        mean = .22*mean+.78*top.mean(0)
        std = np.maximum(.055*scale, .28*std+.72*top.std(0))
        if j%6 == 0:
            print(n, j, pair.cpu(), flush=True)
    finalists = np.stack(best)
    scores = np.array([score(finalists, shift) for shift in (0, -6, 6)])
    return dict(w=finalists[scores.mean(axis=0).argmax()], finalists=finalists, scores=scores)


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "7fa7177c6d913043166d34af8c06fad77f4045d3860cea9560ce3e6df2a32d66"
    files = [PLAN, Path(__file__), Path(actor.__file__), Path(study.__file__), study.prior.RESULT,
             study.prior.fitpath("rehearsal"), *train.inputs()]
    batch = []
    with pair.runtime() as (play, sim):
        for _, i, film, e, ref in study.examples(files):
            if i%6 < 4:
                study.verify(e, film, ref, play, sim)
                e["scores"] = ref["rehearsal"]["shifts"]
                batch.append((film, e))
        assert len(batch) == 32
        fits = {n:learn(batch, n, play, sim) for n in (1, 2)}
    sessions.base.write(MODEL, dict(fits=fits, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
