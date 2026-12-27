"""CL1911. Hindsight mechanical search. No fitted command is deployed."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import motor_rehearsal as prior, third_cycle as envelope
from .motor_rehearsal import train, actor, pair, sessions, films

ROOT = Path("artifacts/cl1911_third_cycle")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "6f54e11e061ba4d2446483d84124c83f8fe8d3e522269fb676b743db1bc94a68"
MODEL = ROOT/"teachers.json.gz"
MODES = ("activation", "revision")


def examples(files):
    w = np.array(pair.read(prior.fitpath("rehearsal"))["w"])
    ref = pair.read(prior.RESULT)["rows"]
    by_key = {(r["panel"], r["i"]):r for key in ("practice", "later") for r in ref[key]}
    for split in (True, False):
        for law, i, film, e in train.examples(files, split):
            e["control"] = actor.rates(e["x"], e["horizon"], w[None])[0]
            e["revision"] = next((j for j, z in enumerate(e["frames"]) if z["effect"]["n"] >= 1), len(e["x"]))
            yield law, i, film, e, by_key[law,i]


def verify(e, film, ref, play, sim):
    p, = e["p"]
    u, q = play(p, e, np.stack([e["x"], e["control"]]), np.repeat(e["state"][None], 2, axis=0))
    pair.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in film["trace"][16:]], atol=1.e-8, rtol=0)
    grades = pair.common.grade(sim, e, u)
    hits = sim(p, u, e["setup"])
    for j, role in enumerate(("base", "rehearsal")):
        np.testing.assert_array_equal(u[j,:,1:4], ref[role]["pitch"])
        np.testing.assert_array_equal(grades[:,:,j], [ref[role]["shifts"], ref[role]["upper"]])
        np.testing.assert_allclose(hits[j,hits[j,:,3]>0,:5], ref[role]["hits"], atol=1.e-7, rtol=0)
    e["motions"] = train.metrics(e, q, u, film)
    e["rehearsal"] = u[1]


def margin(h, deadline):
    """Smallest graded surplus in mm, with partial credit for other lifts."""
    v, z, r, t = np.moveaxis(h[...,1:4,:4], -1, 0)
    live = (t > 0) & (t < deadline)
    excess = np.minimum(1.e3*z-45., 140.*(v-.05))
    penalty = -55.-180.*np.maximum(0., r-.076)
    return np.where(live, excess.clip(-50., 22.), penalty)


def sample(rng, mean, std):
    noise = rng.normal(size=(47, len(mean)))
    # Correlate the requested rates across pitch axes, retaining independent variation.
    shared = rng.normal(size=(47, 6, 1))
    noise[:,6:] = (.72*noise[:,6:].reshape(47, 6, 3)+.69*shared).reshape(47, -1)
    out = np.vstack([mean, mean+noise*std])
    out[:,0] = out[:,0].clip(-4., 1.)
    out[:,1:3] = out[:,1:3].clip(4., 9.)
    out[:,3:6] = out[:,3:6].clip(-2., 2.)
    peaks = out[:,6:].reshape(len(out), 6, 3)
    peaks[:] = peaks.clip(-18., 18.)
    peaks[:,1::2] = np.minimum(peaks[:,1::2], 0.)
    return out


def rollout(e, film, play, sim, w, cut, shifts, suppress=False):
    p, = e["p"]
    x = envelope.requests(e["control"], e["horizon"], w, cut, suppress)
    u, q = play(p, e, x, np.repeat(e["state"][None], len(x), axis=0))
    pair.common.validate(e, u)
    if cut:
        end = e["r"]["start"]+cut
        assert (u[:,:end] == e["rehearsal"][:end]).all()
    h = np.stack([sim(pair.fit.timing.desynchronize(p, j), u, e["setup"]) for j in shifts])
    margin_mm = margin(h, e["deadline"])
    m = margin_mm.min(axis=2)
    grade = m.min(axis=0)+.22*m.mean(axis=0)+.17*margin_mm.mean(axis=(0, 2))
    measured, issued, speed, jerk = train.metrics(e, q, u, film)
    a, b, s, j = e["motions"][:,0]
    cost = (np.maximum(measured-a, 0)+np.maximum(issued-b, 0)
            +24*np.maximum(abs(speed/s-1)-.035, 0)+12*np.maximum(jerk/j-.95, 0))
    return grade, cost, u, q, h


def optimise(e, film, play, sim, cut, seed):
    rng = np.random.default_rng(seed)
    mean, std = envelope.MEAN.copy(), envelope.SCALE.copy()
    finalists = []
    for it in range(28):
        pop = sample(rng, mean, std)
        shifts = (0,) if it < 9 else (0, -6, 6)
        grade, cost, *_ = rollout(e, film, play, sim, pop, cut, shifts)
        clean = grade-1.3*cost
        finalists.extend((pop[grade.argmax()], pop[clean.argmax()]))
        objective = grade-(.08 if it < 17 else .5)*cost
        elite = pop[np.argsort(-objective, kind="stable")[:9]]
        mean = .23*mean+.77*elite.mean(axis=0)
        std = np.maximum(.065*envelope.SCALE, .22*std+.78*elite.std(axis=0))
    return np.unique(finalists, axis=0)


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    files = [*train.inputs(), PLAN, Path(__file__), Path(envelope.__file__), Path(prior.__file__),
             prior.RESULT, prior.fitpath("rehearsal")]
    rows = []
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in examples(files):
            verify(e, film, ref, play, sim)
            options = {}
            for mode, cut in zip(MODES, (0, e["revision"]), strict=True):
                w = optimise(e, film, play, sim, cut, 1911000+i)
                grade, cost, _, _, h = rollout(e, film, play, sim, w, cut, range(-6, 7))
                scores = np.stack([train.menu.counts(t, e["deadline"])[0] for t in h])
                options[mode] = dict(w=w, cut=cut, grade=grade, cost=cost, scores=scores)
            rows.append(dict(i=i, law=law, seed=film["seed"], **options))
            print(law, i, round(pair.cpu(), 2), [(v["scores"][6].max(), v["scores"].min(0).max())
                                                for v in options.values()], flush=True)
    sessions.base.write(MODEL, dict(rows=rows, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
