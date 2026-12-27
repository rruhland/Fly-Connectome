"""CL1911. Can a particular learned triple be retained with smoother joints?"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import third_cycle_search as study, third_cycle_practice as fit
from . import third_cycle_review as check, third_cycle_grade as grade
from .third_cycle_search import ROOT, pair, train, films, sessions

PLAN = ROOT/"REPAIR.md"
PRIOR = ROOT/"distilled_scores.json.gz"
RESULT = ROOT/"repair.json.gz"
KNOTS = np.arange(-2., 19., 1.5)


def adjust(e, w, correction):
    cut = e["revision"]
    x = fit.actor.apply(e["control"], e["horizon"], cut, w[None])
    out = np.repeat(x, len(correction), axis=0)
    phase = np.arange(cut, len(e["x"]))-e["horizon"]
    f = np.exp(-.5*((phase[:,None]-KNOTS)/1.15)**2)/1.85
    out[:,cut:,2::11] += f@correction
    return out


def actuate(e, play, w, correction):
    x = adjust(e, w, correction)
    u, q = play(e["p"][0], e, x, np.repeat(e["state"][None], len(x), axis=0))
    pair.common.validate(e, u)
    cut = e["r"]["start"]+e["revision"]
    assert (u[:,:cut] == e["rehearsal"][:cut]).all()
    return u, q


def loss(e, film, ref, play, sim, w, correction):
    p, = e["p"]
    u, q = actuate(e, play, w, correction)
    h = np.stack([sim(pair.fit.timing.desynchronize(p, k), u, e["setup"]) for k in (0, -6, 6)])
    m = study.margin(h, e["deadline"]).min(axis=(0, 2))
    turn, issued, speed, jerk = train.metrics(e, q, u, film)
    a, b, s, j = e["motions"][:,1]
    tape = u[:,e["r"]["start"]-1:e["stop"]+1]*(360./4096.)
    speed2, jerk2 = train.roughness(tape)
    orig = ref["rehearsal"]["motion"]["issued"]["axes"]["arm"]
    def penalty(v, z, v0, z0):
        ds, dz = abs(v/v0-1), z/z0-1
        return 13*np.maximum(ds-.046, 0)+4*np.maximum(dz+.01, 0)+.8*ds+.6*dz
    changes = np.maximum(0, turn-a)+np.maximum(0, issued-b)
    cost = (1.8*changes+penalty(speed, jerk, s, j)
            +.27*penalty(speed2, jerk2, orig["speed"], orig["jerk_per_speed"]))
    return cost+6.*(m<0)+.33*np.maximum(-m, 0)-.02*np.minimum(m, 4.)


def search(e, film, ref, play, sim, w):
    rng = np.random.default_rng(1911300+ref["i"])
    mean = np.zeros((len(KNOTS), 3))
    std = np.full_like(mean, 3.5)
    top = [mean]
    for _ in range(36):
        noise = rng.normal(size=(38,*mean.shape))
        changes = np.concatenate(([top[-1], mean], mean+std*noise))
        scores = loss(e, film, ref, play, sim, w, changes)
        elite = changes[np.argsort(scores, kind="stable")[:8]]
        mean = .25*mean+.75*elite.mean(0)
        std = np.maximum(.2, .25*std+.75*elite.std(0))
        top.append(elite[0])
    _, ids = np.unique(top, axis=0, return_index=True)
    return np.array(top)[np.sort(ids)]


def finalize(e, film, ref, play, sim, w, corrections):
    p, = e["p"]
    u, q = actuate(e, play, w, corrections)
    h = sim(p, u, e["setup"])
    low, high = pair.common.grade(sim, e, u)
    start, stop = e["r"]["start"], e["stop"]
    trials = []
    for j, tape in enumerate(u):
        motion = train.grade.prior.verifier.quality.movement(tape, q[j], start, stop, film)
        extended = np.pad(tape, ((0,max(0,stop+15-len(tape))),(0,0)), mode="edge")
        measured = check.arm.measured(p, extended)
        np.testing.assert_allclose(measured[:len(q[j]),1:4], q[j], atol=1.e-8, rtol=0)
        travel = np.linalg.norm(np.diff(measured[stop:stop+16], axis=0), axis=1).sum()
        trial = dict(correction=corrections[j], pitch=tape[:,1:4].astype(int), hits=h[j,:5,:5],
                     shifts=low[:,j], upper=high[:,j], floor=low[:,j].min(), strong=high[:,j].min(),
                     complete=travel, motion=motion)
        trial.update({k:grade.passes(ref[k], trial) & (trial["floor"]>=3) for k in ("rehearsal", "base")})
        trials.append(trial)
    assert trials[0]["floor"]>=3 and not corrections[0].any()
    return trials


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "1dd7a436b43d37c578b081fa66e4cd4f5e23af5610c040e51272e68d46f37b30"
    files = [PLAN, PRIOR, fit.MODEL, Path(__file__), Path(study.__file__), Path(check.arm.__file__),
             Path(fit.actor.__file__), Path(grade.__file__), study.prior.RESULT,
             study.prior.fitpath("rehearsal"), *train.inputs()]
    candidates = {r["i"]:r["mixed"] for r in pair.read(PRIOR)["rows"] if r["mixed"]["floor"]>=3}
    assert len(candidates) == 14
    w = np.asarray(pair.read(fit.MODEL)["picks"]["mixed"])
    records = []
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in study.examples(files):
            if law != "speed" or i not in candidates:
                continue
            study.verify(e, film, ref, play, sim)
            changes = search(e, film, ref, play, sim, w)
            trials = finalize(e, film, ref, play, sim, w, changes)
            np.testing.assert_array_equal(trials[0]["pitch"], candidates[i]["pitch"])
            flags = {k:np.any([v[k] for v in trials], axis=0) for k in ("rehearsal", "base")}
            records.append(dict(i=i, law=law, seed=ref["seed"], trials=trials, flags=flags))
            print(i, round(pair.cpu(), 2), flags["rehearsal"], flags["base"], flush=True)
    assert len(records) == len(candidates)
    sessions.base.write(RESULT, dict(rows=records, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
