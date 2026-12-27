"""CL1911. Test whether earlier direct braking preserves motion and all grades."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import third_cycle_search as study, third_cycle_repair as repair
from .third_cycle_search import pair, train, films, sessions, ROOT

PLAN = ROOT/"BRAKE.md"
RESULT = ROOT/"braking.json.gz"
OPTIONS = [(0, 1.)]+[(j, g) for j in range(10, 17) for g in (0., .25, .50)]


def batch(e, w, trials):
    corrections = np.asarray([v["correction"] for v in trials])
    x = repair.adjust(e, w, corrections)
    y = np.repeat(x[None], len(OPTIONS), axis=0)
    for i, (delay, retain) in enumerate(OPTIONS[1:], 1):
        cut = int(np.ceil(e["horizon"]+delay))
        y[i,:,cut:,2:] = 0.
        y[i,:,cut:,4::11] = 2.4
        y[i,:,cut:,5::11] = 8.*retain-2.56
    return y.reshape(-1, len(e["x"]), 35)


def verify(e, film, ref, trials, w, play, sim):
    p, = e["p"]
    x = batch(e, w, trials)
    u, q = play(p, e, x, np.repeat(e["state"][None], len(x), axis=0))
    pair.common.validate(e, u)
    np.testing.assert_array_equal(u[:len(trials),:,1:4], [t["pitch"] for t in trials])
    low, high = pair.common.grade(sim, e, u)
    a, b, speed, jerk = train.metrics(e, q, u, film)
    masks = {}
    start, stop = e["r"]["start"], e["stop"]
    for name in ("rehearsal", "base"):
        r = ref[name]
        m = r["motion"]["measured"]["axes"]["arm"]
        valid = np.all(low>=np.array(r["shifts"])[:,None], 0) & np.all(high>=np.array(r["upper"])[:,None], 0)
        turns = (a<=r["motion"]["measured"]["rapid"]) & (b<=r["motion"]["issued"]["rapid"])
        smooth = (abs(speed/m["speed"]-1.)<=.05) & (jerk<=m["jerk_per_speed"]+1.e-7)
        masks[name] = np.logical_and.accumulate([valid & (low.min(0)>=3), turns, smooth])
    ids = np.flatnonzero(masks["rehearsal"][2] | masks["base"][2])
    records = []
    for index in ids:
        option, prior = divmod(index, len(trials))
        tape = np.pad(u[index], ((0,max(0,stop+15-len(u[index]))),(0,0)), mode="edge")
        measured = repair.check.arm.measured(p, tape)
        np.testing.assert_allclose(measured[:len(q[index]),1:4], q[index], atol=1.e-8, rtol=0)
        travel = np.linalg.norm(np.diff(measured[stop:stop+16], axis=0), axis=1).sum()
        motion = train.grade.prior.verifier.quality.movement(u[index], q[index], start, stop, film)
        r = dict(option=OPTIONS[option], parent=prior, pitch=u[index,:,1:4].astype(int),
                 hits=sim(p, u[index:index+1], e["setup"])[0,:5,:5],
                 shifts=low[:,index], upper=high[:,index], motion=motion, complete=travel)
        r.update({k:repair.grade.passes(ref[k], r) for k in masks})
        records.append(r)
    flags = {k:[*v[:2].any(axis=1), *(any(r[k][j] for r in records) for j in range(2,5))]
             for k, v in masks.items()}
    return dict(flags=flags, kept=records, n=len(x), floor=low.min(0), strong=high.min(0))


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "6a8f4c8b7c35f950bc46a745a0359be21f3df3254f99cdb66fea427440bc400b"
    files = [PLAN, repair.RESULT, repair.fit.MODEL, Path(__file__), Path(repair.__file__),
             Path(repair.grade.__file__), Path(study.__file__), study.prior.RESULT,
             study.prior.fitpath("rehearsal"), *train.inputs()]
    candidates = {r["i"]:r for r in pair.read(repair.RESULT)["rows"]}
    w = np.array(pair.read(repair.fit.MODEL)["picks"]["mixed"])
    rows = []
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in study.examples(files):
            if law == "speed" and i in candidates:
                study.verify(e, film, ref, play, sim)
                v = verify(e, film, ref, candidates[i]["trials"], w, play, sim)
                rows.append(dict(seed=film["seed"], i=i, **v))
                print(i, round(pair.cpu(), 2), v["flags"], len(v["kept"]), flush=True)
    assert len(rows) == len(candidates)
    sessions.base.write(RESULT, dict(rows=rows, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
