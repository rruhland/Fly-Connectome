"""CL1911. Reissue selected mechanical trials, ablate recovery and transfer."""
from pathlib import Path

import numpy as np

from . import third_cycle_search as study, third_cycle_grade as grade, motion_alternative as arm
from .third_cycle_search import ROOT, MODEL, MODES, pair, sessions, train, films

RESULT = ROOT/"results.json.gz"


def evaluate(e, film, ref, play, sim, w, cut, suppress=False):
    values, costs, u, q, h = study.rollout(e, film, play, sim, w, cut, range(-6, 7), suppress)
    low, high = [np.stack([train.menu.counts(t, e["deadline"], mm)[0] for t in h]) for mm in (45, 50)]
    start, stop = e["r"]["start"], e["stop"]
    out = []
    for j in range(len(w)):
        motion = train.grade.prior.verifier.quality.movement(u[j], q[j], start, stop, film)
        tape = np.pad(u[j], ((0, max(0, stop+15-len(u[j]))), (0, 0)), mode="edge")
        measured = arm.measured(e["p"][0], tape)
        np.testing.assert_allclose(measured[:len(q[j]),1:4], q[j], atol=1.e-8, rtol=0)
        tail = np.linalg.norm(np.diff(measured[stop:stop+16], axis=0), axis=1).sum()
        trial = dict(w=w[j], cut=cut, shifts=low[:,j], upper=high[:,j], n=low[6,j], high=high[6,j],
                     floor=low[:,j].min(), strong=high[:,j].min(), motion=motion, complete=tail,
                     margin=values[j], cost=costs[j], hits=h[6,j,:5,:5], pitch=u[j,:,1:4].astype(int))
        trial.update(protected=grade.passes(ref["base"], trial), retained=grade.passes(ref["rehearsal"], trial))
        out.append(trial)
    return out


def own(e, film, ref, play, sim, model):
    w = np.array(model["w"])
    cut = model["cut"]
    trials = evaluate(e, film, ref, play, sim, w, cut)
    np.testing.assert_array_equal([t["shifts"] for t in trials], np.array(model["scores"]).T)
    np.testing.assert_allclose([t["margin"] for t in trials], model["grade"], atol=1.e-10)
    j = max(range(len(trials)), key=lambda k:grade.priority(trials[k]))
    robust = np.flatnonzero([t["floor"] >= 3 for t in trials])
    flags = [np.any([trials[k]["protected"][s] for k in robust]) for s in range(5)]
    record = dict(best=trials[j], screen=flags, witnesses=robust,
                  motion_flags=[v["protected"] for v in trials])
    if len(robust):
        erased = evaluate(e, film, ref, play, sim, w[robust], cut, True)
        record.update(suppress=erased[list(robust).index(j)], erased=[v["floor"] for v in erased],
                      erased_nominal=[v["n"] for v in erased])
    return record


def main():
    cache = pair.read(MODEL)
    files = [Path(__file__), Path(grade.__file__), Path(arm.__file__), MODEL, *map(Path, cache["pins"])]
    assert films.src.pins(files[4:]) == cache["pins"]
    examples = list(study.examples(files))
    rows, lookup = [], {}
    with pair.runtime() as (play, sim):
        for (law, i, film, e, ref), r in zip(examples, cache["rows"], strict=True):
            assert (law, i, film["seed"]) == (r["law"], r["i"], r["seed"])
            study.verify(e, film, ref, play, sim)
            row = dict(law=law, i=i, seed=r["seed"], horizon=e["horizon"], start=e["r"]["start"],
                       stop=e["stop"], base=ref["base"], rehearsal=ref["rehearsal"])
            for mode in MODES:
                row[mode] = own(e, film, ref, play, sim, r[mode])
            rows.append(row)
            lookup[law,i] = row
            if len(rows)%8 == 0:
                print("screened", len(rows), pair.cpu(), flush=True)
        for law, i, film, e, ref in examples:
            row = lookup[law,i]
            other = "constant" if law == "speed" else "speed"
            for mode in MODES:
                candidates = [lookup[other,i]]
                if i%6:
                    candidates.append(lookup[law,i-1])
                w = np.stack([v[mode]["best"]["w"] for v in candidates])
                tests = evaluate(e, film, ref, play, sim, w, row[mode]["best"]["cut"])
                row[mode]["paired"] = tests[0]
                if i%6:
                    row[mode]["later"] = tests[1]
    report = {k:{mode:grade.summarize([r for r in rows if r["law"] == k], mode)
                 for mode in MODES} for k in ("constant", "speed")}
    sessions.base.write(RESULT, dict(rows=rows, report=report, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
