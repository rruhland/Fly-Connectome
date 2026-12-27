"""CL1911. Direct response transfer and per-pair opportunities."""
from pathlib import Path
import json

import numpy as np

from . import third_cycle_search as study, third_cycle_grade as grade, third_cycle_review as audit
from .third_cycle_shared import ROOT, MODEL, actor, train, pair, films, sessions
from .third_cycle_pick import PICK, select

RESULT = ROOT/"transfer.json.gz"


def outcomes(e, film, ref, play, sim, fits, learning):
    cuts = [actor.available(e["frames"], n) for n in (1, 2)]
    names = ["rehearsal", "one", "two"]
    x = np.vstack([e["control"][None], *[actor.apply(e["control"], e["horizon"], cut, np.asarray(f["w"])[None])
                                         for cut, f in zip(cuts, fits, strict=True)]])
    u, q, slots = train.grade.evaluate(e, film, x, play, sim, learning)
    low, high = pair.common.grade(sim, e, u)
    for j, cut in enumerate(cuts, 1):
        end = e["r"]["start"]+cut
        np.testing.assert_array_equal(u[j,:end], u[0,:end])
    for i, rec in enumerate(slots):
        stop = e["stop"]
        tape = np.pad(u[i], ((0,max(0,stop+15-len(u[i]))),(0,0)), mode="edge")
        measured = audit.arm.measured(e["p"][0], tape)
        np.testing.assert_allclose(measured[:len(q[i]),1:4], q[i], atol=1.e-8, rtol=0)
        cost = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0), axis=1).sum()
        rec.update(upper=high[:,i], pitch=u[i,:,1:4].astype(int), complete=cost)
        np.testing.assert_array_equal(rec["shifts"], low[:,i])
        rec["protected"] = grade.passes(slots[0], rec)
    if learning == "carry":
        np.testing.assert_array_equal(u[0], e["rehearsal"])
        np.testing.assert_array_equal(high[:,0], ref["rehearsal"]["upper"])
    return dict(zip(names, slots, strict=True))


def conflict(pairing, role):
    scores = np.array([[v["rehearsal"]["n"], v[role]["n"]] for v in pairing])
    eligible = np.array([v[role]["protected"] for v in pairing])
    both = np.column_stack((np.ones(2, bool), eligible))
    valid = np.where(both, scores[:,1:2], -100)
    base = scores[:,0]
    return dict(shared=np.maximum(valid.sum(0), base.sum()), separate=np.maximum(valid, base[:,None]).sum(0),
                gains=scores[:,1]-base, scores=scores)


def main():
    data = pair.read(MODEL)
    files = [MODEL, PICK, Path(__file__), Path(audit.__file__), Path(grade.__file__), *map(Path, data["pins"])]
    assert films.src.pins(files[5:]) == data["pins"]
    choice = json.loads(PICK.read_bytes())
    assert choice["w"] == select(data["fits"])["w"]
    fits = [data["fits"][str(j)] for j in (1, 2)]
    rows = {}
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in study.examples(files):
            study.verify(e, film, ref, play, sim)
            rows[law,i] = dict(law=law, i=i, seed=film["seed"], base=ref["base"],
                                **{k:outcomes(e, film, ref, play, sim, fits, k) for k in ("carry", "fixed")})
    report = {}
    for name, slots in (("practice", range(4)), ("later", range(4, 6))):
        subset = [v for v in rows.values() if v["i"]%6 in slots]
        report[name] = {}
        for mode in ("carry", "fixed"):
            detail = {}
            for role in ("rehearsal", "one", "two"):
                records = [dict(i=v["i"], panel=v["law"], base=v[mode]["rehearsal"], new=v[mode][role]) for v in subset]
                pairs = [conflict([rows[k,i][mode] for k in ("constant", "speed")], role)
                         for i in range(24) if i%6 in slots]
                metrics = study.prior.study.stats(records, "new")
                metrics.update(pairs=pairs, shared=sum(p["shared"] for p in pairs), separate=sum(p["separate"] for p in pairs))
                detail[role] = metrics
                print(name, mode, role, metrics["n"], metrics["high"], metrics["reach"][:4],
                      metrics["shared"], metrics["separate"], flush=True)
            report[name][mode] = detail
    sessions.base.write(RESULT, dict(rows=list(rows.values()), report=report,
                                     pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
