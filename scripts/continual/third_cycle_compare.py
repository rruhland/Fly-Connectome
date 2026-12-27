"""CL1911. Check the distilled action and need for a material-specific choice."""
from pathlib import Path
import numpy as np

from . import third_cycle_search as study, third_cycle_practice as fit
from . import third_cycle_shared_score as earlier
from .third_cycle_practice import ROOT, MODEL, actor, pair, train, films, sessions

RESULT = ROOT/"distilled_scores.json.gz"
ROLES = ("regression", "mixed", "damping", "frozen")


def main():
    source = pair.read(MODEL)
    files = [MODEL, earlier.RESULT, Path(__file__), Path(earlier.__file__), *map(Path, source["pins"])]
    assert films.src.pins(files[4:]) == source["pins"]
    prior = {(r["law"], r["i"]):r for r in pair.read(earlier.RESULT)["rows"]}
    params = np.array([source["picks"][k] for k in ROLES[:3]])
    rows = {}
    with pair.runtime() as (play, sim):
        for law, i, film, e, ref in study.examples(files):
            study.verify(e, film, ref, play, sim)
            cut = e["revision"]
            x = actor.apply(e["control"], e["horizon"], cut, params)
            u, q, records = train.grade.evaluate(e, film, x, play, sim)
            uf, qf, fixed = train.grade.evaluate(e, film, x[1:2], play, sim, "fixed")
            u, q, records = np.vstack([u, uf]), np.vstack([q, qf]), records+fixed
            a, b = e["r"]["start"]+cut, e["stop"]
            assert (u[:3,:a] == e["rehearsal"][:a]).all()
            np.testing.assert_array_equal(u[3,:a,1:4], prior[law,i]["fixed"]["rehearsal"]["pitch"][:a])
            low, high = pair.common.grade(sim, e, u)
            original = prior[law,i]["carry"]["rehearsal"]
            for j, v in enumerate(records):
                np.testing.assert_array_equal(low[:,j], v["shifts"])
                tape = np.pad(u[j], ((0, max(0, b+15-len(u[j]))), (0, 0)), mode="edge")
                measured = earlier.audit.arm.measured(e["p"][0], tape)
                np.testing.assert_allclose(measured[:len(q[j]),1:4], q[j], atol=1.e-8, rtol=0)
                tail = np.linalg.norm(np.diff(measured[b:b+16], axis=0), axis=1).sum()
                v.update(upper=high[:,j], pitch=u[j,:,1:4].astype(int), complete=tail)
                v["protected"] = earlier.grade.passes(original, v)
            rows[law,i] = dict(panel=law, i=i, seed=film["seed"], base=original, rehearsal=original,
                               **dict(zip(ROLES, records, strict=True)))
    report = {}
    for name, slots in (("practice", range(4)), ("later", range(4, 6))):
        report[name] = {}
        for role in ("base", *ROLES):
            results = [v for v in rows.values() if v["i"]%6 in slots]
            summary = study.prior.study.stats(results, role)
            if role != "base":
                pairs = [earlier.conflict([rows[k,i] for k in ("constant", "speed")], role)
                         for i in range(24) if i%6 in slots]
                summary.update(pairs=pairs, shared=sum(p["shared"] for p in pairs),
                               separate=sum(p["separate"] for p in pairs))
            report[name][role] = summary
            print(name, role, summary["n"], summary["high"], summary["reach"][:4],
                  summary.get("shared"), summary.get("separate"), flush=True)
    sessions.base.write(RESULT, dict(rows=list(rows.values()), report=report,
                                     pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
