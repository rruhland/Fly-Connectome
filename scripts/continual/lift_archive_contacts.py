"""CL1759 post hoc. Diagnose changes on the first unequal nominal contact."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import lift_archive_extra as extra
from .lift_archive_extra import fit, rule, screen, films

OUT = fit.ROOT/"contacts.json.gz"


def contrast(actual, plane, grade, e, p, row, indices):
    u = np.repeat(e["tape"][None], 2, axis=0)
    u[:, :, 1:4] = np.array(row["pitch"])[indices]
    hits, wide = actual(p, u), plane(p, u)
    n = np.stack([grade.counts(hits, e["deadline"], mm) for mm in (45, 50)])
    np.testing.assert_array_equal(n, np.array(row["phases"])[:, 6, indices])
    differs = np.flatnonzero(np.any(u[0] != u[1], axis=1))
    start = e["r"]["start"]
    first = int(differs[0]) if len(differs) else None
    address = int(n[0].min()+1)
    for j in range(2):
        np.testing.assert_array_equal(hits[j, :address], wide[j, :address])
    failed = int(np.argmin(n[0]))
    reason = grade.first_failure(wide[failed, address], e["deadline"])
    if n[0, 0] != n[0, 1]:
        assert reason and first is not None
    return dict(seed=row["seed"], panel=row["panel"], offer=row["offer"], indices=indices, n=n,
                start=start, cut=e["cut"], first=first, arrival=wide[:, 1],
                disagreement=address, contact=wide[:, address], reason=reason)


def main():
    from . import strike_lookup as study, delay_readout as assignment
    from . import repeat_cause as grade, sliding_impact as impact
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    paths = [films.OUT, extra.OUT, screen.RESULTS, fit.FIT]
    data, follow, initial, _ = [screen.read(p) for p in paths]
    files = [*paths, Path(__file__), Path(impact.__file__), impact.CONTACT, impact.sim.CPP,
             Path(grade.__file__), Path(assignment.__file__), Path(extra.__file__), Path(rule.__file__)]
    for d in (data, follow, initial):
        assert base.src.pins(list(map(Path, d["pins"]))) == d["pins"]
    code = impact.source()
    edge = "if(r>.076) return count;"
    assert code.count(edge) == 1
    diagnostic = code.replace(edge, "if(r>.076 && count==0) return count;")
    rows, selected = [], []
    with (impact.runtime() as ordinary, patch.object(impact, "source", return_value=diagnostic),
          impact.runtime() as plane):
        for r, example in zip(initial["rows"], fit.records(study, files, False), strict=True):
            e, p, x, state, old = example
            assert r["seed"] == old["seed"]
            fast = rule.ready_speed(state) > rule.CENTER
            idx = 1+rule.INDEX if fast else 0
            out = contrast(ordinary, plane, grade, e, p, r, [0, idx])
            rows.append(dict(condition="discovery", fast=fast, **out))
            # Columns 0, 1, 2, 3 give base, gate, reverse and always.
            selected.append({**r, "indices": [0, idx, 0 if fast else 1+rule.INDEX, 1+rule.INDEX],
                             "phases": np.array(r["phases"])})
        new = extra.examples(study, assignment, files, study.source.learned(), data["rows"])
        for (condition, panel, e, p, x, state), r in zip(new, follow["rows"], strict=True):
            assert (condition, panel, e["r"]["seed"]) == (r["condition"], r["panel"], r["seed"])
            assert r["fast"] == (rule.ready_speed(state) > rule.CENTER)
            out = contrast(ordinary, plane, grade, e, p, r, [0, 1])
            rows.append(dict(condition=condition, fast=r["fast"], **out))
    with patch.object(screen, "ROLES", rule.ROLES[:4]):
        summary = dict(all=screen.totals(selected),
                       fast=screen.totals([r for r in selected if r["indices"][1] and r["active"]]),
                       slow=screen.totals([r for r in selected if not r["indices"][1] and r["active"]]))
    fit.write(OUT, dict(rows=rows, discovery=summary, pins=base.src.pins(files), cpu=cpu()))
    print(cpu())


if __name__ == "__main__":
    main()
