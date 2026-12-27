"""CL1828. Independent command reissue and scoring of responsive paired drops."""
from pathlib import Path
from time import sleep

import numpy as np
import scipy.special  # Pre-load before the deep simulator imports.

from . import wrist_reversal_play as experiment
from .wrist_reversal_play import ROOT, base, old, pair, previous, screen, src, study, transfer, trial

RESULT = ROOT/"play.json.gz"
room = transfer.room


def check(slot, role, r, p, state, w, play, sim):
    e = pair.example(slot, r, p, "active")
    x = room.apply(screen.land(e), room.basis(e["frames"]),
                   (w if role == "timed" else np.zeros_like(w))[None])
    u, q = play(p, e, x, state[None].copy(), detail=True)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in r["trace"][16:]],
                               atol=1.e-8, rtol=0.)
    for j, t in enumerate(e["frames"]):
        k = e["r"]["start"]+j
        np.testing.assert_array_equal(q[0, k, 6:9], t["encoder"])
        np.testing.assert_allclose(q[0, k, 3:6], t["rateReadout"]["body"], atol=1.e-9, rtol=0.)
    data, actual = screen.measure(e, p, u, q, sim, [role])
    np.testing.assert_allclose(actual[actual[:, 3] > 0, :5], np.asarray(e["r"]["expected"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0.)
    return data[role]


def one(i, files, constants, w, play, sim):
    slot, mode = study.slot(i), previous.mode(i)
    records, proof, ends, states = {}, {}, {}, {}
    for role in experiment.ROLES:
        with experiment.config(i, role, w):
            r, proof[role], ends[role], states[role] = old.verify(slot, mode, files)
            assert not proof[role]["removed"] and r["seed"] == 182801+i
        records[role] = r
    a, b = records.values()
    np.testing.assert_array_equal(*states.values())
    assert all(a[k] == b[k] for k in ("warm", "idle", "prefix", "release_z", "local_body", "level"))
    out = dict(seed=a["seed"], proof=proof, i=i, level=a["level"])
    if i >= 48:
        assert all(r["level"] is None and not any(t["started"] for t in r["trace"]) for r in (a, b))
        return out
    j = base.check.check.difference(a, b, True)
    if j is None:
        assert a["detections"] == b["detections"]
    else:
        stamp = next(t["obs"]["now"] for t in a["trace"] if t["i"] == j)
        before = [[d for d in r["detections"] if d["gate"]["read"] <= stamp] for r in (a, b)]
        assert before[0] == before[1]
    out.update(first=j, motion={})
    with experiment.config(i, "landing", w):
        p = old.mechanics(slot, a, constants)
        for role, r in records.items():
            with trial.config(slot):
                item, = base.check.compare(trial.group(slot), dict(prior=[r]), dict(prior=ends[role]))
            z = check(slot, role, r, p, states[role], w, play, sim)
            z["contacts"] = [v.tolist() if v is not None else None for v in z["contacts"]]
            z.pop("changed")
            out["motion"][role] = z
            out[role] = base.compact(item["prior"], r, z)
    return out


def summary(rows):
    assert [r["i"] for r in rows] == list(experiment.INDICES)
    trials = [r for r in rows if r["level"] is not None]
    assert len(trials) == 12
    stats = {k:base.total(trials, k) for k in experiment.ROLES}
    a, b = stats.values()
    d = np.subtract(b["scores"], a["scores"])
    omit = int(d.sum()-max(d))
    lost = sum(int(r["landing"]["n"] > 0 and r["timed"]["n"] == 0) for r in trials)
    advance = (omit > 0 and not lost and b["through"][1] > a["through"][1]
               and b["floor"] >= a["floor"] and b["strong"] >= a["strong"]
               and b["measured"]["rapid"] <= a["measured"]["rapid"])
    return dict(stats=stats, omit=omit, lost=lost, gains=int(d.clip(min=0).sum()),
                losses=int((-d).clip(min=0).sum()), advance=advance, delta=d,
                contacts=transfer.report.contact(trials, experiment.ROLES))


def main():
    files = [*experiment.inputs(), Path(__file__), Path(old.__file__), Path(base.check.__file__),
             Path(transfer.report.__file__), Path(base.outcomes.__file__)]
    w, _ = transfer.load()
    constants = old.archive.sim.constants()
    rows = []
    with room.runtime() as (play, sim):
        for i in experiment.INDICES:
            mark = ROOT/"timed"/f"cost-{previous.mode(i)}-{study.slot(i)}.json"
            for _ in range(120):
                if mark.exists():
                    break
                sleep(1)
            rows.append(one(i, files, constants, w, play, sim))
            print(i, pair.cpu(), flush=True)
    out = summary(rows)
    cost = sum(p["cpu"] for r in rows for p in r["proof"].values())
    print(out, flush=True)
    base.write(RESULT, dict(out, rows=rows, pins=src.pins(files), cpu=pair.cpu(), simulation=cost))


if __name__ == "__main__":
    main()
