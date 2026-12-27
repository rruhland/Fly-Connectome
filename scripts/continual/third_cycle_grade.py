"""CL1911. Motion screens and transfer accounting on scored physical trials."""
import numpy as np


def passes(base, trial):
    a, b = base["motion"], trial["motion"]
    grades = all(np.all(np.asarray(trial[k]) >= base[k]) for k in ("shifts", "upper"))
    turns = all(b[s]["rapid"] <= a[s]["rapid"] for s in ("issued", "measured"))
    def comparable(signal):
        x, y = (v[signal]["axes"]["arm"] for v in (a, b))
        return .95*x["speed"] <= y["speed"] <= 1.05*x["speed"] and y["jerk_per_speed"] <= x["jerk_per_speed"]
    tail = trial["complete"] <= base["complete"]+1.e-10
    return np.logical_and.accumulate([grades, turns, comparable("measured"), tail, comparable("issued")])


def priority(trial):
    """Prefer robust witnesses, then preservation, height, timing margin and motion."""
    return (trial["floor"] >= 3, trial["n"] >= 3, trial["floor"], trial["n"],
            int(np.sum(trial["protected"])), trial["strong"], trial["high"],
            trial["margin"]-.3*trial["cost"])


def changes(base, after):
    a, b = (np.asarray(x)[:,None] >= np.arange(1, 9) for x in (base, after))
    if a.shape != b.shape:
        raise ValueError("Unpaired comparisons")
    return dict(n=b.sum(), reach=b.sum(axis=0), gained=(b & ~a).sum(axis=0),
                lost=(a & ~b).sum(axis=0))


def summarize(rows, mode):
    baseline = [r["base"]["n"] for r in rows]
    rehearsal = [r["rehearsal"]["n"] for r in rows]
    selected = [r[mode]["best"] for r in rows]
    robust = [v for v in selected if v["floor"] >= 3]
    out = dict(base=changes(baseline, baseline), rehearsal=changes(baseline, rehearsal),
               robust=len(robust), high=sum(v["strong"] >= 3 for v in selected),
               protected=[sum(v["protected"][i] for v in robust) for i in range(5)],
               recheck=[sum(r[mode]["screen"][i] for r in rows) for i in range(5)])
    for role in ("best", "paired", "later", "suppress"):
        cohort = [r for r in rows if role in r[mode]]
        trials = [r[mode][role] for r in cohort]
        n = [v["n"] for v in trials]
        out[role] = dict(offers=len(cohort), floor=sum(v["floor"] for v in trials),
                         robust=sum(v["floor"] >= 3 for v in trials),
                         vs_base=changes([r["base"]["n"] for r in cohort], n),
                         vs_rehearsal=changes([r["rehearsal"]["n"] for r in cohort], n))
    return out
