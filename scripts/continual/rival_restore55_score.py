"""CL2055. Independent paired accounting on shared precontact windows."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_center_score as metrics
from . import rival_restore55_trial as test
from .rival_restore55_trial import body, source, ROOT, ERRORS, ROLES, pins, save, checked

DEVELOP = ROOT/"development.json"
REPORT = ROOT/"summary.json"
MEASURES = ("touch", "legal", "all_height")


def score(res):
    grades = res["grades"]
    return np.array([grades[0]["hit"], grades[0]["win"], all(g["win"] for g in grades)], int)


def comparison(rows, name, baseline):
    delta = np.array([score(r["results"][name])-score(r["results"][baseline]) for r in rows])
    groups = {}
    for d, r in zip(delta, rows, strict=True):
        groups.setdefault(r["index"][0], np.zeros(3, int))[:] += d
    return dict(gained=(delta > 0).sum(0).tolist(), displaced=(delta < 0).sum(0).tolist(),
                delta=delta.sum(0).tolist(), trimmed=(delta.sum(0)-np.max(list(groups.values()), 0).clip(0)).tolist(),
                games={str(k): g.tolist() for k, g in groups.items() if g.any()})


def tracking(rows):
    values = {k: [] for k in ROLES}
    for row in rows:
        n = 47
        for res in row["results"].values():
            g = res["grades"][0]
            n = min(n, len(res["q"]))
            if g["hit"]:
                n = min(n, (round(g["approach"][0]*480)+7)//8)
        start = row["meeting"]-12
        if n <= start:
            continue
        reference = np.asarray(row["results"]["stock"]["q"][start-1:n])
        for name, res in row["results"].items():
            error = np.asarray(res["q"][start-1:n])-reference
            velocity = np.diff(error, axis=0)*60
            values[name].append([np.mean(e*e) for e in (error[1:], velocity, error[-1], velocity[-1])])
    return {k: dict(n=len(v), rms=np.sqrt(np.mean(v, 0)).tolist()) for k, v in values.items()}


def combined(rows):
    return [dict(index=r["index"], family=r["family"], error=e, results=dict(
            stock=r["results"]["stock"], clean=r["results"]["clean"],
            **{k: r["results"][f"{e}_{k}"] for k in body.ROLES})) for r in rows for e in ERRORS]


def analyze(rows):
    assert all(tuple(r["results"]) == ROLES for r in rows)
    assert [r["index"] for r in rows] == sorted(r["index"] for r in rows)
    tx = tracking(rows)
    smooth = metrics.motion(rows, ROLES)
    totals = {}
    for name in ROLES:
        results = [r["results"][name] for r in rows]
        scores = np.array([score(x) for x in results])
        totals[name] = dict(earned=scores.sum(0).tolist(), tracking=tx[name], motion=smooth[name],
            grades=np.sum([[g["win"] for g in x["grades"]] for x in results], 0).tolist(),
            guard=sum(bool(x.get("guard", {}).get("reason")) for x in results),
            peak=float(abs(np.array([x["tape"] for x in results])).max()))
    both = combined(rows)
    contrasts = {}
    for role in body.ROLES:
        splits = dict(all=both, **{v:[r for r in both if r[f] == v] for f, vals in
                                  (("family", source.FAMILIES), ("error", ERRORS)) for v in vals})
        contrasts[role] = {k: comparison(group, role, "catch") for k, group in splits.items()}
        for baseline in ("stock", "open", "prior", "direct", "rates", "frozen"):
            contrasts[role][f"vs_{baseline}"] = comparison(both, role, baseline)
    return dict(cues=len(rows), games=len({r["index"][0] for r in rows}),
                families={f: sum(r["family"] == f for r in rows) for f in source.FAMILIES},
                matched=sum(r["matched"] for r in rows), totals=totals, vs_catch=contrasts,
                clean=comparison(rows, "clean", "stock"))


def feedback(files):
    data = checked(source.META, files)
    fits = {}
    for name, mem in zip(("paired", "direct", "prior"), source.models(files), strict=True):
        model = mem.read()
        a, b = body.plant(model.weights)
        fits[name] = dict(count=mem.count, weights=model.weights.tolist(), gain=model.gain.tolist(),
                          radius=float(abs(np.linalg.eigvals(a+b@model.gain)).max()))
    with np.load(source.TRAIN) as d:
        result = d["paid"].sum(0).tolist()
    return dict(fits=fits, checks=data["checks"], cues=data["cues"], paid=result, cpu=data["cpu"])


def analyze_panel(path, files):
    data = checked(path, files)
    return dict(**analyze(data["rows"]), cpu=data["cpu"], checks=data["checks"])


def main(panel):
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.metrics.__file__)}
    if panel == "earlier":
        data = dict(acquisition=feedback(files), earlier=analyze_panel(test.PILOT, files))
        dest = DEVELOP
    elif panel == "next":
        data = checked(DEVELOP, files)
        data["next"] = analyze_panel(test.NEXT, files)
        dest = REPORT
    else:
        raise ValueError(panel)
    data.update(pins=pins(files), cpu=process_time(), columns=MEASURES,
                tracking_units=["mean rad", "mean rad/s", "last rad", "last rad/s"])
    save(dest, data)


if __name__ == "__main__":
    main(sys.argv[1])
