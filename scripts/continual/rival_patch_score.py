"""CL2022. Compare awards, movement, and failure incidence from paired archives."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .rival_patch_trial import ROOT, base, player

ROLES = player.ROLES


def evidence(row, role):
    g = row["results"][role]["grades"]
    assert len(g) == 3 and all(not a["win"] or a["hit"] for a in g)
    return [int(a["win"]) for a in g] + [int(all(a["win"] for a in g))]


def counts(rows, role):
    contrast = np.array([evidence(r, role) for r in rows])
    stock = np.array([evidence(r, "stock") for r in rows])
    changed = contrast - stock
    hit = [sum(r["results"][role]["grades"][i]["hit"] for r in rows) for i in range(3)]

    def events(k, sign):
        return [r["index"] for r, x in zip(rows, changed, strict=True) if x[k] == sign]

    return dict(n=len(rows), hits=hit, wins=contrast[:, :3].sum(0).tolist(),
                stable=int(contrast[:, 3].sum()), gains=events(0, 1), displaced=events(0, -1),
                stable_gains=events(3, 1), stable_displaced=events(3, -1),
                stops=[r["index"] for r in rows if r["guard"][role]["reason"]],
                timing_us=np.percentile([r["microseconds"][role] for r in rows], [50, 99]).tolist())


def launch_deltas(rows):
    deltas = np.zeros((24, 2), dtype=int)
    for row in rows:
        delta = np.subtract(evidence(row, "both"), evidence(row, "stock"))
        deltas[row["index"][0]] += delta[[0, 3]]
    return deltas


def diagnostic(row, role):
    """Read only after grading. A closest approach and an impact are different events."""
    grade = row["results"][role]["grades"][0]
    values = grade["approach"]
    gap = np.subtract(values[1:4], values[4:7])
    exit = grade["exit"]
    return dict(contact=grade["hit"], win=grade["win"], seconds=values[0],
                ball_minus_center_mm=(gap * 1e3).tolist(), distance_mm=float(np.linalg.norm(gap) * 1e3),
                exit_radius_mm=exit[8] * 1e3 if grade["hit"] and exit[8] is not None else None,
                departure=exit[2:5] if grade["hit"] else None)


def summarize(data, metrics):
    rows, skipped = data["rows"], data["skipped"]
    assert len({tuple(r["index"]) for r in rows + skipped}) == len(rows) + len(skipped)
    assert data["checks"] == len(rows) * len(ROLES) * 3
    for r in rows:
        assert tuple(r["results"]) == ROLES and r["n"] > 4
        for result in r["results"].values():
            assert np.max(np.abs(result["tape"])) <= .8
            assert len(result["q"]) > 4
            if result["grades"][0]["hit"]:
                assert 60 * result["grades"][0]["approach"][0] > 4
    windows = dict(all=rows, **{str(j+1): [r for r in rows if r["index"][2] == j] for j in range(3)})
    windows.update({label: [r for r in rows if r["branch"] == label] for label in
                    ("wait", "rejoin", "high_rejoin")})
    first = windows["1"]
    assert sorted(r["index"][0] for r in first) == list(range(24))
    sub = {k: {role: counts(items, role) for role in ROLES} for k, items in windows.items()}
    motion = metrics.motion(rows, ROLES)
    for role in ROLES:
        for name, stats in motion[role].items():
            stats["absolute_jerk"] = stats["jerk"] * stats["rms"]
    measured = {k: motion[k]["measured"] for k in ("stock", "both")}
    no_increase = all(measured["both"][k] <= measured["stock"][k] for k in ("rapid_rate", "jerk"))
    delta = launch_deltas(rows)
    failures = [dict(index=r["index"], branch=r["branch"], f=r["f"], cue=r["cue"],
                     roles={k: diagnostic(r, k) for k in ROLES})
                for r in rows if not all(evidence(r, k)[0] for k in ROLES)]
    misses = [r for r in failures if not r["roles"]["stock"]["contact"]]
    gaps = {k: dict(n=len(misses),
                    median_mm=float(np.median([r["roles"][k]["distance_mm"] for r in misses])),
                    closer=sum(r["roles"][k]["distance_mm"] < r["roles"]["stock"]["distance_mm"]
                               for r in misses)) for k in ROLES} if misses else {}
    return dict(screened=len(rows)+len(skipped), skipped_awards=sum(r["win"] for r in skipped),
                counts=sub, motion=motion, launch_deltas=delta.tolist(), failures=failures, gaps=gaps,
                checks=data["checks"], no_increase=no_increase, cpu=data["cpu"])


def analyze():
    from . import rival_center_score as metrics
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.metrics.__file__)}
    results = {}
    for panel in ("earlier", "next"):
        path = ROOT / f"{panel}.json.gz"
        data = base.read(path)
        assert data["pins"] == base.pins(map(Path, data["pins"]))
        files.update([path, *map(Path, data["pins"])])
        results[panel] = summarize(data, metrics)
    deltas = np.array([r["launch_deltas"] for r in results.values()])
    pooled = deltas.sum((0, 1)) - deltas.max((0, 1))
    criteria = dict(both_positive=bool((deltas.sum(1) > 0).all()), pooled_positive=bool((pooled > 0).all()),
                    openings_kept=all(not r["counts"]["1"]["both"]["displaced"] for r in results.values()),
                    early_gain=any(results["next"]["counts"][k]["both"]["gains"] for k in ("1", "2", "3")),
                    motion=all(r["no_increase"] for r in results.values()))
    checks = sum(r["checks"] for r in results.values())
    cpu = sum(r["cpu"] for r in results.values()) + process_time()
    return dict(**results, criteria=criteria, passed=all(criteria.values()),
                pooled_excluding_best=pooled.tolist(), checks=checks, pins=base.pins(files), cpu=cpu)


if __name__ == "__main__":
    report = analyze()
    with (ROOT / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["criteria"], report["checks"], report["cpu"])
