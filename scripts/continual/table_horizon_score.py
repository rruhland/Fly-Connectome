"""CL1802. Score selected strokes and separate their practice interventions."""
import json
from pathlib import Path

import numpy as np

from . import table_horizon as model, rally_reuse_screen as source
from .table_horizon_native import OUT, ROLES, ROOT, cpu, update

BASE = ("wait", "early", *ROLES)
OUTPUT = ROOT / "results.json"


def recheck(data, original, practice):
    """Replay each write from the observed branch alone."""
    memory = model.practice(practice)
    np.testing.assert_array_equal(memory.weights(), data["prior"])
    limits = np.asarray(data["limits"])
    assert memory.n == data["initial"]
    for k, (r, b) in enumerate(zip(data["rows"], original, strict=True)):
        assert r["k"] == k and r["n"] == memory.n
        assert tuple(r[key] for key in ("id", "panel", "leg")) == tuple(
            b[key] for key in ("id", "panel", "leg"))
        assert ("details" in r) == (r["radius"] > .055)
        if "details" in r:
            np.testing.assert_array_equal(memory.weights(), r["weights"])
            for role in ROLES:
                d = r["details"][role]
                assert d["use"] == model.substitute(r["radius"], d)
            assert np.max(abs(np.asarray(r["rates"]))) <= .8
            assert all(np.array_equal(u[:b["lead"]], b["rates"][2][:b["lead"]]) for u in r["rates"])
            j = int(r["details"]["update"]["use"])
            branch = r
        else:
            j, branch = 2, b
        update(memory, b["ref"], branch["rates"][j], branch["q"][j], branch["steps"][j], limits)
    np.testing.assert_array_equal(memory.weights(), data["final"])
    assert memory.n == data["n"]


def trace(b, r, role, gated):
    if role == "wait":
        case, j = b, 0
    elif role == "early" or "details" not in r or (gated and not r["details"][role]["use"]):
        case, j = b, 2
    else:
        case, j = r, ROLES.index(role)+1
    n = case["steps"][j]
    return dict(touch=case["hit"][j], wins=[x[j] for x in case["wins"]],
                steps=n, q=np.asarray(case["q"][j][:n]), u=np.asarray(case["rates"][j][:n-1]),
                chosen=case is r)


def motion(paths):
    stats = {}
    for name in ("q", "u"):
        differences = []
        second = []
        variation = []
        rapid = np.zeros(5, dtype=int)
        turns = np.zeros(5, dtype=int)
        for path in paths:
            v = np.diff(path[name], axis=0) if name == "q" else path[name]
            sign = (v[:-1]*v[1:] < 0) & (np.minimum(abs(v[:-1]), abs(v[1:])) > .001)
            turns += sign.sum(0)
            rapid += np.array([(np.diff(np.flatnonzero(x)) <= 3).sum() for x in sign.T])
            speed = 60.*v if name == "q" else v
            differences.append(speed)
            second.append(np.diff(speed, n=2, axis=0)*3600.)
            variation.append(abs(np.diff(speed, axis=0)).sum())
        speed_rms = float(np.sqrt(np.mean(np.vstack(differences)**2)))
        jerk = float(np.sqrt(np.mean(np.vstack(second)**2)))
        stats[name] = dict(ticks=sum(map(len, differences)), turns=turns.tolist(), rapid=rapid.tolist(),
                           variation=float(np.mean(variation)), speed=speed_rms, jerk=jerk,
                           normalized=jerk/speed_rms)
    return stats


def comparison(paths, baseline):
    out = {}
    for label, test in (("nominal", lambda a: a["wins"][0]), ("stable", lambda a: all(a["wins"]))):
        gain = [k for k, row in paths.items() if test(row) and not test(baseline[k])]
        loss = [k for k, row in paths.items() if test(baseline[k]) and not test(row)]
        out[label] = dict(gained=gain, lost=loss)
    return out


def summary(rows, original, gated=True):
    paths = {role: {r["k"]: trace(original[r["k"]], r, role, gated) for r in rows} for role in BASE}
    result = {}
    for role, p in paths.items():
        wins = np.array([v["wins"] for v in p.values()])
        misses = [k for k in p if not paths["wait"][k]["touch"]]
        result[role] = dict(
            selected=sum(a["chosen"] for a in p.values()),
            touch=sum(v["touch"] for v in p.values()), legal=wins.sum(0).tolist(),
            stable=int(wins.all(1).sum()), n=len(p), misses=len(misses),
            miss_touched=[k for k in misses if p[k]["touch"]],
            miss_nominal=[k for k in misses if p[k]["wins"][0]],
            miss_stable=[k for k in misses if all(p[k]["wins"])],
            vs_wait=comparison(p, paths["wait"]), vs_early=comparison(p, paths["early"]),
            vs_update=comparison(p, paths["update"]),
        )
    return result


def motions(rows, original):
    paths = {role: [] for role in BASE}
    for row in rows:
        if "details" not in row:
            continue
        b = original[row["k"]]
        all_paths = {role: trace(b, row, role, True) for role in BASE}
        n = min(p["steps"] for p in all_paths.values())
        for role, p in all_paths.items():
            paths[role].append(dict(q=p["q"][:n], u=p["u"][:n-1]))
    return {role: motion(p) for role, p in paths.items()}


def errors(samples):
    fields = ("position", "velocity")
    valid = [x for x in samples if x is not None]
    report = dict(n=len(samples), observed=len(valid))
    if valid:
        for j, name in enumerate(fields):
            arr = np.array([[np.linalg.norm(y[j] - row[0][j]) for y in row[1:]] for row in valid])
            if j:
                arr *= 60.
            report[name] = dict(median=np.median(arr, axis=0).tolist(),
                                mean=arr.mean(0).tolist(), better=int((arr[:, 1] < arr[:, 0]).sum()))
    return report


def transit_errors(data, prior, original):
    table = {}
    for panel in (914, 1102):
        for i, role in enumerate(prior["roles"][1:3], 1):
            samples = []
            for k, r in enumerate(prior["rows"]):
                if "details" not in r or r["panel"] != panel:
                    continue
                b = original[k]
                assert r["k"] == k and r["id"] == b["id"] and r["leg"] == b["leg"]
                d = r["details"][role]
                at = d["clock"] + d["first"]
                n = r["steps"][i]
                truth = model.interpolate(np.asarray(r["q"][i][:n]), at)
                if truth is None:
                    samples.append(None)
                    continue
                path = model.references(b["ref"], np.asarray(r["rates"][i][:n-1]), np.asarray(data["limits"]))
                predicted = model.interpolate(model.prediction(path, np.asarray(data["prior"])), at)
                samples.append((truth, np.array([d["target"], d["speed"]]), predicted,
                                model.interpolate(path, at)))
            table[f"{panel}_{role}"] = errors(samples)
    return table


def delivery(rows, original, role):
    samples = []
    changes = []
    choices = []
    for r in rows:
        if "details" not in r:
            continue
        b = original[r["k"]]
        i = 1 + ROLES.index(role)
        d = r["details"][role]
        at = d["clock"] + b["lead"]
        truth = model.interpolate(np.asarray(r["q"][i][:r["steps"][i]]), at)
        samples.append(None if truth is None else (
            truth, np.array([d["target"], d["speed"]]), np.array([d["predicted"], d["velocity"]])))
        changes.append(np.array(d["mid"]) - 4.)
        choices.append(d)
    return dict(
        delivery=errors(samples), shift_median=np.median(changes, axis=0).tolist(),
        shift_abs=np.median(abs(np.asarray(changes)), axis=0).tolist(),
        cpu=float(sum(c["cpu"] for c in choices)),
        cpu_median=float(np.median([c["cpu"] for c in choices])),
        outside=sum(r["radius"] > .076 for r in rows),
        feasible=sum(model.substitute(1., c) for c in choices),
        grid={r["k"]: sum(r["details"][role]["grid"]) for r in rows
              if "details" in r and "grid" in r["details"][role]},
    )


def main():
    data = source.read(OUT)
    assert all(source.digest(k) == v for k, v in data["pins"].items())
    rows = data["rows"]
    original = source.read(source.TEST)["rows"]
    prior = source.read(model.TRANSIT)
    assert data["roles"] == list(ROLES)
    recheck(data, original, source.read(source.PRACTICE)["games"])
    prediction = transit_errors(data, prior, original)
    panels = {"all": rows}
    for p in (914, 1102):
        panels[str(p)] = [r for r in rows if r["panel"] == p]
        panels[f"first6_{p}"] = [r for r in panels[str(p)] if original[r["k"]]["game"] < 6]
    flagged = [r for r in rows if "details" in r]
    result = dict(panels={name: summary(rs, original) for name, rs in panels.items()},
                  motion=motions(flagged, original),
                  proposals=summary(flagged, original, gated=False),
                  predictor=prediction,
                  proposed_motion={role: delivery(rows, original, role) for role in ROLES},
                  trials_cpu=data["cpu"], sources=source.pins({OUT, Path(__file__)}))
    with OUTPUT.open("x") as stream:
        json.dump(dict(**result, scoring_cpu=cpu()), stream, indent=2, allow_nan=False)
        stream.write("\n")
    for role, m in result["panels"]["all"].items():
        print(role, m["selected"], m["legal"], m["stable"], m["miss_stable"],
              m["vs_early"]["nominal"], result["motion"][role]["q"]["rapid"])
    print("scoring", cpu())


if __name__ == "__main__":
    main()
