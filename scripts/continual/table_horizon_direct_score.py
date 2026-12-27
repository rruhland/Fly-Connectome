"""CL1802. Verify direct proposals from public history, score on shared prefixes."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import rally_reuse_screen as source, table_horizon_score as score
from .table_horizon_direct_native import OBSERVERS, OUT, ROOT, policy, ROLES, cpu, update

SHIFT = ROOT.parent / "cl159_signed_gap/observations.npz"
OUTPUT = ROOT / "direct-results.json"
BASE = ("wait", "early", *ROLES)


def replay(data, old, practice, pace, body):
    limits = np.asarray(data["limits"])
    budget = np.asarray(data["budget"])
    bank = source.bank()
    memory = policy.model.practice(practice)
    np.testing.assert_array_equal(memory.weights(), data["prior"])
    memories = {role: deepcopy(memory) for role in OBSERVERS}
    fixed, practice_ids = pace.practice(bank, practice)
    with np.load(SHIFT) as f:
        shift = f["shift"]
    arm = body.Arm()
    for k, (r, b) in enumerate(zip(data["rows"], old, strict=True)):
        assert r["k"] == k and r["id"] == b["id"] and b["id"] not in practice_ids
        assert r["leg"] == b["leg"] and r["panel"] == b["panel"]
        if r["leg"] == 1:
            memories["reset"] = deepcopy(memory)
        assert r["n"] == {role: mem.n for role, mem in memories.items()}
        origin = np.asarray(b["ref"])
        f = np.asarray(b["f"])
        rate = pace.intent(fixed, np.asarray(b["x"]), "full")
        before, current, velocity = pace.pace.begin(rate, b["lead"], origin, limits)
        if "details" in r:
            assert r["radius"] > .055
            for i, role in enumerate(ROLES, 1):
                coef = memories.get(role, memory).weights()
                np.testing.assert_array_equal(coef, r["details"][role]["coef"])
                tape, report = policy.decision(role, bank, pace, f, origin, current, velocity,
                                               policy.model.HORIZON-b["lead"], limits, arm, shift, budget, coef)
                assert all(value == r["details"][role][key] for key, value in report.items())
                n = r["steps"][i]
                np.testing.assert_array_equal(np.vstack((before, tape))[:n], r["rates"][i][:n])
                if role in memories:
                    update(memories[role], origin, r["rates"][i], r["q"][i], n, limits)
        else:
            assert r["radius"] <= .055
            info = pace.target.inputs(bank, arm, shift, f, origin, limits)
            assert np.linalg.norm(info[-1][0]) == r["radius"]
            for mem in memories.values():
                update(mem, origin, b["rates"][2], b["q"][2], b["steps"][2], limits)
    for role, mem in memories.items():
        np.testing.assert_array_equal(mem.weights(), data["final"][role])


def paths(rows, old):
    result = {r: {} for r in BASE}
    for row in rows:
        k = row["k"]
        b = old[k]
        for role in BASE:
            if role in ("wait", "early") or "details" not in row:
                p = score.trace(b, row, "wait" if role == "wait" else "early", True)
            else:
                i = 1 + ROLES.index(role)
                n = row["steps"][i]
                p = dict(q=np.asarray(row["q"][i][:n]), u=np.asarray(row["rates"][i][:n-1]),
                         touch=row["hit"][i], steps=n, wins=[w[i] for w in row["wins"]])
            result[role][k] = p
    return result


def summarize(histories, keys):
    views = {name: {k: p[k] for k in keys} for name, p in histories.items()}
    result = {}
    for role, view in views.items():
        wins = np.asarray([p["wins"] for p in view.values()])
        result[role] = dict(
            n=len(view), legal=wins.sum(0).tolist(), stable=int(wins.all(1).sum()),
            contacts=sum(p["touch"] for p in view.values()),
            vs_early=score.comparison(view, views["early"]),
            vs_wait=score.comparison(view, views["wait"]),
            vs_carry=score.comparison(view, views["carry"]),
            missed=[k for k in keys if not views["wait"][k]["touch"] and view[k]["wins"][0]],
        )
    return result


def movement(histories, keys):
    common = {k: min(p[k]["steps"] for p in histories.values()) for k in keys}
    result = {}
    for role, history in histories.items():
        paths = [dict(q=history[k]["q"][:n], u=history[k]["u"][:n-1]) for k, n in common.items()]
        result[role] = score.motion(paths)
    return result


def main():
    from . import split_pace as pace
    from scripts.experimental import tt1065_rotary_transfer as body
    data = source.read(OUT)
    assert all(source.digest(k) == v for k, v in data["pins"].items())
    assert data["roles"] == list(ROLES)
    old = source.read(source.TEST)["rows"]
    replay(data, old, source.read(source.PRACTICE)["games"], pace, body)
    rows = data["rows"]
    histories = paths(rows, old)
    flagged = [r for r in rows if "details" in r]
    groups = dict(all=list(range(len(rows))))
    for panel in (914, 1102):
        groups[str(panel)] = [r["k"] for r in rows if r["panel"] == panel]
        groups[f"first6_{panel}"] = [k for k in groups[str(panel)] if old[k]["game"] < 6]
    panels = {name: summarize(histories, keys) for name, keys in groups.items()}
    motion = movement(histories, [r["k"] for r in flagged])
    latency = {}
    for role in ROLES:
        reports = [r["details"][role] for r in flagged]
        ms = np.array([r["ms"] for r in reports])
        latency[role] = dict(percentiles=np.percentile(ms, [50, 99, 100]).tolist(),
                             overrun=int((ms > 1000/60).sum()),
                             active=sum(r.get("bound", 0) > 0 for r in reports))
    grid = {r["k"]: [sum(ok) for ok in r["grid"]] for r in flagged if "grid" in r}
    changed = {}
    for role in ("clip", "freeze", "reset", "blind", "legacy"):
        differences = []
        for r in flagged:
            k = r["k"]
            a, b = (histories[name][k] for name in ("carry", role))
            m = min(len(a["u"]), len(b["u"]))
            differences.append(float(np.max(abs(a["u"][:m] - b["u"][:m]))))
        changed[role] = dict(n=sum(d > 0 for d in differences), median=float(np.median(differences)))
    result = dict(panels=panels, motion=motion, grid=grid, time_ms=latency, changed=changed,
                  trials_cpu=data["cpu"], pins=source.pins({OUT, Path(__file__), Path(score.__file__),
                                                           Path(source.__file__), SHIFT, *source.TRAIN}),
                  scoring_cpu=cpu())
    with OUTPUT.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for role, p in panels["all"].items():
        print(role, p["contacts"], p["legal"], p["stable"], p["missed"], p["vs_early"]["nominal"],
              motion[role]["q"]["rapid"])
    print(grid, changed, cpu())


if __name__ == "__main__":
    main()
