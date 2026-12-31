"""CL2038. Public timing, rewards, motion costs and explicit gates."""
from pathlib import Path
import json
from time import process_time
import sys
import numpy as np

from . import rival_center_score as metrics, rival_clock38_trial as trial
from .rival_clock38_history import ROOT, LOCK, SCORES, FINAL, arm, pins, checked, save

REPORT = ROOT/"summary.json"


def mechanism(rows, history):
    """Observed pressure strata. All assignment here follows the movement."""
    by_id = {tuple(r["index"]): r for r in history["rows"]}
    groups = {k: [] for k in ("early", "middle", "late", "lower", "extreme", "spin", "fast")}
    saving = {}
    for row in rows:
        previous = by_id[tuple(row["index"])]
        pressure = previous["pressure"]
        clock = previous["first"]-previous["payment"]
        bucket = "early" if clock <= 14 else ("late" if clock > 22 else "middle")
        pair = [row["results"][row["mapping"][k]] for k in ("stock", "carry")]
        legal = [int(bool(r["grades"]) and r["grades"][0]["win"]) for r in pair]
        groups[bucket].append(legal)
        for k, condition in (("lower", pressure["lower"]), ("extreme", pressure["x"] > .35),
                             ("spin", pressure["spin"] > 30.), ("fast", pressure["speed"] > 7.)):
            if condition:
                groups[k].append(legal)
        if legal[0] == legal[1] or not all(r["grades"] for r in pair):
            continue
        def pose(r):
            i = previous["first"]
            elbow = np.array(r["poses"])[:, 2]
            grade = r["grades"][0]
            return dict(at_first=float(elbow[i]), slope_at_first=float((elbow[i]-elbow[i-1])*60),
                        at_cue=float(elbow[-1]), win=grade["win"], touch=grade["hit"], branch=r["branch"])
        saving[str(row["index"])] = dict(payment_to_first=clock, stock=pose(pair[0]), carry=pose(pair[1]))
    return dict(groups={k: dict(n=len(v), legal=np.asarray(v, int).reshape((-1, 2)).sum(0).tolist())
                        for k, v in groups.items()}, changes=saving)


def evaluate(data, history):
    rows = data["rows"]
    memory = {tuple(r["index"]): r for r in history["rows"]}
    for k in data["skipped"]:
        memory.pop(tuple(k))
    roles = ("stock", *arm.ROLES)
    assert data["checks"] == sum(len(v["grades"]) for r in rows for v in r["results"].values())
    common = []
    counts = {k: [] for k in roles}
    branches = {k: 0 for k in roles}
    faults = {k: [] for k in roles}
    changed = {k: 0 for k in roles}
    for row in rows:
        old = memory.pop(tuple(row["index"]))
        assert set(row["mapping"]) == set(roles)
        records = {k: row["results"][v] for k, v in row["mapping"].items()}
        for k, result in records.items():
            if result["reason"]:
                faults[k].append(row["index"])
            grades = result["grades"]
            if grades:
                assert len(grades) == 3
                assert np.max(abs(np.asarray(result["tape"]))) <= .8
                assert np.max(abs(np.asarray(result["pre"]))) <= .65
                branches[k] += result["branch"] != records["stock"]["branch"]
                if k == "stock":
                    assert grades[0]["win"] == old["win"] and grades[0]["hit"] == old["touch"]
            success = [int(g["win"]) for g in grades] if grades else [0]*3
            contact = [int(g["hit"]) for g in grades] if grades else [0]*3
            counts[k].append([*success, int(all(success)), *contact])
            changed[k] += int(row["mapping"][k] != "stock")
        if all(v["grades"] for v in records.values()):
            common.append(dict(results=records))
    assert not memory
    movement = metrics.motion(common, roles)
    details = {}
    for k in roles:
        table = np.array(counts[k])
        diff = (table-np.array(counts["stock"]))[:, [0, 3]]
        games = np.zeros((24, 2), int)
        for r, d in zip(rows, diff, strict=True):
            games[r["index"][0]] += d
        details[k] = dict(scores=table.sum(0).tolist(), initial=table[:5].sum(0).tolist(),
             gained=(diff > 0).sum(0).tolist(), displaced=(diff < 0).sum(0).tolist(),
             net=diff.sum(0).tolist(), trim=(games.sum(0)-games.max(0)).tolist(),
             by_game=games.tolist(), changed=changed[k], changed_branch=branches[k],
             motion=movement[k], faults=faults[k])
    return dict(roles=details, n=len(rows), skipped=len(data["skipped"]), motion_rows=len(common),
                diagnostics=mechanism(rows, history),
                stock_reads=sum(r["consumed"] for r in rows),
                unavailable_reads=sum(r["issued"]-r["consumed"] for r in rows), checks=data["checks"])


def gates(results):
    if not results:
        return dict(advance=False, transfer=False, online=False, reason="zero action selected")
    bodies = [p["roles"] for p in results.values()]
    gains = np.vstack([p["carry"]["by_game"] for p in bodies[:2]])
    trimmed = gains.sum(0)-gains.max(0)
    motion = all(r["carry"]["motion"]["measured"][v] <= 1.05*r["stock"]["motion"]["measured"][v]
                 for r in bodies for v in ("jerk", "rapid_rate"))
    timing = sum(r["carry"]["net"][0]-r["median"]["net"][0] for r in bodies[:2])
    clear = all(not r["carry"]["faults"] and not r["stock"]["faults"] for r in bodies)
    transfer = bool(len(bodies) >= 2 and clear and motion and timing > 0 and np.all(trimmed > 0)
                    and bodies[0]["carry"]["net"][0] > 0 and all(d >= 0 for d in bodies[1]["carry"]["net"]))
    promote = bool(transfer and len(bodies) == 3 and all(d >= 0 for d in bodies[2]["carry"]["net"]))
    online = len(bodies) == 3 and all(bodies[2]["carry"]["net"][0] > bodies[2][k]["net"][0]
                                    for k in ("frozen", "reset"))
    return dict(advance=promote, transfer=transfer, online=online, clear=clear, cost_ok=motion,
                trimmed=trimmed.tolist(), vs_median=timing)


def proposed(rows):
    """Pair every practiced action with its own original. Stopped paths earn zero."""
    full = []
    for i in range(len(arm.proposals())):
        grades = []
        for row in rows:
            item = row["results"][str(i)]
            g = [0, 0, 0] if item["reason"] else item["grades"]
            grades.append([*g, all(g)])
        full.append(np.array(grades, int))
    return [dict(wins=x.sum(0).tolist(), gained=(x > full[0]).sum(0).tolist(),
                 displaced=(x < full[0]).sum(0).tolist()) for x in full]


def summarize(final):
    files = {Path(__file__), Path(trial.__file__), Path(metrics.__file__),
             Path(metrics.metrics.__file__), Path(metrics.metrics.job.__file__)}
    policy = checked(LOCK, files)
    practice = checked(trial.PRACTICE, files)
    assert all(policy[k] == v for k, v in trial.summary(practice["rows"]).items())
    pressure = checked(ROOT/"pressure.json", files)
    comparison = ROOT.parent/"cl2030_rally_mixture"/"summary.json"
    real = json.loads(comparison.read_bytes())["tables"]["held"]
    files.add(comparison)
    medians = {k: real["quantiles"][k][2] for k in ("spin", "speed", "lateral_abs")}
    total = practice["cpu"]+pressure["cpu"]
    rosters = ["earlier", "next"]
    if final:
        dev = checked(SCORES, files)
        if dev["decision"]["transfer"]:
            checked(FINAL, files)
            rosters.append("carry")
    proof = checked(ROOT/f"reissue-{rosters[-1]}.json", files)
    total += proof["cpu"]
    histories, local = {}, {}
    for panel in rosters:
        record = checked(ROOT/f"history-{panel}.json", files)
        histories[panel] = record["score"]
        total += record["cpu"]
        path = ROOT/f"{panel}.json.gz"
        if policy["chosen"] and (panel == "earlier" or local["earlier"]["roles"]["carry"]["net"][0] > 0):
            match = checked(path, files)
            local[panel] = evaluate(match, record)
            total += match["cpu"]
        else:
            assert not path.exists()
    return dict(pressure=pressure["shots"], historical_starts=medians, timing=histories, practice=policy,
                practice_checks=practice["checks"], proposals=proposed(practice["rows"]),
                reissue=proof["results"], local=local, decision=gates(local),
                cpu=total+process_time(), pins=pins(files))


if __name__ == "__main__":
    run = sys.argv[1]
    if run == "lock":
        used = {Path(__file__)}
        report = checked(SCORES, used)
        assert report["decision"]["transfer"]
        save(FINAL, dict(target="CL2028 carry", method="Unchanged full history after earlier and next",
                         pins=pins(used)))
    else:
        assert run in ("development", "summary")
        report = summarize(run == "summary")
        save(REPORT if run == "summary" else SCORES, report)
        print(report["decision"], report["cpu"])
        for panel, result in report["local"].items():
            print(panel, {k: v["scores"] for k, v in result["roles"].items()})
