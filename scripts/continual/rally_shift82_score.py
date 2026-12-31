"""CL2082. Pair intervention grades and audit delivered motion, without simulation."""
from collections import Counter
from pathlib import Path
import csv

import numpy as np

from . import rally_shift82_transfer as run, rally_reuse_score as metrics
from .rally_shift82_transfer import trial, K, ROOT, history

RESULTS = ROOT/"summary.json"
DIAG = ROOT/"delivery.csv"


def grade(row, role):
    return row["values"][role]["grades"][0]


def key(row):
    s = row["sample"]
    return [s["panel"], *s["index"]]


def change(rows, role, base):
    games = Counter()
    saved, displaced, changed, hits = [], [], 0, 0
    for row in rows:
        now, old = grade(row, role), grade(row, base)
        identity = key(row)
        diff = int(now["win"])-int(old["win"])
        games[tuple(identity[:2])] += diff
        if diff:
            (saved if diff > 0 else displaced).append(identity)
        hits += now["hit"]
        a, b = row["values"][role], row["values"][base]
        n = len(row["sample"]["q"])
        changed += int(np.max(abs(np.subtract(a["tape"][:n], b["tape"][:n]))) > 1.e-10)
    return dict(changed=changed, hits=hits, wins=sum(grade(r, role)["win"] for r in rows),
                saved=saved, displaced=displaced, gain=len(saved), loss=len(displaced),
                net=sum(games.values()), trimmed=sum(games.values())-max([0, *games.values()]))


def motion(rows, roles):
    windows = {k:[] for k in roles}
    for row in rows:
        n = min(47, len(row["sample"]["q"]), *(len(r["q"]) for r in row["values"].values()))
        for k in roles:
            g = grade(row, k)
            if g["hit"]:
                n = min(n, (round(480.*g["approach"][0])+7)//8)
        assert n > K
        for k in roles:
            a = row["values"][k]
            windows[k].append(dict(actions=a["tape"][:n-1],
                                   obs=[[None, None, q] for q in a["q"][:n]]))
    return {k:metrics.motion([dict(points=v)]) for k,v in windows.items()}


def clearance(rows, role):
    geometry = [row["values"][role]["clearance"] for row in rows]
    return dict(samples=sum(g["samples"] for g in geometry),
                minimum=min(g["minimum"] for g in geometry),
                negative=sum(g["negative"] for g in geometry),
                interrupted=sum(g["truncated"] for g in geometry),
                violations=[key(r) for r,g in zip(rows, geometry, strict=True) if g["negative"]])


def comparison(rows):
    roles = list(rows[0]["values"])
    base = {k:change(rows, k, "archive") for k in roles}
    audit = {k:clearance(rows, k) for k in roles}
    early = {k:change(rows[:5], k, "archive") for k in roles}
    prior = {k:change(rows, k, k.replace("carry", "frozen")) for k in roles if k.endswith("carry")}
    losses = len(rows)-base["archive"]["wins"]
    decision = {k:dict(recovered=base[k]["gain"]*4 >= losses, retained=not base[k]["loss"],
                       clear=audit[k]["minimum"] > 0., memory=prior[k]["trimmed"] > 0)
                for k in prior}
    return dict(n=len(rows), failures=losses, branches=Counter(r["sample"]["branch"] for r in rows),
                visible=sum(r["sample"]["observed"] is not None for r in rows),
                revised=sum(r["sample"]["available"] for r in rows),
                pending=sum(r["sample"]["pending"] is not None for r in rows),
                compares=base, early=early, memory=prior, clearance=audit, motion=motion(rows, roles),
                decision=decision)


def opportunities(rows):
    counts = Counter()
    for r in rows:
        options = {k:v for k,v in r["values"].items() if k != "archive"}
        chosen = str(r["chosen"])
        counts["n"] += 1
        for source in ("adjust", "raw"):
            won = [k for k,v in options.items() if k.startswith(source) and v["grades"][0]["win"]]
            counts[source+"_chosen"] += source+chosen in won
            counts[source+"_any"] += bool(won)
        wins = [v for v in options.values() if v["grades"][0]["win"]]
        counts["awards"] += len(wins)
        counts["any"] += bool(wins)
        counts["any_clear"] += any(not v["clearance"]["negative"] for v in wins)
        counts["overlap"] += sum(bool(v["clearance"]["negative"]) for v in wins)
        counts["contact"] += any(v["grades"][0]["hit"] for v in options.values())
    return counts


def delivery(row, role):
    """Pre-contact differencing, one-sided on the last complete encoder interval."""
    g = grade(row, role)
    code = row["code"] if role == "teacher" else row["codes"][role]
    sample = row["sample"]
    data = row["values"][role]
    actual = np.array(data["q"])
    clock = sample["predicted"][2]*60.+code[10]
    last = (round(g["approach"][0]*480)-1)//8 if g["hit"] else round(clock)
    k = min(max(last, 1), len(actual)-1, 45)
    speed = actual[k]-actual[k-1]
    phase = k-clock
    goal = np.asarray(code[:5])+phase*np.array(code[5:10])
    gap = sample["q"][K][2]-sample["ref"][K][2]
    return dict(panel=sample["panel"], game=sample["index"][0], point=sample["index"][1],
                leg=sample["index"][2], branch=sample["branch"], role=role,
                old=sample["won"], hit=g["hit"], won=g["win"], lead=gap, tick=k,
                clock=clock, elbow_measured=speed[2], elbow_target=code[7],
                elbow_error=speed[2]-code[7], elbow_position=actual[k, 2]-goal[2],
                exit_y=g["exit"][3] if g["hit"] else None)


def distribution(records):
    if not records:
        return {"n":0}
    hits = [r for r in records if r["hit"]]
    def median(key, sample):
        return np.median([r[key] for r in sample]) if sample else None
    return dict(n=len(records), hit=len(hits), win=sum(r["won"] for r in records),
                old=sum(r["old"] for r in records), lead=median("lead", records),
                target=median("elbow_target", records), measured=median("elbow_measured", records),
                error=median("elbow_error", records), exit_y=median("exit_y", hits),
                deficit=sum(r["elbow_error"]<-.03 for r in records))


def report():
    sources = [ROOT/"practice.json", trial.FEASIBLE, run.LOCK, run.TRANSFER]
    practice, opportunities_data, learning, transfer = [run.verify(x) for x in sources]
    files = {Path(__file__), Path(metrics.__file__), *sources, DIAG}
    assert transfer["checks"] == sum(len(row["values"]) for row in transfer["rows"])
    for r in transfer["rows"]:
        assert grade(r, "archive")["win"] == r["sample"]["won"]
        for key_name, res in r["values"].items():
            assert np.max(np.abs(res["tape"])) <= .8
            assert not grade(r, key_name)["win"] or grade(r, key_name)["hit"]
    for r in opportunities_data["rows"]:
        original = r["values"][f'adjust{r["chosen"]}']
        current = transfer["rows"][r["training"]]["values"]["teacher"]
        assert original["grades"] == current["grades"] and original["tape"] == current["tape"]
    cohorts, opportunities_report = {}, {}
    for name in ("training", "reuse", "later", "combined"):
        rows = [r for r in transfer["rows"] if (r["panel"] == name or
                name == "combined" and r["panel"] != "training")]
        cohorts[name] = {}
        for branch in ("all", "wide", "rejoin"):
            def keep(r):
                return branch == "all" or r["sample"]["branch"] == branch
            if name == "training":
                opportunities_report[branch] = opportunities([r for r in opportunities_data["rows"] if keep(r)])
            cohorts[name][branch] = comparison([r for r in rows if keep(r)])
        print(name, {k:(v["wins"], v["gain"], v["loss"]) for k,v in
                     cohorts[name]["all"]["compares"].items()})
    for name in ("reuse", "later"):
        rows = [r for r in transfer["rows"] if r["panel"] == name]
        for k in rows[0]["before"]:
            count = practice["updates"]
            for r in rows:
                assert r["before"][k] == count
                if k.endswith("frozen"):
                    assert not r["added"][k]
                else:
                    assert r["added"][k] > 0
                count += r["added"][k]
        cohorts[name]["updates"] = {
            key_name:sum(r["added"]["measured_carry"] for r in rows if r["sample"]["won"] == win)
            for key_name, win in (("after_wins", True), ("after_losses", False))}
    diagnostic = [delivery(r, role) for r in transfer["rows"] for role in r["values"] if role!="archive"]
    with DIAG.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=diagnostic[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagnostic)
    splits = {}
    for panel, panels in (("dev", ("earlier", "next")), ("transfer", ("reuse", "later"))):
        rows = [r for r in diagnostic if r["panel"] in panels and r["branch"] == "rejoin"]
        selected = {}
        for role in sorted({r["role"] for r in rows}):
            group = [r for r in rows if r["role"] == role]
            selected[role] = {name:distribution(records) for name,records in (
                ("all", group), ("losses", [r for r in group if not r["old"]]),
                ("large", [r for r in group if r["lead"] > .30]),
                ("smaller", [r for r in group if r["lead"] <= .30]))}
        splits[panel] = selected
    print(opportunities_report)
    trial.save(RESULTS, files, opportunities=opportunities_report, groups=cohorts,
               elbow=splits, checks=transfer["checks"]+opportunities_data["checks"],
               stage_cpu=[r["cpu"] for r in (practice, opportunities_data, learning, transfer)])


if __name__ == "__main__":
    report()
