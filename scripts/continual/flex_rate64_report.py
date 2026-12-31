"""CL2064 report. Decode, validate and compare archival records without any simulator."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import response_smooth43_report as old, pitch_field_report as score
from . import flex_rate64 as motor

ROOT = Path("artifacts/cl2064_flex_rate")
OUT = ROOT/"summary.json"
PANELS = ("exact", "intermediate")
BASE = "carrier"
SHARED = ("warm", "pooled", "uniform", "wrong", "first")
CONTRAST = {"warm": ("pooled", "uniform", "wrong", "first", BASE),
            "auto": ("general", BASE, "frozen", "warm"),
            "general": (BASE, "frozen"), BASE: ("frozen",), "pooled": (BASE,)}
PHASE = {"all": range(8), "initial": [0], "early": [1, 2, 3], "moved": [4, 5],
         "restored": [6, 7], "later": [4, 5, 6, 7]}


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(name):
    files = [ROOT/f"{name}-{i:02d}.json.gz" for i in range(0, 24, 4)]
    rooms, pins = [], {}
    for path in files:
        data = json.loads(gzip.decompress(path.read_bytes()))
        if pins:
            assert data["pins"] == pins
        pins = data["pins"]
        rooms.extend(data["rooms"])
    assert pins == {k: digest(Path(k)) for k in pins}
    assert len(rooms) == 24
    histories = {k: [] for k in rooms[0]["histories"]}
    for i, room in enumerate(rooms):
        assert room["i"] == i and room["panel"] == name
        by_role = room["histories"]
        for role, history in by_role.items():
            learner = motor.optical.Evidence()
            assert len(history) == 8
            for j, memory in enumerate(history):
                row = room["runs"][memory["index"]]
                assert (row["i"], row["j"]) == (i, j)
                if j:
                    assert memory["before"] == history[j-1]["after"]
                else:
                    assert memory["index"] == by_role[BASE][j]["index"]
                owner = BASE if role in SHARED else role
                assert memory["owner"] == owner
                if role in SHARED:
                    assert memory["before"] == by_role[BASE][j]["before"]
                    assert memory["after"] == by_role[BASE][j]["after"]
                if role == "frozen":
                    assert memory["before"] == memory["after"]
                assert memory["prior"] == learner.samples
                estimate = learner.weights()
                if role == "uniform":
                    estimate[:] = .25
                if role == "wrong":
                    estimate = np.roll(estimate, 2)
                np.testing.assert_array_equal(estimate, memory["weights"])
                if not learner.samples or role in ("carrier", "frozen"):
                    assert not any(memory["correction"])
                anchor = room["runs"][by_role[owner][j]["index"]]
                if role != "frozen" and not (role == "first" and learner.samples):
                    learner.add(anchor["cost"])
                for label, threshold in (("combined", .045), ("combined50", .05)):
                    assert row[label] == old.grade.streak(row["hits"][:len(row["clearance"])],
                                                         row["clearance"], threshold)
                histories[role].append(dict(row, **memory, tool=room["tool"], partner=room["partner"]))
    for rows in histories.values():
        rows.sort(key=lambda r: (r["j"], r["i"]))
    return histories, sum(len(d["runs"]) for d in rooms), files


def estimate(rows):
    used = [r for r in rows if r["prior"]]
    return dict(n=len(used), accepted=sum(r["cost"] is not None for r in rows),
                correct=sum(int(np.argmax(r["weights"])) == r["tool"] for r in used),
                mass=float(np.mean([r["weights"][r["tool"]] for r in used])) if used else None)


def encounters(a, b, k):
    pairs = [[r for r in (x, y)] for x, y in zip(a, b, strict=True)
             if min(len(x["clearance"]), len(y["clearance"])) > k]
    if not pairs:
        return dict(n=0)
    data = np.array([[[r["hits"][k][3]*1e3, r["hits"][k][0]*1e3,
                       r["clearance"][k][1]*1e3] for r in p] for p in pairs])
    changed = []
    for x, y in pairs:
        divergence = old.grade.divergence(x, y)
        limit = min(x["hits"][k][3], y["hits"][k][3])
        changed.append(divergence is not None and divergence/30. < limit)
    moved = data[changed]
    both = (data[:, :, 1] > 50.) & (data[:, :, 2] >= 45.)
    return dict(n=len(data), means=data.mean(axis=0).tolist(),
                earlier_motion=len(moved), changed_means=moved.mean(axis=0).tolist() if len(moved) else None,
                passed=both.sum(axis=0).tolist(), gained=int((both[:, 0] & ~both[:, 1]).sum()),
                displaced=int((~both[:, 0] & both[:, 1]).sum()))


def compare(x, y):
    common = old.contrast(x, y)
    common["encounters"] = [encounters(x, y, k) for k in range(4)]
    by_use = {}
    for n, accept in (("no_history", lambda k:k == 0), ("one", lambda k:k == 1),
                      ("later", lambda k:k > 1)):
        ix = [i for i, r in enumerate(x) if accept(r["prior"])]
        if ix:
            by_use[n] = dict(n=len(ix), runs=[score.grade([rows[i] for i in ix])["combined"]
                                                for rows in (x, y)])
    # The same thresholded absolute speed can still lose vertical clearance.
    # Return the first reason for each displaced pair on an activated run.
    interruption = {}
    for a, b in zip(x, y, strict=True):
        if b["combined"] >= 2 and a["combined"] < 2:
            index = a["combined"]+1
            if len(a["clearance"]) <= index:
                reason = "absent"
            else:
                slow = a["hits"][index][0] <= .05
                low = a["clearance"][index][1] < .045
                assert slow or low
                reason = "both" if slow and low else "lift" if slow else "height"
            category = f"hit{index+1}_{reason}"
            interruption[category] = interruption.get(category, 0)+1
    common["interruption"] = interruption
    common["by_use"] = by_use
    return common


def panel(name):
    records, distinct, files = read(name)
    stages = {phase: {k: score.grade([r for r in rows if r["j"] in ids],
                                     phase == "all") for k, rows in records.items()}
              for phase, ids in PHASE.items()}
    changes = {k: {v: compare(records[k], records[v]) for v in vs} for k, vs in CONTRAST.items()}
    stops = {}
    materials = ("weak", "lively", "nonlinear", "dissipative")
    by_material = {family: {role: score.grade([r for r in rows if r["i"] % 4 == k])
                            for role, rows in records.items()} for k, family in enumerate(materials)}
    by_tool = {str(k): {role: score.grade([r for r in rows if r["tool"] == k])
                        for role, rows in records.items()} for k in range(4)}
    for role, rows in records.items():
        coast = np.array([r["coast"] for r in rows if r["active"]])
        stops[role] = dict(median=float(np.median(coast)), p90=float(np.quantile(coast, .9)))
    return dict(distinct=distinct, phases=stages, comparisons=changes, active_coast=stops,
                by_material=by_material, by_tool=by_tool,
                evidence={k: estimate(records[k]) for k in ("auto", "warm", "first")}), files


def decision(panels):
    def passage(role, controls):
        result = {}
        for other in controls:
            tests = []
            for name in PANELS:
                x = panels[name]
                a = x["phases"]["all"][role]
                b = x["phases"]["all"][other]
                diff = x["comparisons"][role][other]["combined"]
                enough = diff["omitted"] > 0 if name == "exact" else diff["pairs"] >= 0
                if role == "warm":
                    enough &= a["combined"][1] >= b["combined"][1]
                else:
                    enough &= (a["combined"][1] >= .95*b["combined"][1]
                               and a["combined"][3] >= b["combined"][3]
                               and a["measured"][3] <= 1.1*b["measured"][3]
                               and a["coast"] <= 1.1*b["coast"])
                tests.append(bool(enough))
            result[other] = tests
        return dict(controls=result, passed=all(all(v) for v in result.values()))
    return dict(optical=passage("warm", ("pooled", "uniform", "wrong")),
                play=passage("auto", ("carrier", "general")))


def summary():
    panels, files = {}, [Path(__file__), ROOT/"pilot.npz"]
    for name in PANELS:
        panels[name], paths = panel(name)
        files.extend(paths)
    with (np.load(ROOT/"conditional.npz") as x, np.load(ROOT/"general.npz") as y,
          np.load(ROOT/"practice.npz") as data):
        np.testing.assert_array_equal(x["indices"], y["indices"])
        np.testing.assert_array_equal(x["metrics"][:, 1:19], y["metrics"][:, 1:19])
        first = data["first"]
        practice = dict(initial=len(first), active=int(first[:, 0].sum()), usable=int(first[:, 2].sum()),
                        complete=int(first[:, 2].reshape(-1, 2).all(axis=1).sum()),
                        correct=int(((first[:, 4] == first[:, 5]) & (first[:, 2] > 0)).sum()),
                        draws=int(x["indices"].size),
                        distinct=int(len(np.unique(x["indices"]))),
                        trajectories=int(18*x["indices"].size),
                        final={role: d["metrics"][-16:, :37].mean(axis=0).tolist()
                               for role, d in (("conditional", x), ("general", y))})
    return dict(panels=panels, practice=practice, decision=decision(panels),
                pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = summary()
    if args.record:
        with OUT.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        assert report == json.loads(OUT.read_bytes())
    for key, z in report["panels"].items():
        print(key, z["evidence"])
        for role, a in z["phases"]["all"].items():
            print(role, a["combined"], a["combined50"], round(a["coast"], 2), a["measured"])
    print(report["decision"])


if __name__ == "__main__":
    main()
