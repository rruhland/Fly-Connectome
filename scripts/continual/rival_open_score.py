"""CL2024. Account for every opening, optical update, clearance and displaced return."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import rival_open_clearance as physical
from .rival_open_clearance import ROOT, matched, responsive, base

OUTPUT = ROOT / "summary.json"


def checked(path, files):
    data = base.read(path) if path.suffix == ".gz" else json.loads(path.read_bytes())
    assert base.pins(map(Path, data["pins"])) == data["pins"]
    files.update([path, *map(Path, data["pins"])])
    return data


def score(rows, role):
    def records(k):
        return np.asarray([[g["win"] for g in row["results"][k]["grades"]] for row in rows])
    old, arm = records("stock"), records(role)
    metrics = {}
    for k, n in (("nominal", 1), ("stable", 3), ("fine", len(matched.HEIGHTS))):
        a, b = old[:, :n].all(1), arm[:, :n].all(1)
        metrics[k] = dict(won=int(b.sum()), gained=[r["index"] for r, x in zip(rows, b & ~a) if x],
                          lost=[r["index"] for r, x in zip(rows, a & ~b) if x])
    metrics.update(total=int(arm.sum()), triggered=len(rows),
                   stops=[r["index"] for r in rows if r["results"][role]["guard"]["reason"]])
    return metrics


def roster(rows, schedule):
    index = {tuple(r["index"]):r for r in rows}
    result = {}
    for src in schedule:
        for panel in src["panels"]:
            active = []
            all_rows = [x for x in src["rows"] if x["index"][0] == panel]
            assert [x["index"][1] for x in all_rows] == list(range(24))
            wins = sum(x["win"] for x in all_rows)
            for record in all_rows:
                if record["start"] is not None:
                    row = index.pop(tuple(record["index"]))
                    assert row["results"]["stock"]["grades"][0]["win"] == record["win"]
                    active.append(row)
            counts = {k:score(active, k) for k in matched.ROLES}
            finished = counts["learned"]["nominal"]
            result[str(panel)] = dict(stock=wins, retained=wins-len(finished["lost"]),
                                      total=wins+len(finished["gained"])-len(finished["lost"]),
                                      active=len(active), counts=counts)
    assert not index
    return result


def motion(rows, metrics, files):
    # Also include three unchanged reads before either policy moves. This
    # includes acceleration at the earliest command in both jerk estimates.
    earlier = []
    source = matched.trial.capture
    games = {k:list(source.games(k, files)) for k in source.PATHS}
    for r in rows:
        panel, i = r["index"]
        p = next(p for p in games[panel][i]["points"] if p["offers"])
        start = r["start"]
        q = [x[2][:5] for x in p["obs"][start-3:start]]
        u = [x[:5] for x in p["actions"][start-3:start]]
        assert len(q) == 3 and not np.any(u)
        earlier.append(dict(results={k:dict(a, pre=u+a["pre"], poses=q+a["poses"])
                                     for k, a in r["results"].items()}))
    return dict(active=metrics.motion(rows, matched.ROLES), onset=metrics.motion(earlier, matched.ROLES))


def reissue(data, files):
    from . import packet_revision as update
    files.add(Path(update.__file__))
    live = responsive.live
    direction = live.load(files)
    records = []
    prior = Path("artifacts/cl1974_rally_extension/starts_909.json")
    files.add(prior)
    limits = np.asarray(json.loads(prior.read_bytes())["limits"])
    memory = base.bank()
    for desc in data["rows"]:
        r = checked(Path(desc["path"]), files)["record"]
        assert r["index"] == desc["index"]
        first = r["requests"][0]
        gain = update.Gain()
        vars(gain).update(r["prior"]["gain"])
        n = r["prior"]["n"]
        for req in r["requests"]:
            rev = req["revision"]
            assert req["history"] == n and rev["gain"] == gain.read()
            if "later" in rev:
                gain.update(rev["weight"]*np.array(rev["delta"]), np.subtract(rev["later"], req["choice"]["f"]))
                n += 1
        assert gain.read() >= 0. and n == r["after"]["n"] and vars(gain) == r["after"]["gain"]
        engine = live.Opening(memory, direction, limits)
        writes = 0
        for t, (obs, u) in enumerate(zip(r["obs"], r["actions"], strict=True)):
            cue = first["choice"]["f"] if first["tick"] == t else None
            v = engine.issue(obs[1], obs[3], cue, t >= first["recovery"])
            if v is not None:
                np.testing.assert_allclose(v, u[:5], atol=1e-8, rtol=0.)
                writes += 1
        assert engine.finished and writes == first["recovery"] - engine.onset
        stamps = [e for e in r["events"] if e["kind"] == "legal_return" and e["side"] == 1]
        assert len(stamps)-1 == r["returns"] == desc["returns"]
        records.append(dict(index=desc["index"], before=r["previous"], after=r["returns"], writes=writes,
                            lead=engine.cue-engine.onset, updates=n-r["prior"]["n"],
                            replies=len(r["placements"]["delivered"])-1))
    return records


def analyze():
    from . import rival_center_score as metrics
    files = {Path(m.__file__) for m in (physical, metrics, metrics.metrics)}
    files.add(Path(__file__))
    sources = [ROOT/"cuts-development.json", ROOT/"development.json.gz", matched.hold.fit.PRACTICE,
               matched.hold.LOCK, ROOT/"cuts-held.json", matched.RESULT, responsive.OUTPUT, physical.OUTPUT]
    all_results = [checked(path, files) for path in sources]
    first, dev, fit, lock, held, result, feed, clearance = all_results
    rows = result["rows"]
    direction = fit["directions"][matched.hold.fit.select(fit["rows"], fit["directions"])]
    np.testing.assert_array_equal(direction, responsive.live.load(files))
    assert len(rows) == len(feed["rows"]) == len(clearance["rows"])
    assert len({x["card"] for d in (first,held) for x in d["rows"]}) == 96
    assert all(tuple(r["results"]) == matched.ROLES for r in rows)
    evidence = reissue(feed, files)
    motion_stats = motion(rows, metrics, files)
    count = sum(d["checks"] for d in (dev, fit, result))
    return dict(panels=roster(rows,[first,held]), combined={k:score(rows,k) for k in matched.ROLES},
                development_front={k:sum(r["results"][k]["grades"][0]["win"] for r in dev["rows"])
                                   for k in matched.trial.policy.ROLES},
                movement=motion_stats, responsive=evidence, grade_checks=count,
                missing=feed["unsupported"], samples=sum(x["n"] for x in clearance["rows"]),
                overlap=[r["index"] for r in clearance["rows"] if r["overlap"]],
                pins=base.pins(files), cpu=sum(x["cpu"] for x in all_results)+process_time())


if __name__ == "__main__":
    result = analyze()
    with OUTPUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["cpu"], result["overlap"], result["combined"]["learned"])
