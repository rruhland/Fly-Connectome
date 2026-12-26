"""CL1480. Offline receipt coverage at actual angular scale."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import hold_forecast as desk

ROOT = Path("artifacts/cl1480_recovery_scale")
STEP = 360 / 4096
GROUPS = ("active", "opening", "reversal", "held")


def target(tape):
    """One row per three increments. Endpoint, encoder, midpoint, and prior velocity."""
    t, u, q = (np.asarray(a) for a in zip(*tape, strict=True))
    x = np.diff(np.rint(u / STEP), axis=0, prepend=np.zeros((1, 3)))[:-1]
    y = np.diff(np.rint(q / STEP), axis=0)
    past = np.zeros(3)
    turn = None
    for j, v in enumerate(x):
        if (v * past < 0).any():
            turn = j
            break
        past = np.where(v, v, past)
    valid = (np.diff(t) >= 20) & (np.diff(t) <= 50)
    rows = []
    for i in range(len(x)-2):
        if not valid[i:i+3].all():
            continue
        a, b = x[i:i+3].ravel(), y[i:i+3].ravel()
        if not a.any() and abs(b).max() < 2:
            continue
        prev = y[i-1] if i and valid[i-1] else np.full(3, np.nan)
        rows.append((np.r_[a, b, a, prev], i+2))
    return group(rows, turn)


def group(rows, turn=None):
    values = np.array([v for v, _ in rows]).reshape(-1, 30)
    end = np.array([j for _, j in rows])
    active = values[:, :9].any(axis=1)
    return dict(active=values[active], opening=values[active & (end < 6)],
                reversal=values[active & (end == (-1 if turn is None else turn))],
                held=values[~active])


def native(q, u, start, stop):
    """Inclusive measurement endpoints. Each intervening 60 Hz write is retained."""
    idx = np.arange(start, stop-5)
    k = idx[:, None] + np.array([0, 2, 4])
    r = np.rint(u)
    x, mid = r[k+2]-r[k], r[k+1]-r[k]
    y = q[k+2]-q[k]
    changed = (x != 0).any((1, 2))
    unchanged = ((u[k] == u[k+1]) & (u[k+1] == u[k+2])).all((1, 2))
    keep = changed | (unchanged & (abs(y).max((1, 2)) >= 2))
    prev = q[idx]-q[np.maximum(idx-2, 0)]
    prev[idx < 2] = np.nan
    data = np.column_stack([v.reshape(len(idx), 9) for v in (x, y, mid)] + [prev])
    return data[keep]


def phases(game):
    offset = 0
    for point in game["points"]:
        obs = point["obs"]
        q, u = np.degrees(np.array([v[2:] for v in obs])[:, :, 1:4]).transpose(1, 0, 2)/STEP
        q = np.rint(q)
        req = [r for r in game["requests"] if offset <= r["tick"] < offset+len(q)]
        assert len(req) == point["offers"]
        for j, r in enumerate(req):
            lo = r["tick"]-offset
            nxt = req[j+1]["tick"]-offset if j+1 < len(req) else len(q)-1
            cut = r.get("recovery", nxt+offset)-offset
            assert lo <= cut <= nxt
            yield "approach", native(q, u, lo, cut), None
            if "recovery" in r:
                yield "recovery", native(q, u, cut, nxt), nxt-cut if j+1 < len(req) else None
        offset += len(q)


def banks(games):
    assert len(games) == 24 and all(g["complete"] for g in games)
    parts = {"recovery": [], "approach": []}
    times = []
    for g in games:
        for phase, data, ticks in phases(g):
            parts[phase].append(data)
            if ticks is not None:
                times.append(ticks)
    for name, values in parts.items():
        data = np.vstack(values)
        active = data[data[:, :9].any(axis=1)]
        summary = dict(segments=len(values), active=len(active), held=len(data)-len(active),
                       within8=int((abs(active[:, :9]).max(1) <= 8).sum()))
        if name == "recovery":
            summary.update(cue_ticks=times)
        yield name, data, summary


class Index:
    """Index one donor bank once across all target activations."""
    def __init__(self, donors):
        self.trees = {}
        active = donors[:, :9].any(axis=1)
        for held, mask in [(False, active), (True, ~active)]:
            ref = donors[mask]
            for n in (9, 18, 27, 30):
                valid = np.isfinite(ref[:, :n]).all(1)
                self.trees[held, n] = cKDTree(ref[valid, :n])

    def distance(self, data, held, n):
        usable = np.isfinite(data[:, :n]).all(1)
        result = np.full(len(data), np.inf)
        if usable.any():
            result[usable] = self.trees[held, n].query(data[usable, :n], p=np.inf, workers=1)[0]
        return result


def compare(rows, donors):
    """Nested max errors enforce a single witness across all required components."""
    scores = {}
    bank = donors if isinstance(donors, Index) else Index(donors)
    for name, v in rows.items():
        out = dict(n=len(v), with_prior=int(np.isfinite(v[:, -1]).sum()))
        for n, k in [(9, "request"), (18, "both"), (27, "half"), (30, "prior")]:
            err = bank.distance(v, name == "held", n)
            out[k] = int((err <= 2).sum())
            if n <= 18:
                out[k+"_errors"] = [int(x) if np.isfinite(x) else None for x in err]
        scores[name] = out
    return scores


def summarize(entries):
    result = {}
    for name in GROUPS:
        values = [entry[name] for entry in entries.values()]
        row = {k: sum(x[k] for x in values) for k in values[0] if not k.endswith("_errors")}
        for field in ("request", "both"):
            err = [v for x in values for v in x[field+"_errors"] if v is not None]
            row[field+"_median"] = float(np.median(err)) if err else None
        result[name] = row
    return result


def bounce(offers):
    for r in offers:
        rows = r["trace"]
        ids = [i for i, t in enumerate(rows) if t["started"] and not t["stopped"]]
        if not ids:
            continue
        assert ids == list(range(ids[0], ids[-1]+1))
        origin = r["prefix"]["origin"][1:4]
        tape = [(v["obs"]["now"]*1000, np.subtract(v["issued"][1:4], origin), v["encoder"])
                for v in rows[ids[0]:ids[-1]+2]]
        yield str(r["seed"]), target(tape)


def analyze():
    start = process_time()
    paths = {Path(__file__), Path(desk.__file__), ROOT/"PROTOCOL.md", Path("tests/test_recovery_scale.py")}

    def load(filename):
        paths.add(Path(filename))
        with gzip.open(filename) as f:
            return json.load(f)

    raw = desk.recorded()
    records = {k: target(tape) for k, tape in desk.read(StringIO(raw))}
    assert list(map(int, records)) == list(range(41, 59))
    targets = {"R7": dict(list(records.items())[:10]), "R8": dict(list(records.items())[10:])}
    for panel, name in [("cl1420", "original"), ("cl1434", "livelier")]:
        folder = Path("artifacts/cl1442_renew_motion")/panel/"vision/local"
        offers = [r for j in range(4) for r in load(folder/f"part-{j}.json.gz")]
        assert len(offers) == 36
        targets[name] = dict(bounce(offers))
        assert len(targets[name]) == 32

    scores, statistics = {}, {}

    def report(key, data):
        scores[key] = dict(rows=data, summary=summarize(data))

    for name in ("R7", "R8"):
        report("other_desk/"+name, {
            i: compare(row, np.vstack([v[k] for j, v in records.items() if i != j for k in ("active", "held")]))
            for i, row in targets[name].items()})
    for label, path in [("CL909", "cl909_intercept_games/carry/live-3.json.gz"),
                        ("CL914", "cl914_stroke_replication/carry/live-0.json.gz"),
                        ("CL916", None)]:
        games = (load("artifacts/"+path)["games"] if path else
                 [r["game"] for j in range(4)
                  for r in load(f"artifacts/cl916_smooth_recovery/new-{j}.json.gz")["rows"]])
        for phase, donors, summary in banks(games):
            tag = label+"/"+phase
            statistics[tag] = summary
            donors = Index(donors)
            for name, rows in targets.items():
                report(tag+"/"+name, {i: compare(r, donors) for i, r in rows.items()})
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}
    pins[desk.SOURCE] = sha256(raw.encode()).hexdigest()
    return dict(pins=pins, donors=statistics, scores=scores, cpu=process_time()-start)


if __name__ == "__main__":
    dest = ROOT/"results.json"
    result = analyze()
    if sys.argv[1:] == ["--record"]:
        with dest.open("x") as f:
            json.dump(result, f, allow_nan=False)
            f.write("\n")
    else:
        expected = json.loads(dest.read_text())
        assert result == dict(expected, cpu=result["cpu"])
    print("CPU", result["cpu"])
