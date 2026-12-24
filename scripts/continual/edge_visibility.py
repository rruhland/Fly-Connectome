"""CL860. Post hoc visibility of edge departures under recorded CL855 commands."""
from collections import Counter
import json
from math import floor, hypot
from pathlib import Path
from statistics import mean, median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import departure, recall_ends_score as source

ROOT = Path("artifacts/cl860_edge_visibility")
run, sim, study = source.run, source.run.sim, source.study
SCORES = source.ROOT / "results.json"
LEADS = (67, 100, 133, 200)
RADIUS = 76.
# Replay the recorded references. No controller runs, and no evaluator data
# enters the recorded observations. Include all preparation commands.
NODE = """
const {plant}=require('./scripts/continual/recall_plant.cjs');
require('node:readline').createInterface({input:process.stdin}).on('line',line=>{
  const [sign,alt,cmd]=JSON.parse(line);
  const tick=plant(issued=>({issued}),sign,alt);
  const responses=cmd.map(u=>{const r=tick(u);return [r.measured,r.steps]});
  process.stdout.write(JSON.stringify(responses)+'\\n');
});
"""


class Crossings(departure.Account):
    """Use the actual tilted face basis at each crossing, including the miss."""
    def move(self, dt, gravity, previous, current, t):
        n = len(self.events)
        super().move(dt, gravity, previous, current, t)
        if len(self.events) > n:
            event = self.events[-1]
            axes = 1000 * current.rotation.T @ np.asarray(event["offset"])
            assert abs(axes[2]) < 1e-8
            event["xy_mm"] = axes[:2].tolist()


def classify(x, y):
    if min(abs(x), abs(y)) > RADIUS:
        return "both"
    if abs(x) > RADIUS:
        return "across"
    if abs(y) > RADIUS:
        return "along"
    return "diagonal" if hypot(x, y) > RADIUS else "inside"


def features(obs, marks, now):
    """Only use delivered camera data and a fixed 100 ms shaft projection."""
    latest = None
    seen = set()
    for mark in marks:
        assert mark["gate"]["read"] <= now
        w = mark["wrist"]
        if not w or not w["ball"]:
            continue
        stamp = w["stamp"]
        assert stamp <= mark["gate"]["read"]
        if stamp in seen or now-stamp > .085:
            continue
        seen.add(stamp)
        if latest is None or stamp > latest["stamp"]:
            latest = w
    shaft = obs["shaft"]
    x = None
    if latest is not None:
        u, _, radius = latest["ball"]
        x = 20 * (u - 239.5) / radius
    y = 1000 * (shaft["y"] + .1 * shaft["vy"]) if shaft else None
    return dict(wrist=latest, shaft=shaft, vx=obs["drift"]["vx"], x=x, y=y,
                radius=hypot(x, y) if x is not None and y is not None else None)


def before(row, when, lead):
    # Only the offline selector sees the crossing time. Lead sets the
    # observation cutoff, never the projection interval in features().
    i = floor((when - lead*.001) * 30)
    t = row["trace"][i+15]
    now = i / 30
    assert t["i"] == i and t["obs"]["now"] == now and when-now >= lead*.001-1e-12
    marks = [m for m in row["detections"] if m["gate"]["read"] <= now]
    return dict(now=now, lead_ms=1000*(when-now), enabled=t["started"] and not t["stopped"],
                readout=t["readout"] is not None, **features(t["obs"], marks, now))


def replay(row, g, proc):
    raw = row["prefix"]["prep"] + row["trace"]
    cmd = [row["sign"], study.alternate(g), [r["issued"] for r in raw]]
    proc.stdin.write(json.dumps(cmd, allow_nan=False) + "\n")
    proc.stdin.flush()
    replies = json.loads(proc.stdout.readline())
    assert all(t["measured"] == reply[0] for t, reply in zip(raw, replies, strict=True))
    with (study.view(g), patch.object(sim.play.desk, "World", Crossings),
          study.panel.study.ready.prepared(row["angle"], row["level"], row["prefix"])):
        rig = sim.motor.prior.rig_for(row["mode"], row["flex"])[0]
        world = sim.play.desk.World(rig, row["seed"], "drop")
        for t, (_, steps) in zip(row["trace"], replies[30:], strict=True):
            world.advance(t["i"], steps)
            if world.end:
                break
    assert world.end == row["end"] == "edge" and world.hits == row["contacts"]
    assert len(world.events) == len(world.hits)+1
    prior, miss = world.events[-2:]
    assert miss["miss"] and not prior["miss"]
    x, y = miss["xy_mm"]
    return dict(seed=row["seed"], role=row["role"], flex=row["flex"], contacts=len(world.hits),
                category=classify(x, y), across_dominant=abs(x) > abs(y),
                prior=prior, miss=miss, previous=before(row, prior["t"], 100),
                views={str(k): before(row, miss["t"], k) for k in LEADS})


def assess(rows, lead):
    pairs = [(r, r["views"][str(lead)]) for r in rows]
    wrist = [(r, v) for r, v in pairs if v["x"] is not None]
    side = [(r, v) for r, v in pairs if v["y"] is not None]
    drift = [(r, v) for r, v in pairs if v["vx"] is not None]

    def axis(data, key, i):
        target = [(r["miss"]["xy_mm"][i], v[key]) for r, v in data]
        return dict(n=len(target), matching_sign=sum(a*b > 0 for a,b in target),
                    mae_mm=mean(abs(a-b) for a,b in target) if target and key != "vx" else None)

    return dict(wrist=axis(wrist, "x", 0), shaft=axis(side, "y", 1), opening_vx=axis(drift, "vx", 0),
                enabled=sum(v["enabled"] for _, v in pairs), readout=sum(v["readout"] for _, v in pairs))


def summary(rows):
    valid = [(r["views"]["100"], r["previous"]) for r in rows]
    paired = [(v, p) for v, p in valid if v["radius"] is not None and p["radius"] is not None]
    def med(event):
        return [median(abs(r[event]["xy_mm"][i]) for r in rows) for i in (0, 1)]
    return dict(n=len(rows), seeds=sorted({r["seed"] for r in rows}),
                categories=dict(Counter(r["category"] for r in rows)),
                across_dominant=sum(r["across_dominant"] for r in rows),
                median_abs_mm=med("miss"), prior_median_abs_mm=med("prior"),
                leads={str(k): assess(rows, k) for k in LEADS},
                paired=dict(n=len(paired), larger=sum(v["radius"] > p["radius"] for v, p in paired),
                            miss_above=sum(v["radius"] > RADIUS for v, _ in paired),
                            prior_above=sum(p["radius"] > RADIUS for _, p in paired)))


def grade(rows):
    return dict(all=summary(rows), long=summary([r for r in rows if r["longest"] >= 8]),
                short=summary([r for r in rows if r["longest"] < 8]),
                by_seed={str(seed): summary([r for r in rows if r["seed"] == seed])
                         for seed in sorted({r["seed"] for r in rows})})


def report():
    source_data = json.loads(SCORES.read_text())
    hashes = dict(source_data["hashes"])
    for name, digest in hashes.items():
        assert run.base.digest(Path(name)) == digest
    for path in (Path(__file__), SCORES, Path(departure.__file__), Path(sim.play.desk.__file__)):
        hashes[str(path.resolve().relative_to(Path.cwd()))] = run.base.digest(path)
    cases = {(r["seed"], k): r for k, group in source_data["groups"].items() for r in group}
    rows = []
    with subprocess.Popen(["node", "-e", NODE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        for stream in study.STREAMS:
            for g, args, _, _, old in run.branches(stream):
                if old["level"] is None:
                    continue
                row, _ = source.extend(old, {})
                score = cases.pop((row["seed"], row["role"]))
                assert row["end"] == score["end"]
                if row["end"] == "edge":
                    rows.append(dict(replay(row, g, proc), longest=score["longest"]))
    assert not cases and proc.returncode == 0 and len(rows) == 46
    return dict(hashes=hashes, rows=rows, **grade(rows))


if __name__ == "__main__":
    start, child = process_time(), run.child_cpu()
    data = report()
    (ROOT / "results.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(data["all"])
    print("Python CPU", process_time()-start, "child CPU", run.child_cpu()-child)
