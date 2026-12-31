"""CL2038. Audit historical opponent pressure and paired first arm changes."""
from collections import Counter
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from .rival_clock38_history import ROOT, SOURCE, checked, pins, save

ARCHIVES = {"settle": ("cl1987_rival_settle", "cl1993_rival_confirm"),
            "pressure": ("cl2000_rival_pressure",)*2,
            "guard": (SOURCE["earlier"].name,)*2,
            "join": ("cl2021_rival_join",)*2}


def read(role, panel, i, files):
    folder = ARCHIVES[role][int(panel == "next")]
    stem = "settle" if role == "settle" else panel
    path = ROOT.parent/folder/f"{stem}-{i}.json.gz"
    files.add(path)
    return json.loads(gzip.decompress(path.read_bytes()))["game"]


def observation(p, requests, offset, j):
    seq = p["placements"]["delivered"]
    prior = seq[j-1]["near_contact"]
    separation = next(e["time"] for e in p["events"] if e["time"] > prior["time"]
                     and e["kind"] == "separation" and e["collider"] == "learner_racket")
    start = requests[j-1]["tick"]-offset
    cue = requests[j]["tick"]-offset
    paid = next(k for k in range(start+1, cue+1) if p["obs"][k][0])
    first = next(k for k in range(paid, cue+1) if p["obs"][k][1] and p["obs"][k][1][4] < -.85)
    return dict(goal=p["placements"]["requested"][j]["target"], win=seq[j]["near_landed"],
                elapsed=first-separation*60., seconds=separation, first=first)


def pair(a, b):
    """First action divergence in a game. A successor is required on both sides."""
    offset = 0
    for p, q in zip(a["points"], b["points"]):
        n = min(len(p["actions"]), len(q["actions"]))
        diff = np.flatnonzero(np.any(np.not_equal(p["actions"][:n], q["actions"][:n]), axis=1))
        if not len(diff):
            if len(p["actions"]) != len(q["actions"]):
                return None
            offset += len(p["obs"])
            continue
        at = int(diff[0])+offset
        def requests(g, point):
            return [r for r in g["requests"] if offset <= r["tick"] < offset+len(point["obs"])]
        left, right = requests(a, p), requests(b, q)
        j = sum(r["tick"] <= at for r in left)
        if not j or min(len(left), len(right)) <= j:
            return None
        assert left[j-1]["choice"]["f"] == right[j-1]["choice"]["f"]
        first, other = observation(p, left, offset, j), observation(q, right, offset, j)
        edge = int(first["win"])-int(other["win"])
        return dict(point=p["point_index"], j=j, same=first["goal"] == other["goal"],
                    before=first, after=other, divergent=bool(edge),
                    advantage=edge*(first["elapsed"]-other["elapsed"]))
    return None


def comparisons(files):
    result = {}
    for a, b in zip(ARCHIVES, list(ARCHIVES)[1:]):
        rows = []
        for panel in ("earlier", "next"):
            for i in range(24):
                row = pair(read(a, panel, i, files), read(b, panel, i, files))
                if row:
                    rows.append(dict(panel=panel, game=i, **row))
        result[a+"_"+b] = dict(rows=rows, count=len(rows), same=sum(r["same"] for r in rows))
    effects = [r["advantage"] for g in result.values() for r in g["rows"] if r["divergent"]]
    return dict(pairs=result, count=len(effects), more=sum(v > 0 for v in effects),
                less=sum(v < 0 for v in effects), equal=effects.count(0.),
                median_reads=float(np.median(effects)))


def pressure(rows):
    def bucket(group):
        return dict(n=len(group), wins=sum(r["win"] for r in group), hits=sum(r["touch"] for r in group))
    def dist(data):
        return np.round(np.quantile(data, [.05, .25, .5, .75, .95]), 6).tolist() if data else []
    proof = [r["pressure"] for r in rows]
    phase = [abs(x["phase"]) for x in proof if x["phase"] is not None]
    return dict(all=bucket(rows), before=sum(x["asked_before"] for x in proof),
        intervals=dist([r["first"]-r["payment"] for r in rows]),
        support=Counter(x["atlas"] or "missing" for x in proof), error=dist(phase),
        over100ms=sum(x > .100 for x in phase),
        distribution={k: dist([x[k] for x in proof]) for k in ("spin", "lateral", "speed", "x")},
        early=bucket([r for r in rows if r["first"]-r["payment"] <= 14]),
        middle=bucket([r for r in rows if 14 < r["first"]-r["payment"] <= 22]),
        late=bucket([r for r in rows if r["first"]-r["payment"] > 22]),
        alternate=bucket([r for r in rows if r["pressure"]["alternate"]]),
        lower=bucket([r for r in rows if r["pressure"]["lower"]]),
        extreme=bucket([r for r in rows if r["pressure"]["x"] > .35]),
        fast=bucket([r for r in rows if r["pressure"]["speed"] > 7.]),
        spin=bucket([r for r in rows if r["pressure"]["spin"] > 30.]))


if __name__ == "__main__":
    files = {Path(__file__), Path(checked.__code__.co_filename)}
    files.update(Path("scripts/experimental")/f"{p}.py" for p in (
        "tt256_reachable_opponent", "tt261_sector_opponent", "tt273_cell_opponent"))
    panels = {k: checked(ROOT/f"history-{k}.json", files)["rows"] for k in ("earlier", "next")}
    shots = pressure(panels["earlier"]+panels["next"])
    prior = comparisons(files)
    save(ROOT/"pressure.json", dict(shots=shots, changes=prior,
         panels={k: pressure(v) for k, v in panels.items()}, cpu=process_time(), pins=pins(files)))
    print(shots, {k: v for k, v in prior.items() if k != "pairs"})
