"""CL2031. Compare saved campaigns without the arm, optical models or policy."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np
from . import pitch_field as score

ROOT = Path("artifacts/cl2031_pitch_field")
BODIES = ("same", "early", "late", "desk")
METRICS = ("power", "strict", "combined", "combined50")
REACH = (1, 2, 3, 4, 8)
PHASES = dict(all=range(8), first=[0], familiar=[1, 2, 3], moved=[4], next=[5],
              restored=[6, 7], later=range(1, 8))
COMPARISONS = {
    "acquired": ("static_online", "stock_online"),
    "independent": ("static_frozen", "stock_frozen"),
    "carry": ("static_online", "static_frozen"),
    "context": ("static_online", "static_wrong"),
    "stock_carry": ("stock_online", "stock_frozen"),
    "stock_context": ("stock_online", "stock_wrong"),
}


def read(body):
    data = json.loads(gzip.decompress((ROOT / (body+".json.gz")).read_bytes()))
    assert data["body"] == body
    rows = data["histories"]
    for key, history in rows.items():
        assert len(history) == 128
        for k, r in enumerate(history):
            assert k == 16*r["j"]+r["i"]
            if k >= 16:
                assert history[k-16]["after"] == r["before"]
            if key.endswith("_frozen"):
                assert r["before"] == r["after"] and r["source"] is None
            if key.endswith("_wrong") and r["source"] is not None:
                assert r["source"] != r["i"]
                assert history[16*r["j"]+r["source"]]["reading"] is not None
            hits = r["hits"][:len(r["clearance"])]
            for metric, height in (("combined", .045), ("combined50", .050)):
                assert score.streak(hits, r["clearance"], height) == r[metric]
            assert r["combined"] <= r["power"] and r["combined50"] <= r["strict"]
    return rows, data["count"]


def average(items):
    return np.mean(items, axis=0).round(6).tolist() if items else None


def grade(rows, motion=False):
    out = dict(n=len(rows), active=sum(r["active"] for r in rows), late=sum(r["late"] for r in rows),
               learning=sum(r["before"] != r["after"] for r in rows))
    for metric in METRICS:
        values = [r[metric] for r in rows]
        out[metric] = [sum(values), *(sum(x >= k for x in values) for k in REACH)]
        if motion:
            out[metric+"_median_peak"] = [median(values), max(values)]
    if motion:
        for key in ("issued", "measured", "early", "coast", "held_axes"):
            out[key] = average([r[key] for r in rows if key in r])
        out["reasons"] = Counter(r["reason"] for r in rows)
        out["yielded"] = sum(r["reading"] is not None for r in rows)
    return out


def compare(a, b):
    changes = {}
    for metric in METRICS:
        x, y = (np.array([r[metric] for r in rows]) for rows in (a, b))
        diff = (x >= 2).astype(int)-(y >= 2).astype(int)
        groups = [int(diff[i::16].sum()) for i in range(16)]
        changes[metric] = dict(total=int(x.sum()-y.sum()),
            gained=[int(((x >= k) & (y < k)).sum()) for k in REACH],
            lost=[int(((x < k) & (y >= k)).sum()) for k in REACH],
            pairs=sum(groups), omitted=sum(groups)-max(0, max(groups)), room_pairs=groups)
    first = []
    before_second = rounded = 0
    matched = []
    for x, y in zip(a, b, strict=True):
        assert (x["j"], x["i"]) == (y["j"], y["i"])
        t = score.divergence(x, y)
        if t is not None:
            first.append(t-x["start"])
            if len(y["hits"]) > 1 and t/30 < y["hits"][1][3]:
                before_second += 1
            movement = np.rint(x["observed_pitch"]) != np.rint(y["observed_pitch"])
            rounded += int(movement[:61].any())
        if ("early" in x and "early" in y and y["early"][0] > 0.
                and abs(x["early"][0]/y["early"][0]-1) <= .1):
            matched.append([x["early"], y["early"]])
    changes["movement"] = dict(different=len(first), prior_to_second=before_second,
                               median_reads=median(first) if first else None, rounded=rounded,
                               matched=len(matched), early=average(matched))
    return changes


def panel(body):
    histories, n = read(body)
    phases = {}
    for name, visits in PHASES.items():
        rows = {k: [v for v in values if v["j"] in visits] for k, values in histories.items()}
        phases[name] = {k: grade(r, name == "all") for k, r in rows.items()}
    different = {key: compare(histories[x], histories[y]) for key, (x, y) in COMPARISONS.items()}
    laws = {label: {k: grade([r for r in v if r["i"] % 4 == i])
                    for k, v in histories.items()}
            for i, label in enumerate(("weak", "lively", "nonlinear", "dissipative"))}
    return dict(distinct=n, phases=phases, laws=laws, comparisons=different)


def decision(data):
    base = data["same"]
    measures = base["phases"]["all"]
    a, b = measures["static_online"], measures["stock_online"]
    gains = base["comparisons"]["acquired"]
    transfer = {}
    for key in ("combined", "combined50"):
        transfer[key] = dict(nominal=gains[key]["pairs"] > 0, robust=gains[key]["omitted"] > 0,
                             openings=a[key][1] >= b[key][1],
                             timing=all(data[t]["comparisons"]["acquired"][key]["pairs"] >= 0
                                        for t in ("early", "late")))
    transfer["motion"] = {k: a["measured"][j] <= 1.05*b["measured"][j]
                          for k, j in (("jerk_per_speed", 2), ("turns", 3))}
    learning = {}
    for key in ("carry", "context"):
        learning[key] = dict(robust=base["comparisons"][key]["combined"]["omitted"] > 0,
                             timing=all(data[t]["comparisons"][key]["combined"]["pairs"] > 0
                                        for t in ("early", "late")))
    return dict(transfer=transfer, adaptation=learning,
                passed={k: all(all(v.values()) for v in tests.values())
                        for k, tests in (("transfer", transfer), ("adaptation", learning))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = {k: panel(k) for k in BODIES}
    for k, d in data.items():
        for role, row in d["phases"]["all"].items():
            print(k, role, row["power"], row["combined"], row["combined50"])
    data["decision"] = decision(data)
    data["columns"] = ["total", "opening", "pair", "triple", "four", "eight"]
    print(data["decision"])
    payload = (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    path = ROOT / "summary.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    if payload != path.read_bytes():
        raise ValueError("Report changed")


if __name__ == "__main__":
    main()
