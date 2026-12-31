"""CL1978. Check paired contacts, deployment diagnostics and camera scales."""
import csv
import gzip
from hashlib import sha256
import io
import json
from time import process_time
import subprocess

import numpy as np

from . import desk_physics_challenge as experiment
from .desk_physics_challenge import ROOT, desk_landmarks as optical, audit

HASH = "a7e384daead46b4610fbd3bc2dbfeda9fc7d6a2a8bd225dc283c314d50ecdce8"


def read(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def desk():
    raw = subprocess.check_output(["git", "show", optical.DESK])
    assert sha256(raw).hexdigest() == HASH
    marks = {i: [] for i in range(51, 59)}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        if float(r["read_ms"]) >= 0:
            marks[int(r["id"])].append(optical.Mark(
                float(r["frame_ms"]), float(r["read_ms"]),
                *[float(r[k]) if r[k] else None for k in ("gap_r", "dx_r")]))
    data = {k: optical.landmarks(v) for k, v in marks.items()}
    return dict(source=optical.DESK, sha256=HASH, rows=data, stats=optical.summary(data.values()))


def failure(rows):
    """Classify first uncredited post-initial interaction after each run."""
    out = {}
    for r in rows:
        seq = r["power"]
        data = out.setdefault(seq, {})
        k = seq+1
        if not r["active"]:
            reason = "missed cue"
        elif k >= len(r["hits"]):
            reason = "no further contact"
        else:
            lift, rise, _, t, *_ = r["hits"][k]
            if t > r["end"]/30.+1.e-8:
                reason = "expired"
            elif lift <= .05:
                reason = "low lift" if rise >= .045 else "low lift and rise"
            elif rise < .045:
                reason = "low rise"
            else:
                reason = "peak after expiry"
        data[reason] = data.get(reason, 0)+1
    return out


def summary(rows):
    s = experiment.report(rows)
    s["failures"] = failure(rows)
    s["active_only"] = audit.summary([r for r in rows if r["active"]]) if s["armed"] else None
    s["powers50"] = sum(r["strict"] for r in rows)
    s["distribution"] = np.bincount([r["power"] for r in rows], minlength=9).tolist()
    s["by_body"] = {name: audit.summary([r for r in rows if (r["room"]>=4)==slow])
                    for name, slow in (("regular", False), ("slower", True))}
    return s


def gate(left, right):
    contrast = experiment.compare(left, right)
    groups = [audit.summary(rows) for rows in (left, right)]
    controls, proposal = groups
    criteria = dict(openings=proposal["runs"][0] >= controls["runs"][0],
                    pair45=contrast["power_remove_best"][1] > 0,
                    pair50=contrast["strict_remove_best"][1] > 0,
                    triples=len(set(r["room"] for r in right if r["power"]>=3)) >= 2,
                    jerk=proposal["measured"][2] <= controls["measured"][2],
                    reversals=proposal["measured"][3] <= controls["measured"][3])
    return dict(contrast, criteria=criteria, passed=all(criteria.values()))


def combine(groups):
    sets = {}
    for level in ("base", "elastic"):
        series = [g["rows"][level] for g in groups]
        keys = set.intersection(*(set(x) for x in series))
        sets[level] = {t: [r for s in series for r in s[t]] for t in sorted(keys)}
    sets["pooled"] = {t: sets["base"][t]+sets["elastic"][t] for t in sorted(keys)}
    physical = {t: gate(sets["base"][t], sets["elastic"][t]) for t in sorted(keys)}
    scores = {g: {t: summary(r) for t, r in data.items()} for g, data in sets.items()}
    matches = {g: {t: gate(r, data["mixed_normal"]) for t, r in data.items() if t!="mixed_normal"}
               for g, data in sets.items()}
    return dict(physical=physical, summary=scores, motor=matches)


def shared_height(rows):
    """Post hoc accounting for gains from newly activated matched releases."""
    outcomes = {}
    for tag in ("desk", "broad"):
        by_arm = outcomes[tag] = {}
        for label, low, high in (("common", True, True), ("new", False, True),
                                 ("lost", True, False), ("neither", False, False)):
            pairs = [(r, s) for r, s in zip(rows["base"][tag], rows["high"][tag])
                     if r["active"] == low and s["active"] == high]
            assert all(r["index"] == s["index"] for r, s in pairs)
            by_arm[label] = dict(n=len(pairs), scores=[experiment.field.score(leg)
                                                       for leg in zip(*pairs)])
    return outcomes


def main():
    start = process_time()
    cost = {p.stem: float(np.load(p)["cpu"]) for p in sorted(ROOT.glob("*.npz"))}
    for name in ("pilot", "screen", "mixed"):
        cost[name] = read(name)["cpu"]
    inputs = ["proxy_"+law for law in experiment.LAWS] + ["mjpg_both"]
    records = {}
    for case in inputs:
        data = read(case)
        cost[case] = data["cpu"]
        for name, family in data["rows"].items():
            for tag, rows in family.items():
                assert experiment.report(rows) == data["summary"][name][tag]
                assert all(0 <= r["strict"] <= r["power"] for r in rows)
                assert all(r["active"] or not any(map(any, r["command"])) for r in rows)
        records[case] = data
    for law in experiment.LAWS:
        s = records["proxy_"+law]["summary"]
        for k in ("base", "elastic"):
            print(law, k, [(t, s[k][t]["runs"][:4]) for t in
                           ("desk", "broad", "mixed_blind", "mixed_normal", "elastic_normal")])
    report = dict(desk=desk(), height=shared_height(records["proxy_constant"]["rows"]),
                  proxy=combine([records[k] for k in inputs[:-1]]),
                  mjpg=combine([records["mjpg_both"]]), waits=records["proxy_constant"]["waits"])
    cost["report"] = process_time()-start
    report.update(cpu=cost, total=sum(cost.values()))
    with (ROOT/"summary.json").open("x") as out:
        json.dump(report, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    print("CPU s", report["total"])


if __name__ == "__main__":
    main()
