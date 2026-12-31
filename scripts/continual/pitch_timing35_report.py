"""CL2035. Post-flight timing, movement and scoring audit. No simulator."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import pitch_field_report as base, pitch_field_timing as timing
from .pitch_field import divergence

ROOT = Path("artifacts/cl2035_pitch_timing")
ROLES = ("zero", "learned", "reversed")


def read(body):
    value = json.loads(gzip.decompress((ROOT / (body+".json.gz")).read_bytes()))
    assert value["body"] == body and value["seed"] == 203500
    for name, entries in value["histories"].items():
        sign = {"zero": 0, "learned": 1, "reversed": -1}[name.split("_")[1]]
        for k, r in enumerate(entries):
            assert k == 16*r["j"]+r["i"]
            if k >= 16:
                prev = entries[k-16]
                assert r["before"] == prev["after"]
                assert r["memory"] == (prev["inferred"] if prev["memory"] is None else prev["memory"])
            else:
                assert r["memory"] is None
            assert r["applied"] == sign*(r["memory"] or 0.)
            assert r["combined"] <= r["power"] and r["combined50"] <= r["strict"]
    return value["histories"], value["count"]


def stages(zero):
    """First opportunity for intervention is the first activation with an earlier estimate."""
    seen = set()
    indices = {k: [] for k in ("all", "unestimated", "retained", "first_use", "later_use",
                              "before_move", "moved", "restored")}
    for k, r in enumerate(zero):
        indices["all"].append(k)
        indices["before_move" if r["j"] < 4 else "moved" if r["j"] < 6 else "restored"].append(k)
        if r["memory"] is None:
            indices["unestimated"].append(k)
        else:
            indices["retained"].append(k)
            if r["active"]:
                indices["later_use" if r["i"] in seen else "first_use"].append(k)
                seen.add(r["i"])
    return indices


def timing_check(trio, ids, kernel):
    """Clock, target and forecast are fixed by the zero-shift baseline, never fed back."""
    forecasts, tracking = [], []
    for k in ids:
        z = trio["zero"][k]
        if not z["active"] or z["memory"] is None:
            continue
        fit = timing.window(z, kernel)
        if fit is None:
            continue
        x, d, observed = fit
        commands = np.asarray(z["command"][:z["end"]])[:, 1:4]
        a = int(np.flatnonzero((np.diff(commands, axis=0, prepend=0.) > 0.).any(axis=1))[0])
        if any(trio[name][k]["end"] < a+timing.N for name in ROLES):
            continue
        forecasts.append([float(np.abs(x+sign*d*z["memory"]-observed).mean())
                          for sign in (0., 1., -1.)])
        tracking.append([float(np.abs(x-np.rint(np.asarray(
            trio[name][k]["observed_pitch"])[a+1:a+timing.N+1])).mean()) for name in ROLES])
    first = base.average(forecasts)
    second = base.average(tracking)
    assert not forecasts or first[0] == second[0]
    return dict(n=len(forecasts), forecast=first, tracking=second)


def first_change(x, y):
    """Return actual reference and feedback differences at an identical physical prefix."""
    at = divergence(x, y)
    if at is None:
        return
    assert x["start"] == y["start"]
    a, b = (np.rint(v["observed_pitch"]).astype(int) for v in (x, y))
    assert np.array_equal(a[:at+1], b[:at+1])
    diff = np.flatnonzero((a != b).any(axis=1))
    seen = int(diff[0]) if len(diff) else None
    second = y["hits"][1][3] if len(y["hits"]) > 1 else None
    return dict(i=x["i"], offer=x["j"]+1, shift=x["applied"], start=x["start"], command=at,
                issued=[r["command"][at][1:4] for r in (x, y)], actual=seen,
                pitch=[v[seen].tolist() for v in (a, b)] if seen is not None else None,
                before_second=second is not None and at/30 < second,
                seen_before_second=second is not None and seen is not None and seen/30 < second,
                powers=[x["combined"], y["combined"]])


def movement(a, b):
    changes, delta, joint = [], [], []
    for x, y in zip(a, b, strict=True):
        event = first_change(x, y)
        if event is not None:
            changes.append(event)
            delta.append(x["combined"]-y["combined"])
        if min(len(x["clearance"]), len(y["clearance"])) > 1:
            joint.append([[r["hits"][1][0]*1000, r["hits"][1][3]*1000,
                           r["clearance"][1][1]*1000] for r in (x, y)])
    offsets = [e["actual"]-e["command"] for e in changes if e["actual"] is not None]
    return dict(first_changes=changes, different=len(changes), rounded=len(offsets),
                median_read_lag=median(offsets) if offsets else None,
                before_second=sum(e["before_second"] for e in changes),
                rounded_before_second=sum(e["seen_before_second"] for e in changes),
                improved=sum(z > 0 for z in delta), worse=sum(z < 0 for z in delta),
                tied=delta.count(0), shared_second=len(joint), second=base.average(joint))


def actor(body, motor, histories, kernel):
    rows = {k: histories[motor+"_"+k] for k in ROLES}
    phases = stages(rows["zero"])
    counts = {}
    for name, ids in phases.items():
        counts[name] = {k: base.grade([r[i] for i in ids], name in ("all", "retained"))
                        for k, r in rows.items()}
    timing_data = {name: timing_check(rows, phases[name], kernel)
                   for name in ("first_use", "later_use", "retained")}
    first = [rows["zero"][k]["memory"] for k in phases["first_use"]]
    contrasts = {k: base.compare(rows["learned"], rows[k]) for k in ("zero", "reversed")}
    effects = {k: movement(rows[k], rows["zero"]) for k in ("learned", "reversed")}
    return dict(phases=counts, comparisons=contrasts, motion=effects,
                timing=timing_data, estimate=base.average(first), fits=len(first))


def decision(panels):
    out = {}
    for body, value in panels.items():
        static = value["static"]
        contrast = static["comparisons"]
        zero = contrast["zero"]["combined"]
        if body in ("early", "late"):
            stats = static["phases"]["retained"]
            x, y = [stats[k]["measured"] for k in ("learned", "zero")]
            out[body] = dict(pair_gain=zero["pairs"] > 0, robust=zero["omitted"] > 0,
                             reversed=contrast["reversed"]["combined"]["pairs"] > 0,
                             strict=contrast["zero"]["combined50"]["pairs"] >= 0,
                             openings=zero["gained"][0] >= zero["lost"][0],
                             turns=x[3] <= 1.05*y[3], jerk_per_speed=x[2] <= 1.05*y[2])
        else:
            out[body] = dict(pairs=zero["pairs"] >= 0)
    return dict(checks=out, pass_all=all(all(v.values()) for v in out.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    kernel = np.asarray(json.loads(gzip.decompress(timing.PRIOR.read_bytes()))["kernels"]["same"][:2])
    results = {}
    for b in base.BODIES:
        rows, count = read(b)
        results[b] = {m: actor(b, m, rows, kernel) for m in ("static", "stock")}
        results[b]["distinct"] = count
        for motor in ("static", "stock"):
            record = results[b][motor]
            print(b, motor, [record["phases"]["all"][k]["combined"] for k in ROLES],
                  record["timing"]["retained"])
    out = dict(panels=results, decision=decision(results), order=ROLES)
    print(out["decision"])
    encoded = json.dumps(out, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    path = ROOT / "summary.json"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    assert path.read_bytes() == encoded


if __name__ == "__main__":
    main()
