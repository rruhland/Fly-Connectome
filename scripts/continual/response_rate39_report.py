"""CL2039. Read-only paired scoring and attribution without simulator import."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import pitch_field_report as base, pitch_timing35_report as timing

ROOT = Path("artifacts/cl2039_response_rate")
COMPARATORS = {
    "conditional": ("original", "conditional_frozen", "unconditional", "zero", "reversed",
                    "timing_only", "stock"),
    "unconditional": ("original", "unconditional_frozen", "stock"),
    "timing_only": ("conditional_frozen",),
    "zero": ("conditional_frozen",),
}


def read(name):
    data = json.loads(gzip.decompress((ROOT / (name+".json.gz")).read_bytes()))
    assert data["seed"] == 391100 and data["body"] == name
    histories = data["histories"]
    for role, rows in histories.items():
        assert len(rows) == 192
        for index, r in enumerate(rows):
            assert index == 24*r["j"]+r["i"]
            if role.endswith("_frozen") or role == "timing_only":
                assert r["after"] == r["before"]
            if role in ("conditional", "reversed", "timing_only"):
                assert r["applied"] == (-1 if role == "reversed" else 1)*(r["memory"] or 0.)
            else:
                assert r["applied"] == 0.
            if index >= 24:
                prior = rows[index-24]
                assert r["before"] == prior["after"]
                if role in ("conditional", "reversed", "timing_only"):
                    assert r["memory"] == (prior["inferred"] if prior["memory"] is None
                                           else prior["memory"])
            else:
                assert r["memory"] is None
    return histories, data["distinct"]


def summarize(rows):
    if not rows:
        return {"n": 0}
    return dict(base.grade(rows, True),
                estimated=sum(r["memory"] is not None for r in rows),
                applied=sum(r["applied"] != 0. for r in rows))


def contrast(a, b):
    paired = []
    for x, y in zip(a, b, strict=True):
        assert (x["i"], x["j"]) == (y["i"], y["j"])
        if x.get("early") and y.get("early") and y["early"][0] > 0.:
            if abs(x["early"][0]/y["early"][0]-1.) <= .1:
                paired.append([x["early"], y["early"]])
    outcomes = {}
    ids = np.array([r["i"] for r in a])
    for metric in base.METRICS:
        x, y = (np.array([r[metric] for r in rows]) for rows in (a, b))
        diff = (x >= 2).astype(int)-(y >= 2).astype(int)
        group = [int(diff[ids == k].sum()) for k in range(24)]
        outcomes[metric] = dict(total=int(x.sum()-y.sum()), pairs=sum(group),
            gained=[int(((x >= t) & (y < t)).sum()) for t in base.REACH],
            lost=[int(((y >= t) & (x < t)).sum()) for t in base.REACH],
            omitted=sum(group)-max(0, max(group)), room_pairs=group)
    events = timing.movement(a, b)
    changed = events.pop("first_changes")
    events["example"] = changed[0] if changed else None
    events["median_first_read"] = median([r["command"]-r["start"] for r in changed]) if changed else None
    return dict(outcomes, motion=events, matched_n=len(paired), early=base.average(paired))


def phases(history):
    source = history["original"]
    groups = dict(all=range(8), first=[0], second=[1], familiar=[2, 3], moved=[4, 5],
                  restored=[6, 7], later=range(1, 8))
    use = {k: [i for i, r in enumerate(source) if r["j"] in visits] for k, visits in groups.items()}
    shift = [next((r["inferred"] for r in source[i::24] if r["inferred"] is not None), None)
             for i in range(24)]
    types = ["unseen" if v is None else "slow" if v < -.33 else "fast" if v > .33 else "middle"
             for v in shift]
    for group in ("fast", "middle", "slow", "unseen"):
        use[group] = [i for i in use["later"] if types[source[i]["i"]] == group]
    for n, group in enumerate(("weak", "lively", "nonlinear", "dissipative")):
        use[group] = [i for i in use["all"] if source[i]["i"] % 4 == n]
    return use, shift


def evaluate(name):
    history, count = read(name)
    filtered, shifts = phases(history)
    stages = {phase: {label: summarize([rows[i] for i in indices])
                      for label, rows in history.items()} for phase, indices in filtered.items()}
    changes = {left: {right: contrast(history[left], history[right]) for right in alternatives}
               for left, alternatives in COMPARATORS.items()}
    return dict(stages=stages, comparison=changes, distinct=count, shifts=shifts)


def decision(data):
    comparisons = data["test"]["comparison"]["conditional"]
    a = data["test"]["stages"]["all"]
    x, y = a["conditional"], a["unconditional"]
    timing_tests = dict(
        pairs=all(comparisons[k]["combined"]["pairs"] > 0 for k in ("unconditional", "zero", "reversed")),
        robust=all(comparisons[k]["combined"]["omitted"] > 0 for k in ("unconditional", "zero")),
        openings=x["combined"][1] >= y["combined"][1],
        triples=x["combined"][3] >= y["combined"][3],
        stricter=x["combined50"][2] >= y["combined50"][2],
        turns=x["measured"][3] <= 1.05*y["measured"][3],
        jerk=x["measured"][2] <= 1.05*y["measured"][2],
        desk=data["desk"]["comparison"]["conditional"]["unconditional"]["combined"]["pairs"] >= 0)
    result = {"timing": timing_tests}
    for motor in ("conditional", "unconditional"):
        for tag, baseline in (("acquired", "original"), ("online", motor+"_frozen")):
            tests = {}
            for body in ("test", "desk"):
                diff = data[body]["comparison"][motor][baseline]["combined"]
                tests[body+"_robust"] = diff["omitted"] > 0
                tests[body+"_openings"] = diff["gained"][0] >= diff["lost"][0]
                if tag == "acquired":
                    tests[body+"_triples"] = diff["gained"][2] >= diff["lost"][2]
            result[motor+"_"+tag] = tests
    return dict(checks=result, passed={k: all(v.values()) for k, v in result.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = {body: evaluate(body) for body in ("test", "desk")}
    for body in data:
        for role, row in data[body]["stages"]["all"].items():
            print(body, role, row["combined"], row["combined50"], np.round(row["measured"], 2))
    data["decision"] = decision(data)
    print(data["decision"])
    output = ROOT / "summary.json"
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if args.record and not output.exists():
        with output.open("xb") as f:
            f.write(encoded)
    assert output.read_bytes() == encoded


if __name__ == "__main__":
    main()
