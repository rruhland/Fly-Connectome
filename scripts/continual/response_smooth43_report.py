"""CL2043. Grade saved histories independently of motor and simulated court."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np

from . import response_rate39_report as earlier
from . import pitch_field as grade

ROOT = Path("artifacts/cl2043_response_smooth")
BASE = "unconditional"
COMPARE = {"full": (BASE, "full_frozen", "stock", "adjusted", "repeated"),
           "repeated": (BASE, "repeated_frozen", "stock"),
           "adjusted": (BASE,), BASE: ("stock", BASE+"_frozen"),
           "repeated_frozen": (BASE+"_frozen",), "full_frozen": (BASE+"_frozen",)}
PHASES = dict(all=range(8), first=[0], second=[1], familiar=[2, 3],
              moved=[4, 5], restored=[6, 7], later=range(1, 8))


def read(body):
    record = json.loads(gzip.decompress((ROOT/(body+".json.gz")).read_bytes()))
    assert record["body"] == body and record["seed"] == 431100
    histories = record["histories"]
    for name, rows in histories.items():
        assert len(rows) == 192
        for index, row in enumerate(rows):
            assert index == 24*row["j"]+row["i"]
            if name.endswith("_frozen"):
                assert row["before"] == row["after"]
            if index >= 24:
                assert row["before"] == rows[index-24]["after"]
            hits = row["hits"][:len(row["clearance"])]
            for key, bound in (("combined", .045), ("combined50", .050)):
                assert grade.streak(hits, row["clearance"], bound) == row[key]
            assert row["combined"] <= row["power"] and row["combined50"] <= row["strict"]
            assert len(row["repetition"]) == max(0, row["end"]-row["start"])
            last = 0.
            for value in row["repetition"]:
                assert value in (0., .5*(1.+last))
                last = value
    return histories, record["distinct"]


def stale_tail(row):
    n = 0
    for v in reversed(row["repetition"]):
        if not v:
            break
        n += 1
    return n


def stopping(rows):
    """Rates at each of the final three decisions, speed into hold and actual held path."""
    if not rows:
        return dict(n=0)
    command, measured, stale = [], [], []
    for r in rows:
        end = r["end"]
        u = np.r_[[[0., 0., 0.]], np.asarray(r["command"])[:, 1:4]]
        q = np.asarray(r["observed_pitch"])
        assert end >= 3
        command.append(np.linalg.norm(np.diff(u[end-3:end+1], axis=0), axis=1))
        measured.append(np.linalg.norm(np.diff(q[end-3:end+2], axis=0), axis=1))
        stale.append(stale_tail(r))
    coast = np.array([r["coast"] for r in rows])
    return dict(n=len(rows), last_stale=Counter(map(str, stale)), commands=earlier.base.average(command),
                joints=earlier.base.average(measured), mean=float(coast.mean()),
                quantiles=np.quantile(coast, [.5, .9, .95, 1.]).tolist())


def summarize(rows):
    output = earlier.base.grade(rows, True)
    if rows:
        active = [r for r in rows if r["active"]]
        output["stop"] = {key: stopping([r for r in active if r["reason"] == key])
                          for key in ("expired", "timeout")}
    return output


def contrast(left, right):
    # CL2039 used an additional timing signal. Here the value is zero for both motor roles.
    a, b = ([dict(r, applied=0.) for r in rows] for rows in (left, right))
    result = earlier.contrast(a, b)
    matched, at_end, timing = [], [], []
    for x, y in zip(a, b, strict=True):
        if min(len(x["clearance"]), len(y["clearance"])) < 2:
            continue
        if not (x.get("early") and y.get("early") and y["early"][0] > 0.):
            continue
        if abs(x["early"][0]/y["early"][0]-1.) > .1:
            continue
        t, u = (r["hits"][1][3] for r in (x, y))
        if abs(t-u) > 1./60.:
            continue
        matched.append((x, y))
        timing.append([t, u])
        if x["end"] == y["end"] and x["reason"] == "expired" and y["reason"] == "expired":
            at_end.append((x, y))
    def report(pairs):
        if not pairs:
            return dict(n=0)
        return dict(n=len(pairs), early=earlier.base.average([[x["early"], y["early"]]
                                                          for x, y in pairs]),
                    measured=earlier.base.average([[x["measured"], y["measured"]] for x, y in pairs]),
                    coast=earlier.base.average([[x["coast"], y["coast"]] for x, y in pairs]),
                    pairs=[sum(r["combined"] >= 2 for r in group) for group in zip(*pairs)])
    result["similar_timing"] = dict(report(matched), second_s=earlier.base.average(timing))
    result["same_end"] = report(at_end)
    result["shorter"] = sum(x["end"] < y["end"] for x, y in zip(a, b))
    result["longer"] = sum(x["end"] > y["end"] for x, y in zip(a, b))
    return result


def recovery(histories):
    """Exploratory grouping by eventual recovery on the frozen control's public trajectory."""
    rows = {k: [] for k in ("equal", "one", "several", "terminal", "already_fresh")}
    for a, b in zip(histories["repeated_frozen"], histories[BASE+"_frozen"], strict=True):
        at = grade.divergence(a, b)
        if at is None:
            rows["equal"].append((a, b, 0.))
            continue
        assert a["start"] == b["start"]
        ix = at-b["start"]
        value = b["repetition"][ix]
        assert a["repetition"][:ix+1] == b["repetition"][:ix+1]
        assert any(b["repetition"][:ix+1])
        if value == 0.:
            # Identical issued rates can have different accepted lateral contributions.
            rows["already_fresh"].append((a, b, value))
            continue
        remaining = b["repetition"][ix+1:]
        category = ("terminal" if 0. not in remaining else
                    "one" if value == .5 and remaining[0] == 0. else "several")
        rows[category].append((a, b, value))
    def score(group):
        return dict(n=len(group), first_miss=sum(x == .5 for a, b, x in group),
                    gained=sum(a["combined"] >= 2 > b["combined"] for a, b, x in group),
                    lost=sum(b["combined"] >= 2 > a["combined"] for a, b, x in group),
                    coast=earlier.base.average([[a["coast"], b["coast"]] for a, b, x in group]))
    return {key: score(group) for key, group in rows.items()}


def evaluate(body):
    histories, count = read(body)
    stages = {name: {k: summarize([r for r in rows if r["j"] in visits]) for k, rows in histories.items()}
              for name, visits in PHASES.items()}
    for i, name in enumerate(("weak", "lively", "nonlinear", "dissipative")):
        stages[name] = {k: summarize([r for r in rows if r["i"] % 4 == i])
                        for k, rows in histories.items()}
    comparisons = {k: {b: contrast(histories[k], histories[b]) for b in refs} for k, refs in COMPARE.items()}
    return dict(distinct=count, stages=stages, comparisons=comparisons, recovery=recovery(histories))


def decision(panels):
    result = {}
    for mode in ("full", "repeated", BASE):
        learning, retained = {}, {}
        for body, panel in panels.items():
            c = panel["comparisons"][mode]
            diff = c[mode+"_frozen"]["combined"]
            learning[body] = dict(robust=diff["omitted"] > 0, openings=diff["gained"][0] >= diff["lost"][0])
            if mode == BASE:
                continue
            a, b = [panel["stages"]["all"][k] for k in (mode, BASE)]
            matched = c[BASE]
            retained[body] = dict(openings=a["combined"][1] >= .95*b["combined"][1],
                                  pairs=a["combined"][2] >= .9*b["combined"][2],
                                  triples=a["combined"][3] >= .85*b["combined"][3],
                                  stricter=a["combined50"][2] >= .85*b["combined50"][2],
                                  measured=a["measured"][3] <= .9*b["measured"][3],
                                  coast=a["coast"] <= .9*b["coast"],
                                  jerk=a["measured"][2] <= 1.05*b["measured"][2],
                                  speed=matched["matched_n"] >= 80 and
                                  matched["early"][0][3] <= 1.05*matched["early"][1][3])
        result[mode+"_online"] = learning
        if retained:
            result[mode] = retained
    return dict(checks=result, passed={k: all(all(x.values()) for x in d.values()) for k, d in result.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    panels = {key: evaluate(key) for key in ("test", "desk")}
    for body, panel in panels.items():
        for key, row in panel["stages"]["all"].items():
            print(body, key, row["combined"], row["combined50"],
                  np.round([row["coast"], *row["measured"]], 2))
    summary = dict(panels=panels, decision=decision(panels))
    print(summary["decision"])
    output = ROOT/"summary.json"
    encoded = json.dumps(summary, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if args.record and not output.exists():
        with output.open("xb") as stream:
            stream.write(encoded)
    assert output.read_bytes() == encoded


if __name__ == "__main__":
    main()
