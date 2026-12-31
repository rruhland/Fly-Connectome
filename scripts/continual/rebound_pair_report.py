"""Read-only CL2029 scorer. Uses only the saved comparisons, no simulator."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path("artifacts/cl2029_rebound_pair")
OK = "optical interpolation"


def ambiguous():
    """Two continuous increasing outgoing speeds with decreasing w/u."""
    v = 9.81*8/60
    result = {}
    for speed in (.24, .29):
        curve = [(0., 0.), (1.24, 1.24*.72), (v+speed, v-speed), (2., 1.24)]
        for (x, y), (a, b) in zip(curve, curve[1:]):
            assert a > x and b > y and b*x <= y*a
        result[round(speed*1000)] = curve
    return result


def avg(a):
    values = list(a)
    return round(mean(values), 4) if values else None


def comparison(items, ceilings, truth="target"):
    """Compare both estimators on identical offers, then the eight ceiling hypotheses."""
    outcomes = Counter()
    errors = []
    for r, opening, pair, bounds in items:
        expected = 1000*r[truth]
        errors.append((r["group"], abs(opening-expected), abs(pair-expected)))
        if not bounds[0] <= expected <= bounds[1]:
            outcomes["outside_bounds"] += 1
        if bounds[0] <= max(ceilings) <= bounds[1]:
            outcomes["ambiguous_highest"] += 1
        for cap in ceilings:
            old = (opening > cap) == (expected > cap)
            new = (pair > cap) == (expected > cap)
            outcomes["wrong_first"] += int(not old)
            outcomes["wrong_pair"] += int(not new)
            outcomes["gained"] += int(new and not old)
            outcomes["lost"] += int(old and not new)
            outcomes["understated"] += int(pair <= cap < expected)
            outcomes["overstated"] += int(expected <= cap < pair)
            outcomes["ambiguous"] += int(bounds[0] <= cap <= bounds[1])
    groups = {i for i, _, _ in errors}
    trimmed = min((avg(x-y for i, x, y in errors if i != g)
                   for g in groups), default=None) if len(groups) > 1 else None
    return dict(n=len(items), groups=len(groups), opening_mae=avg(x for _, x, _ in errors),
                pair_mae=avg(y for _, _, y in errors), trimmed_gain=trimmed,
                pair_worst=round(max((y for _, _, y in errors), default=0.), 4),
                ceiling_comparisons=len(items)*len(ceilings), outcomes=outcomes)


def study(rows, mode, ceilings):
    rows = [r for r in rows if mode in r]
    exact, observed = [], []
    for r in rows:
        a, b = r["exact"], r[mode]
        if "pair" in a:
            exact.append((r, 1000*a["opening"], 1000*a["pair"], [1000*x for x in a["bounds"]]))
        if "required_mm_s" in b:
            observed.append((r, b["opening_mm_s"], b["required_mm_s"], b["monotone_range_mm_s"]))
    laws = {}
    for level in sorted({r["level"] for r in rows}):
        for damped in (False, True):
            all_law = [r for r in rows if r["level"] == level and r["damped"] == damped]
            items = [a for a in observed if a[0]["level"] == level and a[0]["damped"] == damped]
            first = all_law[0]
            laws[f"{level}-{'damped' if damped else 'fixed'}"] = dict(
                attempts=len(all_law), true_mm_s=round(1000*first["target"], 4),
                two_hits=sum(len(r["hits"]) >= 2 for r in all_law),
                bracketed=sum("pair" in r["exact"] for r in all_law),
                result=comparison(items, ceilings))
    shared = [x for x in observed if "pair" in x[0]["exact"]]
    error = [abs(value-1000*r["exact"]["pair"]) for r, _, value, _ in shared]
    return dict(offers=len(rows), two_hits=sum(len(r["hits"]) >= 2 for r in rows),
                visible_fall=sum(r[mode].get("visible_fall", False) for r in rows),
                side_only=sum(r[mode].get("side_status") == OK for r in rows),
                statuses=Counter(r[mode]["status"] for r in rows),
                ideal=comparison(exact, ceilings), observed=comparison(observed, ceilings),
                both_bracketed=len(shared), observed_vs_ideal_mae=avg(error),
                observed_time_mismatch=sum(not r[mode]["time_match"] for r, *_ in observed),
                active_radius=comparison(observed, ceilings, "radial"),
                active_coupling=comparison(observed, ceilings, "coupling"),
                laws=laws)


def report():
    raw = gzip.decompress((ROOT / "results.json.gz").read_bytes())
    data = json.loads(raw)
    assert data["reader"] == sha256(Path("scripts/continual/rebound_pair.py").read_bytes()).hexdigest()
    rows = data["rows"]
    nominal = [r for r in rows if not r["stress"]]
    stress = [r for r in rows if r["stress"]]
    rendered = [r for r in nominal if "mjpg" in r]
    assert len(nominal) == len(stress) == 192 and len(rendered) == 48
    cap = [1000*v for v in data["ceilings"].values()]
    assert len(set(cap)) == 8
    return dict(units="mm/s", seed=data["seed"], controls=data["controls"],
                ambiguity=ambiguous(), ceilings_mm_s={k: 1000*v for k, v in data["ceilings"].items()},
                nominal=study(nominal, "proxy", cap), stress=study(stress, "proxy", cap),
                rendered=study(rendered, "mjpg", cap), same_subset=study(rendered, "proxy", cap),
                common_rendered=sum(all(r[m]["status"] == OK for m in ("mjpg", "proxy"))
                                    for r in rendered))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = report()
    path = ROOT / "summary.json"
    encoded = (json.dumps(data, allow_nan=False, indent=2, sort_keys=True)+"\n").encode()
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    if encoded != path.read_bytes():
        raise ValueError("Changed results")
    for k in ("nominal", "stress", "rendered", "same_subset"):
        print(k, data[k]["statuses"], data[k]["observed"])


if __name__ == "__main__":
    main()
