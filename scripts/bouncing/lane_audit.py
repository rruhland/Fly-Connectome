"""Compare release, center error and repeat returns on the same simulated draws."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .energy_audit import summarize as energy
from .label_audit import paired


def middle(values):
    values = list(values)
    return round(median(values),3) if values else None


def geometry(trials):
    """Include the first edge crossing and condition later errors on reaching them."""
    for r in trials:
        if ([v["edge"] for v in r["lane"]]!=
                [False]*len(r["hits"])+[True]*(r["end"]=="edge")):
            raise ValueError("Unmatched lane events")
    first = [r["lane"][0] for r in trials if r["hits"]]
    second = [r["lane"][1] for r in trials if len(r["lane"])>=2]
    third = [r["lane"][2] for r in trials if len(r["lane"])>=3 and r["hits"][1]["rise"]>=45.]
    misses = [v["offset"] for v in third if v["edge"]]
    return dict(adjusted=sum(bool(r["adjustments"]) for r in trials),
                tilt_median=middle(abs(v["tilt"][0]) for v in first),
                exit_median=middle(abs(v["velocity"][0]) for v in first),
                attempts_2=len(second),offset_2_mm=middle(math.hypot(*v["offset"]) for v in second),
                inner_2=sum(not v["edge"] and math.hypot(*v["offset"])<=40. for v in second),
                attempts_3_high=len(third),miss_3_high=len(misses),
                pitch_miss_3_high=sum(abs(x)>abs(y) for x,y in misses),
                edge=sum(r["end"]=="edge" for r in trials))


def summarize(panel):
    for row in energy(panel):
        role = row["role"]
        trials = [r[role] for case in panel["cases"].values() for r in case["rows"]]
        deltas = paired([panel],role,"boost")["counts_wins_losses"].values()
        yield dict({k:v for k,v in row.items() if not k.startswith(("peak_","still_","best_"))},
                   gained_vs_boost=sum(p[1] for p in deltas),
                   lost_vs_boost=sum(p[2] for p in deltas),**geometry(trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    rows = [row for path in args.inputs for row in summarize(json.loads(path.read_text()))]
    rows.sort(key=lambda r:(r["first"],r["study"]))
    with args.out.open("w",newline="",encoding="utf-8") as dest:
        writer = csv.DictWriter(dest,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
