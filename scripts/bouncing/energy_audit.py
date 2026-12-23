"""Summarize paired simulated drops and second-impact speed interventions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .label_audit import paired
from .pitch_score import assisted


def summarize(panel):
    """One row per role. Keep failed triggers and failed returns in denominators."""
    for role in panel["summary"]:
        trials = [r[role] for case in panel["cases"].values() for r in case["rows"]]
        early = [r[role] for case in panel["cases"].values() for r in case["rows"][:2]]
        def count(rows,n):
            return sum(bool(r["settled"]) and len(assisted(r))>=n for r in rows)
        if any(len(r["impacts"])!=len(r["hits"]) for r in trials):
            raise ValueError("Missing simulated contact")
        seconds = [r["impacts"][1] for r in trials if len(r["hits"])>=2]
        boosts = [r for r in trials if r.get("boost")]
        row = {k:panel[k] for k in ("study","first","count","fps","recorded","reverse","transfer")}
        row["role"] = role
        row.update(n=len(trials),acquired=sum(r["acquired"] for r in trials),
                   triggered=sum(r["trigger"] for r in trials),
                   up=sum(bool(r["hits"]) and r["hits"][0]["speed"]>.01 for r in trials),
                   settled=sum(bool(r["settled"]) for r in trials),
                   assisted=sum(len(assisted(r)) for r in trials),
                   repeat=count(trials,2),early=count(early,2),
                   changed=count(trials,2) if panel["transfer"] else 0,
                   triple_return=count(trials,3))
        if "prior" in panel["summary"]:
            changes = paired([panel],role,"prior")
            pairs = list(changes["counts_wins_losses"].values())
            row.update(won=sum(p[1] for p in pairs),lost=sum(p[2] for p in pairs),
                       without_best=changes["without_best"])
        row.update(boost=len(boosts),premature=sum(not r["hits"] or
                   r["at"]+min(r["boost"])<r["hits"][0]["ms"] for r in boosts),
                   second=len(seconds),second_up=sum(len(r["hits"])>=2 and
                   r["hits"][1]["speed"]>.01 for r in trials))
        for field in ("still","peak","best"):
            values = [x[field] for x in seconds]
            row[field+"_45"] = sum(v>=45. for v in values)
            row[field+"_median_mm"] = round(median(values),3) if values else None
            row[field+"_max_mm"] = max(values,default=None)
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    rows = []
    for path in a.inputs:
        rows.extend(summarize(json.loads(path.read_text(encoding="utf-8"))))
    rows.sort(key=lambda r:(r["first"],r["study"]))
    with a.out.open("w",newline="",encoding="utf-8") as dest:
        keys = dict.fromkeys(k for r in rows for k in r)
        writer = csv.DictWriter(dest,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
