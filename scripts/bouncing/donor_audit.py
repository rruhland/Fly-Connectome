"""Check paired histories and export aggregate scores without local observations."""
import argparse
import csv
import json
from pathlib import Path
import sys

from .label_audit import paired
from .unwind_audit import report


def check(panel):
    """Reject accidental carry between independent draws or contamination by siblings."""
    previous = 0
    for case in panel["cases"].values():
        for row in case["rows"]:
            prior = row["prior"]
            if panel["study"] in ("archive","loaded"):
                if previous and previous!=prior["inherited"]:
                    raise ValueError("Changed checkpoint")
                previous = prior["inherited"]
                if prior["weight"] or prior["response_prior"]:
                    raise ValueError("Expected new session")
            else:
                if prior["inherited"]!=previous:
                    raise ValueError("Incomplete donor history")
                previous = prior["updates"]
            for k,r in row.items():
                if k in ("hold","reset","cold","frozen"):
                    continue
                weight = 0. if k in ("new_pitch","restart","relative") else prior["weight"]
                window = False if k in ("new_window","restart","relative") else prior["response_prior"]
                if r["weight"]!=weight or r["response_prior"]!=window:
                    raise ValueError("Wrong response context")
                expected = prior["inherited"]
                if k in ("relative","new_motor"):
                    expected = 0
                if k in ("older","single"):
                    expected -= row["single" if k=="older" else "older"]["inherited"]
                if r["inherited"]!=expected or expected<0:
                    raise ValueError("Wrong inverse history")


def scores(panel):
    check(panel)
    for k,r in report([panel]).items():
        pairs = paired([panel],"prior",k)
        groups = pairs["counts_wins_losses"]
        w,l = [sum(x[j] for x in groups.values()) for j in (1,2)]
        yield dict(study=panel["study"],first=panel["first"],count=panel["count"],
                   transfer=int(panel["transfer"]),reverse=int(panel["reverse"]),
                   recorded=int(panel["recorded"]),room=int(panel["room"]),
                   fps=panel["fps"] or "mixed",role=k,
                   **{x:r[x] for x in ("n","acquired","triggered","up","settled","assisted",
                                        "repeat","early","changed","triple_return")},
                   before=groups["before"][0],later=groups["later"][0],
                   prior_gained=w,prior_lost=l,prior_net_without_best=pairs["without_best"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    rows = [row for p in args.paths for row in scores(json.loads(p.read_text()))]
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda row:row["first"]))
