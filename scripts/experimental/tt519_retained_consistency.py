"""Recount retained direct-arm play across three independently assigned cohorts."""
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

ARTIFACTS = Path("artifacts")
COHORTS = {
    "TT503": ("tt503_factored_servo/streak-*-phased.json.gz", 24),
    "TT507": ("tt507_paid_phase_course/transfer/new-*-original.json.gz", 16),
    "TT519": ("tt519_fresh_replication/streak-*-incumbent.json.gz", 24),
}


def recount():
    starts = []
    releases = set()
    for cohort, (pattern, expected) in COHORTS.items():
        paths = sorted(ARTIFACTS.glob(pattern))
        if len(paths) != expected:
            raise ValueError(f"Incomplete cohort {cohort}")
        for path in paths:
            with gzip.open(path) as stream:
                game = json.load(stream)
            points = game["points"]
            card = points[0]["card"]
            if card["id"] in releases or not game["complete"] or points[-1]["reason"] != "arm_fault":
                raise ValueError(f"Repeated release or unfinished streak in {path}")
            releases.add(card["id"])
            earned = 0
            for point in points:
                served = [v for v in point["placements"]["delivered"] if v["near_bounce"] is not None]
                if point["opening_count"] != earned or point["offers"] != len(served):
                    raise ValueError(f"Invalid carried score or offer count in {path}")
                earned += sum(bool(v["near_landed"]) for v in served)
                if point["closing_count"] != earned:
                    raise ValueError(f"Invalid closing ledger in {path}")
            if earned != game["returns"] or served[-1]["near_landed"]:
                raise ValueError(f"Invalid terminal outcome in {path}")
            starts.append(dict(cohort=cohort, id=card["id"], width=card["exposure"],
                               returns=earned, touched=served[-1]["near_contact"] is not None,
                               terminal=points[-1]["terminal"]["reason"]))
    return starts


def summarize(starts):
    lengths = [s["returns"] for s in starts]
    return dict(starts=len(starts), returns=sum(lengths), median=median(lengths), best=max(lengths),
                reaching={k: sum(r >= k for r in lengths) for k in (1, 5, 10, 15, 20, 30, 100)},
                touched_terminal=sum(s["touched"] for s in starts),
                terminal=Counter(s["terminal"] for s in starts))


if __name__ == "__main__":
    starts = recount()
    groups = {w: summarize([s for s in starts if s["width"] == w]) for w in sorted({s["width"] for s in starts})}
    result = dict(combined=summarize(starts), by_assigned_width=groups, ledgers=starts)
    dest = ARTIFACTS / "tt519_fresh_replication" / "retained-consistency.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
