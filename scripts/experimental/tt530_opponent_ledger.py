"""Audit the actual rival's answer rate on disjoint cohorts of the same retained near arm."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import tt462_streak_witness as witness
from . import tt527_shadow_replication as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt507_physical_coverage import wilson

A = Path("artifacts")
SOURCES = {
    "TT503": ("tt503_factored_servo/streak-*-phased.json.gz", 24),
    "TT507": ("tt507_paid_phase_course/transfer/new-*-original.json.gz", 16),
    "TT519": ("tt519_fresh_replication/streak-*-incumbent.json.gz", 24),
    "TT521": ("tt521_shadow_reference/full-streaks/streak-*-stock.json.gz", 16),
    "TT526": ("tt526_online_return/held-stock.json.gz", 12),
    "TT527": ("tt527_shadow_replication/streak-*-stock.json.gz", 24),
}


def check_streak(game):
    earned = answers = 0
    first = game["points"][0]["card"]
    for point in game["points"]:
        witness.verify_draws(point["card"], point["placements"])
        award = [e for e in point["events"] if e["kind"] == "legal_return"]
        if not all(e["side"] == (1 if j % 2 == 0 else -1) for j, e in enumerate(award)):
            raise ValueError("Unexpected physical reward sequence")
        legal, reply = len(award[2::2]), len(award[3::2])
        if sum(bool(v["near_landed"]) for v in point["placements"]["delivered"]) != legal:
            raise ValueError("Counted a legal award without a real landing")
        if (point["opening_count"], point["closing_count"]) != (earned, earned + legal):
            raise ValueError("Improper carry")
        earned += legal
        answers += reply
    if not game["complete"] or game["returns"] != earned or game["points"][-1]["reason"] != "arm_fault":
        raise ValueError("Incomplete streak")
    return dict(id=first["id"], width=first["exposure"], legal=earned, answered=answers)


def main():
    rows, files = [], {}
    for cohort, (pattern, n) in SOURCES.items():
        group = []
        for f in sorted(A.glob(pattern)):
            obj = _read(f)
            files[str(f)] = _hash(f)
            for game in obj.get("rows", [obj]):
                group.append(dict(cohort=cohort, **check_streak(game)))
        if len(group) != n:
            raise ValueError("Incomplete cohort " + cohort)
        rows.extend(group)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate initial releases")
    rng = np.random.default_rng(530478)
    baskets = defaultdict(list)
    for r in rows:
        baskets[r["cohort"],r["width"]].append((r["answered"],r["legal"]))
    joint = np.zeros((20000,2),dtype=int)
    for group in baskets.values():
        observations = np.array(group)
        idx = rng.integers(len(group),size=(len(joint),len(group)))
        joint += observations[idx].sum(axis=1)
    stats = {}
    for width in ("all","compact","lateral"):
        subset = [r for r in rows if width == "all" or r["width"] == width]
        yes, n = sum(r["answered"] for r in subset),sum(r["legal"] for r in subset)
        stats[width] = dict(streaks=len(subset), answered=yes, legal=n, missed=n-yes, rate=yes/n,
                            shot_wilson95=wilson(yes,n))
    stats["all"]["stratified_streak_bootstrap95"] = np.quantile(joint[:,0]/joint[:,1], [.025,.975]).tolist()
    module = study.prior.T.C.NEAR.local.partner
    _write(A/"tt530_role_crossover"/"opponent-ledger.json",dict(rows=rows, stats=stats, sources=files,
          opponent=module.__name__, opponent_source_sha256=_hash(Path(module.__file__)),
          coverage="Checks requested placements and physical contacts, native legal awards, carry and unique initial releases on the 116 held TT503 streaks. Bootstrap resamples whole streaks within study and assigned width. Older held tapes are scored conditionally on the same direct near policy."))
    print(stats)


if __name__ == "__main__":
    main()
