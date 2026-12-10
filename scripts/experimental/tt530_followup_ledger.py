"""Extend the same physical opponent ledger using whole, prospectively assigned stock cohorts."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import tt530_opponent_ledger as original
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

A = original.A
FILES = {
    "TT532": ("tt532_protected_selector/fresh-*-stock.json.gz", 24),
    "TT534": ("tt534_camera_selector/independent/streak-*-stock.json.gz", 24),
    "TT537": ("tt537_dense_streaks/streak-*-stock.json.gz", 24),
    "TT549": ("tt549_signed_onset/fresh-*-stock.json.gz", 6),
    "TT553": ("tt553_relative_practice/fresh-*-stock.json.gz", 6),
}
OUT = A/"tt530_role_crossover"/"opponent-followup.json"


def report():
    previous = _read(A/"tt530_role_crossover"/"opponent-ledger.json")
    source_groups = original.SOURCES | FILES
    all_rows = []
    files = {}
    fingerprints = set()
    for group, (pattern, size) in source_groups.items():
        rows = []
        for f in sorted(A.glob(pattern)):
            obj = _read(f)
            files[str(f)] = _hash(f)
            if group in original.SOURCES and previous["sources"][str(f)] != files[str(f)]:
                raise ValueError("Changed original physical source")
            for game in obj.get("rows", [obj]):
                r = original.check_streak(game)
                shot = game["points"][0]["shot"]
                fp = digest_json({k:v for k,v in shot.items() if k != "id"})
                if fp in fingerprints:
                    raise ValueError("Duplicate starting physical release")
                fingerprints.add(fp)
                rows.append(dict(group=group, **r))
        if len(rows) != size:
            raise ValueError(f"Incomplete {group} cohort")
        all_rows.extend(rows)
    if len({r["id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated release ID")
    rng = np.random.default_rng(53012011)
    groups = defaultdict(list)
    for r in all_rows:
        groups[r["group"],r["width"]].append((r["answered"],r["legal"]))
    boot = np.zeros((20000, 2),dtype=int)
    for pairs in groups.values():
        z = np.asarray(pairs)
        sampled = rng.integers(len(z), size=(len(boot), len(z)))
        boot += z[sampled].sum(axis=1)
    table = {}
    for width in ("compact","lateral","all"):
        sample = [r for r in all_rows if width == "all" or width == r["width"]]
        n = sum(r["legal"] for r in sample)
        yes = sum(r["answered"] for r in sample)
        scores = [r["legal"] for r in sample]
        table[width] = dict(streaks=len(sample),legal=n,answered=yes,missed=n-yes,
                            answer_rate=yes/n,shot_wilson95=original.wilson(yes,n),
                            legal_fraction_of_playable=n/(n+len(sample)),median=float(np.median(scores)),
                            zero=scores.count(0),reached_10=sum(x>=10 for x in scores),
                            reached_30=sum(x>=30 for x in scores),best=max(scores))
    table["all"]["stratified_streak_bootstrap95"] = np.quantile(boot[:,0]/boot[:,1], [.025,.975]).tolist()
    rival = original.study.prior.T.C.NEAR.local.partner
    if _hash(Path(rival.__file__)) != previous["opponent_source_sha256"]:
        raise ValueError("Reactive physical opponent changed")
    _write(OUT,dict(opponent=rival.__name__,opponent_sha256=previous["opponent_source_sha256"],
        sources=files,rows=all_rows,stats=table,design="All original 116 plus all prospectively assigned unchanged stock entrants in TT532, independent TT534, TT537, TT549 and TT553. TT489 retention, repeats, teaching points, outcome-selected replays and candidate policies excluded. Every native physical point and draw rechecked. Distinct starting release IDs and measured shot fingerprints. Cluster bootstrap samples whole streaks within cohort and assigned width. Return frequencies are conditional on the unchanged near policy."))
    print(table)


if __name__=="__main__":
    report()
