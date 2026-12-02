"""Test a fixed SO-101 on natural points drawn from the physically feasible shot options."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt257_bound_games as core, tt262_reachable_sectors as frontier
from . import tt263_reactive_opponent as opponent
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt264_reactive_games")
PLAN = ROOT / "protocol.json"


def seal():
    ROOT.mkdir(exist_ok=True, parents=True)
    seen = {c["id"] for c in _read(frontier.PLAN)["assessment"]}
    commissioning = _read(frontier.far.PROTOCOL)
    seen.update(c["id"] for d in ("fresh", "old") for c in commissioning[d])
    pool = [c for c in _read(core.PLAN)["assessment"] if c["id"] not in seen]
    rng = np.random.default_rng(26420261202)
    cards = [dict(c, index=j, seed=int(rng.integers(1, 2**30)), reply_seed=int(rng.integers(1, 2**30)))
             for j,c in enumerate(rng.permutation(pool)[:12])]
    if len(cards) < 10:
        raise ValueError("Too few disjoint releases")
    plan = dict(assessment=cards, initial=_hash(core.SOURCE), opponent=_hash(Path(opponent.__file__)),
                atlas=_hash(opponent.ATLAS), routes=_hash(opponent.ROUTES),
                parent=_hash(core.PLAN), feeds=_hash(core.game.FEEDS),
                question="Transfer from consecutive online core play into a physical opponent who can choose "
                         "a different reachable sector before impact when its first option is infeasible. "
                         "Use all assigned full games, no resampling on faults; same independent new opening "
                         "and subsequent proposal streams for frozen copies of inner entrance and exit. "
                         "Report actual delivered and returned areas and pre-impact alternatives. "
                         "This small exam is release-disjoint from TT262 and the near policy's inner practice "
                         "but uses releases previously examined on a different target law.")
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Assignment changed")
    _write(PLAN, plan)


def play(role):
    p = _read(PLAN)
    if p["opponent"] != _hash(Path(opponent.__file__)) or p["atlas"] != _hash(opponent.ATLAS) or p["routes"] != _hash(opponent.ROUTES):
        raise ValueError("Changed shot law")
    source = core.SOURCE if role == "entry" else core.GAMES / "practice.json.gz"
    if role != "entry" and len(_read(source)["rows"]) != len(_read(core.PLAN)["practice"]):
        raise ValueError("Complete all assigned inner practice first")
    dest = ROOT / f"{role}.json.gz"
    args = argparse.Namespace(n=len(p["assessment"]), mode="frozen", deck="assessment", feeds=core.game.FEEDS,
                              cap=240, resume=dest.exists())
    with patch.object(core.game, "full", opponent):
        core.game.evaluate(args, source, PLAN, dest)


def metrics(d):
    zones = defaultdict(Counter)
    scores = []
    chosen_counts = Counter()
    for card, row in zip(d["cards"], d["rows"]):
        scores.append(row["score"]["learner"])
        for r in row["placements"]["requested"]:
            assert r["portfolio"] == opponent.portfolio(card, r["leg"])
            zones[r["sector"]]["first_requested"] += 1
            if r["selected_index"] is not None:
                chosen_counts[r["selected_index"]] += 1
                zones[r["selected_sector"]]["selected"] += 1
        for offer in row["placements"]["delivered"]:
            zone = zones[offer["selected_sector"] or "unplanned"]
            zone["offered"] += 1
            zone["touch"] += bool(offer["near_contact"])
            zone["paid"] += bool(offer["near_landed"])
    return dict(scores=scores, sectors=dict(zones), selected_by_rank=dict(chosen_counts))


def report():
    plan = _read(PLAN)
    result = {}
    for role in ("entry","carried"):
        d=_read(ROOT/f"{role}.json.gz")
        if d["cards"] != plan["assessment"] or len(d["rows"]) != len(d["cards"]):
            raise ValueError("Incomplete panel")
        result[role]=metrics(d)
    before = _read(ROOT / "entry.json.gz")["rows"]
    after = _read(ROOT / "carried.json.gz")["rows"]
    changes = defaultdict(Counter)
    for a, b in zip(before, after, strict=True):
        exact = {core.previous.bridge.fingerprint(o): o for o in a["placements"]["delivered"]}
        for offer in b["placements"]["delivered"]:
            first = exact.get(core.previous.bridge.fingerprint(offer))
            if first is not None:
                pair = f"{int(bool(first['near_landed']))}_to_{int(bool(offer['near_landed']))}"
                changes[offer["selected_sector"]][pair] += 1
    result["comparison"] = dict(unchanged_incoming_by_sector=dict(changes), paired=core.paired_delta(
        [b["score"]["learner"]-a["score"]["learner"] for a,b in zip(before,after,strict=True)]))
    _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","entry","carried","report"))
    stage=parser.parse_args().stage
    if stage=="seal": seal()
    elif stage=="report": report()
    else: play(stage)
