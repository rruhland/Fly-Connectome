"""Test the unmodified, physically qualified motor-continuation readout on held points."""

import argparse
from pathlib import Path

from . import tt243_full_table as game
from . import tt245_bounded_transfer as transfer
from . import tt247_progressive_table as course
from . import tt248_rebound_lease as learned_motion
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt250_retained_motion")
BASELINES = {"full": course.ROOT / "prior.json.gz", "reach": game.ROOT / "reach.json.gz"}


def seal():
    lesson = _read(learned_motion.ROOT / "held-tail.json.gz")
    if len(lesson["rows"]) != 2:
        raise ValueError("Physical source comparison incomplete")
    evidence = {c["id"] for c in lesson["cards"]}
    for name, source in BASELINES.items():
        d = _read(source)
        if d["carry_sha256"] != _hash(game.SOURCE) or len(d["rows"]) != len(d["cards"]):
            raise ValueError("Incomplete or different original actor")
        cards = d["cards"]
        if name == "full" and evidence.intersection(c["id"] for c in cards):
            raise ValueError("Reused full-table discovery launch")
        p = dict(
            assessment=cards, profile=name, stock=_hash(source), carry=_hash(game.SOURCE),
            readout=_hash(Path(learned_motion.__file__)), lesson=_hash(learned_motion.ROOT / "held-tail.json.gz"),
            rule="Test fixed TT248 public continuation unmodified, with the same TT211 post-32 frozen motor weights and full 240-alternation cap. The full panel contains 24 held TT247 measured launches and draws absent from TT248. The separate 12 original TT37 controls use the earlier TT243 narrow exam, including the two source release recordings but with the historical bounded opponent. Report issued command changes, protected routine losses, matching arrival conversions and complete game counts for each panel. A newly timed replay of an already planned movement is a controller intervention. These frozen tests alone do not demonstrate online learning."
        )
        path = ROOT / (name + "-protocol.json")
        if path.exists() and _read(path) != p:
            raise ValueError("Preassigned test changed")
        _write(path, p)


def run(name, feeds):
    plan = ROOT / (name + "-protocol.json")
    p = _read(plan)
    if _hash(BASELINES[name]) != p["stock"] or _hash(Path(learned_motion.__file__)) != p["readout"]:
        raise ValueError("Trial specification changed")
    dest = ROOT / (name + ".json.gz")
    a = argparse.Namespace(n=len(p["assessment"]), mode="frozen", deck="assessment", cap=game.CAP,
                           feeds=feeds, resume=dest.exists())
    game.evaluate(a, game.SOURCE, plan, dest, name, learned_motion.LeaseContinuity)


def report():
    hull, _ = transfer.footprint()
    result = {}
    source_memory = _read(game.SOURCE)["rows"][-1]["memory"]["after"]
    for name, source in BASELINES.items():
        a, b = _read(source), _read(ROOT / (name + ".json.gz"))
        if b["cards"] != a["cards"] or len(b["rows"]) != len(a["rows"]):
            raise ValueError("Nonmatching trial")
        per_game = []
        for c, old, new in zip(b["cards"], a["rows"], b["rows"], strict=True):
            if set(new["memory"]) >= {"before", "after"} and (
                    new["memory"]["before"] != source_memory or new["memory"]["after"] != source_memory):
                raise ValueError("Different frozen memory")
            old_u, new_u = old["actions"], new["actions"]
            changed = next((i for i, (x, y) in enumerate(zip(old_u, new_u)) if x != y), None)
            if changed is None and digest_json(old["events"]) != digest_json(new["events"]):
                raise ValueError("Diverging physics without a changed issued command")
            per_game.append(dict(id=c["id"], old=old["score"]["learner"], new=new["score"]["learner"],
                                 first_changed=changed, renewed_ticks=new["planner"].get("renewed_prebounce_ticks", 0)))
        result[name] = dict(stock=transfer.metrics(a["rows"], hull), retained=transfer.metrics(b["rows"], hull),
                            paired=transfer.compare(a["rows"], b["rows"], hull), games=per_game)
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "full", "reach", "report"))
    p.add_argument("--feeds", type=Path, default=game.FEEDS)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a.stage, a.feeds)
