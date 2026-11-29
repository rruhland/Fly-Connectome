"""Change the opponent's aim on each of two previously rescued physical launches."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt192_fast_credit as probe
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt195_redrawn_openings")
PLAN = ROOT / "protocol.json"
TAPES = ROOT / "first-replies.json.gz"


def seal():
    prior = _read(probe.PLAN)
    rng = np.random.default_rng(195291126)
    cards = []
    for i in range(12):
        for original in prior["cases"]:
            release = original["id"]
            seed, reply = map(int, rng.integers(1, 2**30, size=2))
            card = dict(probe.ordinary_card(release, "full", len(cards), seed),
                        profile="reach", opening="random", reply_seed=reply)
            cards.append(card)
    plan = dict(
        cards=cards, lesson_source=_hash(probe.METHOD), feeds=_hash(probe.FEEDS),
        before=_hash(probe.weights(probe.SOURCES["before"])),
        after=_hash(probe.weights(probe.SOURCES["after"])),
        rule=(
            "Use the two release recordings whose original openings were rescued after 48 games. "
            "Assign twelve fresh independent full-range physical opponent placements per recording. "
            "Include every draw and every miss. Freeze both banks while the actual arm attempts "
            "the first received ball and the ordinary far paddle tries to answer. On 10848 also "
            "test the previously identified short lesson, the matched long lesson and eviction "
            "alone. Compare only achievements on the same actual incoming flight. Acquisition "
            "of a new legal return also requires a real opponent answer. The release selection "
            "is retrospective but no new shot is selected by outcome, lane or difficulty. "
            "This exam measures first-return generalization; its capped drills cannot be records."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Assigned aims changed")
    _write(PLAN, plan)


def run():
    plan = _read(PLAN)
    if _hash(probe.FEEDS) != plan["feeds"] or _hash(probe.METHOD) != plan["lesson_source"]:
        raise ValueError("Changed practice ancestry or launch source")
    variants = {}
    for name in ("before", "after"):
        path = probe.SOURCES[name]
        if _hash(probe.weights(path)) != plan[name]:
            raise ValueError("Changed frozen memory")
        with np.load(probe.weights(path)) as f:
            variants[name] = (probe.load_rows(path), int(f["serial"]))
    single = next(x for x in _read(probe.METHOD)["methods"] if x["eligible"])
    for name in ("short", "long", "evict"):
        variants[name] = probe.variant(single, name)
    d = _read(TAPES) if TAPES.exists() else dict(plan=_hash(PLAN), rows=[])
    if d["plan"] != _hash(PLAN) or [r["card"] for r in d["rows"]] != plan["cards"][:len(d["rows"])]:
        raise ValueError("Changed or interrupted paired draws")
    launch = probe.mpc.measured_launches(probe.FEEDS)
    ready = _read(probe.mpc.BANK.with_suffix(".json"))["ready"]
    with probe.enabled(), probe.mpc.centered(ready):
        court = probe.Court(plan["cards"])
        try:
            for c in plan["cards"][len(d["rows"]):]:
                names = list(variants) if c["id"] == single["id"] else ["before", "after"]
                arms = {k: court.play(c, launch[c["id"]], *variants[k])["native"] for k in names}
                # It is possible for a true physical opening to end before an offered ball.
                # Check exactly the available native first far strike and the near bounce.
                def incoming(r):
                    items = r["placements"]["delivered"]
                    return (items[0].get("far_contact"), items[0].get("near_bounce")) if items else (None, None)
                if len({digest_json(incoming(r)) for r in arms.values()}) != 1:
                    raise ValueError("Playing arms did not receive identical redrawn opening")
                d["rows"].append(dict(card=c, arms=arms))
                _write(TAPES, d)
                print(len(d["rows"]), c["id"], {k:probe.offer(r) for k,r in arms.items()}, flush=True)
        finally:
            court.close()


def report():
    plan, d = _read(PLAN), _read(TAPES)
    if d["plan"] != _hash(PLAN) or [x["card"] for x in d["rows"]] != plan["cards"]:
        raise ValueError("Incomplete first-reply assessment")
    groups = {}
    for release in sorted({c["id"] for c in plan["cards"]}):
        rows = [x["arms"] for x in d["rows"] if x["card"]["id"] == release]
        counts = {k: Counter() for k in rows[0]}
        paired = {}
        for arms in rows:
            for name, row in arms.items():
                paid, answered = probe.offer(row)
                counts[name].update(dict(own=int(paid), answered=int(answered), games=1))
            for a,b in [("before","after"),("evict","short"),("long","short")]:
                if a not in arms:
                    continue
                old, new = [probe.offer(arms[k]) for k in (a,b)]
                key = f"{a}_to_{b}"
                result = paired.setdefault(key, Counter())
                result.update(dict(newly_paid_answered=int(not old[0] and all(new)),
                                   lost_paid=int(old[0] and not new[0]),
                                   both_paid=int(old[0] and new[0]),
                                   neither_paid=int(not old[0] and not new[0])))
        first = [arms["before"]["placements"]["delivered"] for arms in rows]
        offered = sum(bool(items and items[0].get("near_bounce")) for items in first)
        groups[release] = dict(
            counts=counts, paired=paired, physically_offered=offered,
            changed_issued_tape_vs_before={
                k:sum(arms[k]["actions"] != arms["before"]["actions"] for arms in rows)
                for k in rows[0] if k != "before"
            },
        )
    _write(ROOT / "results.json", dict(tapes=_hash(TAPES), groups=groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    a = p.parse_args()
    {"seal":seal, "run":run, "report":report}[a.stage]()
