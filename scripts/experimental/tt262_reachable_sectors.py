"""Test carried core learning on independently certified outer stock-arm sectors."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt257_bound_games as inner
from . import tt261_sector_refinement as far
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt262_reachable_sectors")
PLAN = ROOT / "protocol.json"
BANKS = {"entry": inner.SOURCE, "after_three": inner.ROOT / "first-completed" / "practice.json.gz"}


def seal():
    ROOT.mkdir(exist_ok=True, parents=True)
    commission = _read(far.PROTOCOL)
    excluded = {int(c["id"]) for k in ("old", "fresh") for c in commission[k]}
    pool = [c for c in _read(inner.PLAN)["assessment"] if c["id"] not in excluded]
    rng = np.random.default_rng(26220261202)
    sectors = list(far.base.SECTORS)*2
    rng.shuffle(sectors)
    cards = []
    for c, sector in zip(rng.permutation(pool)[:len(sectors)], sectors, strict=True):
        c = dict(c, index=len(cards), reply_seed=int(rng.integers(1, 2**30)))
        while True:
            c["seed"] = int(rng.integers(1, 2**30))
            if far.sector_for(c, 0) == sector:
                break
        cards.append(c)
    p = dict(assessment=cards, opening_sectors=sectors, banks={k:_hash(v) for k,v in BANKS.items()},
             arrays={k:_hash(inner.stock.weights(v)) for k,v in BANKS.items()},
             opponent=_hash(Path(far.__file__)), base=_hash(Path(far.base.__file__)),
             atlas=_hash(far.base.INNER), routes=_hash(far.base.ROUTES), feeds=_hash(inner.game.FEEDS),
             design="Compare frozen ordinary entry vs the actual state after the first three fixed-arm inner "
                    "practice games. Two new openers per sector. Assign solely from independent RNG sector, "
                    "never preview physics, payoff, or a planner result. All later replies use the ordinary "
                    "unfiltered 40/15/15/15/15 independent draw. Keep every far fault and arm miss. "
                    "These releases are held from the two policies' bounded practice and the TT261 stationary "
                    "comparison, but have been seen in a separate inner benchmark. This is a directional transfer pilot.")
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Assignment or inputs changed")
    _write(PLAN,p)


def play(role):
    p = _read(PLAN)
    if (_hash(Path(far.__file__)) != p["opponent"] or _hash(Path(far.base.__file__)) != p["base"]
            or _hash(far.base.ROUTES) != p["routes"] or _hash(far.base.INNER) != p["atlas"]
            or _hash(BANKS[role]) != p["banks"][role] or _hash(inner.stock.weights(BANKS[role])) != p["arrays"][role]):
        raise ValueError("Changed opponent or starting policy")
    out = ROOT / (role + ".json.gz")
    args = argparse.Namespace(n=len(p["assessment"]), mode="frozen", deck="assessment", cap=240,
                              feeds=inner.game.FEEDS, resume=out.exists())
    with patch.object(inner.game, "full", far):
        inner.game.evaluate(args, BANKS[role], PLAN, out)


def report():
    p = _read(PLAN)
    out = {}
    for role, bank in BANKS.items():
        d = _read(ROOT / (role+".json.gz"))
        if d["cards"] != p["assessment"] or len(d["rows"]) != len(d["cards"]):
            raise ValueError("Incomplete assignment")
        state = _read(bank)["rows"][-1]["memory"]["after"]
        sectors = defaultdict(lambda: dict(openings=0, requests=0, offers=0, touches=0, returned=0))
        for c,r in zip(d["cards"],d["rows"],strict=True):
            if r["memory"]["before"] != state or r["memory"]["after"] != state:
                raise ValueError("Evaluation bank changed")
            sectors[far.sector_for(c,0)]["openings"]+=1
            for req in r["placements"]["requested"]:
                sectors[far.sector_for(c,req["leg"])]["requests"]+=1
            for offer in r["placements"]["delivered"]:
                sector = sectors[far.sector_for(c,offer["leg"])]
                sector["offers"]+=1
                sector["touches"]+=bool(offer["near_contact"])
                sector["returned"]+=bool(offer["near_landed"])
        out[role]=dict(groups=dict(sectors), scores=[r["score"]["learner"] for r in d["rows"]])
    _write(ROOT / "results.json",out)


def verify():
    from . import tt258_receive_contract as referee
    from .tt31_ready import centered
    from .tt54_training_speedups import enabled
    from .tt19_view_full_game import digest_json

    evidence = {}
    for role in BANKS:
        path = ROOT / (role + ".json.gz")
        doc = _read(path)
        rows = []
        tally = Counter()
        with enabled(), centered(doc["ready"]), closing(far.arena()) as arena:
            for card, row in zip(doc["cards"], doc["rows"], strict=True):
                paths = referee.native_receives(arena, card, row)
                checks = []
                for offer, actual in zip(row["placements"]["delivered"], paths, strict=True):
                    j = offer["leg"]
                    req = row["placements"]["requested"][j]
                    sep = next(e for e in row["events"] if e["kind"] == "separation"
                               and e.get("collider") == "rival_racket"
                               and offer["far_contact"]["time"] <= e["time"] <= offer["near_bounce"]["time"])
                    native_path = actual.copy()
                    native_path[:, 0] -= sep["time"]
                    atlas = far.atlas()
                    receipt = atlas.screen(native_path, req["sector"], req["target"])
                    badge = "signed_patch" if receipt else ("stock_contact" if offer["near_contact"] else "unknown")
                    tally[badge] += 1
                    checks.append(dict(leg=j, sector=req["sector"], evidence=badge, paid=bool(offer["near_landed"])))
                rows.append(dict(id=card["id"], checks=checks, events=digest_json(row["events"])))
        evidence[role] = dict(tape_sha256=_hash(path), counts=dict(tally), rows=rows)
    _write(ROOT / "verified.json", evidence)


if __name__ == "__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("stage",choices=("seal","report","verify",*BANKS))
    stage=q.parse_args().stage
    if stage=="seal":
        seal()
    elif stage=="report":
        report()
    elif stage=="verify":
        verify()
    else:
        play(stage)
