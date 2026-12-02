"""Measure the extent of retained practice on matched random intermediate-width games."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt247_progressive_table as curriculum, tt253_native_bounce as native
from .tt4_transfer_trial import _hash, _read, _write

game = curriculum.game
bridge = curriculum.bridge
ROOT = Path("artifacts/tt255_intermediate_transfer")
PLAN = ROOT / "protocol.json"
WIDTHS = {"familiar": 0.0, "expanded": 0.25}
BANKS = {"entry": curriculum.short.LIVE, "trained": curriculum.PRACTICE}


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    old = _read(curriculum.PLAN)
    plan = dict(
        assessment=old["assessment"], widths=WIDTHS, bounds=old["starting_box"],
        parent=_hash(curriculum.PLAN), feeds=_hash(game.FEEDS),
        banks={k: _hash(v) for k, v in BANKS.items()},
        arrays={k: _hash(curriculum.short.weights(v)) for k, v in BANKS.items()},
        question="On the same 24 release-disjoint streams as the completed full-table exam, where does the "
                 "short spatial curriculum improve held returns, even before full width? Test the same "
                 "starting landing bounds and the first expanded bounds actually practiced. Freeze entry and "
                 "final motor memories; each test width holds constant throughout points. No changes to "
                 "pace, spin, actions, physics or draws. These releases are held from training but previously "
                 "examined at full width. Count all games and every legal opening, and compare physically "
                 "identical incoming balls. Narrow requested bounds need not bound actual bounces."
    )
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Stored assignment differs")
    _write(PLAN, plan)


def play(band, role):
    import numpy as np
    plan = _read(PLAN)
    source = BANKS[role]
    if (plan["banks"][role] != _hash(source) or plan["arrays"][role] != _hash(curriculum.short.weights(source))
            or plan["feeds"] != _hash(game.FEEDS) or plan["parent"] != _hash(curriculum.PLAN)):
        raise ValueError("Inputs differ from assignment")
    original = game.full.draw
    bounds = np.array(plan["bounds"])

    def draw(card, leg):
        return curriculum.transform(original(card, leg), bounds, plan["widths"][band])

    path = ROOT / f"{band}-{role}.json.gz"
    args = argparse.Namespace(n=len(plan["assessment"]), mode="frozen", deck="assessment", cap=240,
                              feeds=game.FEEDS, resume=path.exists())
    with (native.enabled(), patch.object(game.full, "draw", draw),
          patch.object(game.full, "PROFILE", f"tt255-{band}")):
        game.evaluate(args, source, PLAN, path)


def report():
    plan = _read(PLAN)
    hull = bridge.footprint()[0]
    results = {}
    for band in WIDTHS:
        rows = {}
        for role, source in BANKS.items():
            doc = _read(ROOT / f"{band}-{role}.json.gz")
            state = _read(source)["rows"][-1]["memory"]["after"]
            if (doc["cards"] != plan["assessment"] or len(doc["rows"]) != len(doc["cards"])
                    or doc["carry_sha256"] != _hash(source)):
                raise ValueError("Incomplete allocation")
            for row in doc["rows"]:
                if row["memory"]["before"] != state or row["memory"]["after"] != state:
                    raise ValueError("Unexpected learning during frozen exam")
            rows[role] = doc["rows"]
        results[band] = dict(groups={k: bridge.metrics(v, hull) for k, v in rows.items()},
                             comparison=bridge.compare(rows["entry"], rows["trained"], hull))
    _write(ROOT / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "report", "play"))
    parser.add_argument("--band", choices=WIDTHS)
    parser.add_argument("--role", choices=BANKS)
    args = parser.parse_args()
    if args.stage == "seal":
        seal()
    elif args.stage == "report":
        report()
    elif args.band is None or args.role is None:
        parser.error("play needs --role and --band")
    else:
        play(args.band, args.role)
