"""Play the positive-reach stock-arm opponent and keep all assigned natural points."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt247_progressive_table as previous, tt253_native_bounce as native
from .tt4_transfer_trial import _read, _write, _hash
from .tt111_course_report import paired_delta

game = previous.game
stock = previous.short
ROOT = Path("artifacts/tt257_bound_games")
PLAN = ROOT / "protocol.json"
GAMES = ROOT / "qualified"
SOURCE = stock.LIVE
CALIBRATION = Path("artifacts/tt235_public_early_rallies/full-games.json.gz")
ROLES = ("initial", "practice", "after")


def seal():
    ROOT.mkdir(exist_ok=True, parents=True)
    xy = _read(previous.PLAN)
    pilot, held = xy["practice"], xy["assessment"]
    used = {pair["card"]["id"] for pair in _read(CALIBRATION)["pairs"]}
    held_ids = {c["id"] for c in held}
    if held_ids & (used | {c["id"] for c in pilot}) or len(held_ids) != len(held):
        raise ValueError("Calibration or practice overlaps held releases")
    plan = dict(practice=pilot, assessment=held, source=_hash(SOURCE), bank=_hash(stock.weights(SOURCE)),
                feeds=_hash(game.FEEDS), origin=_hash(previous.PLAN), calibration=_hash(CALIBRATION),
                comparison="First apply the trained stock bank on twelve assigned complete TT256 points under "
                           "on-policy online learning. Compare frozen entrance and exit on 24 release-disjoint "
                           "complete games. These streams have previously been examined on other opponents. "
                           "The opponent may use physics for its own delivery and spatial qualification. The arm "
                           "receives regular sensors only. Count every zero, opening fault, out-of-support offer "
                           "and later miss. Report actual scored arm replies; maximum alone does not establish consistency. "
                           "Require 80% of assigned games at five, median at least fifteen on two held panels for "
                           "the typical-game milestone; a 100-return verified game is a separate requirement.")
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Existing assignment differs")
    _write(PLAN, plan)


def play(role, n=None):
    from . import tt256_reachable_opponent as opponent
    p = _read(PLAN)
    if p["source"] != _hash(SOURCE) or p["bank"] != _hash(stock.weights(SOURCE)) or p["feeds"] != _hash(game.FEEDS):
        raise ValueError("Input provenance changed")
    GAMES.mkdir(exist_ok=True)
    training = role == "practice"
    source = GAMES / "practice.json.gz" if role == "after" else SOURCE
    deck = "practice" if training else "assessment"
    if role == "after" and len(_read(source)["rows"]) != len(p["practice"]):
        raise ValueError("Need complete trained bank")
    out = GAMES / f"{role}.json.gz"
    args = argparse.Namespace(n=n or len(p[deck]), mode="live" if training else "frozen",
                              deck=deck, cap=240, feeds=game.FEEDS, resume=out.exists())
    # TT243's generic instrument audits exactly one native launch, draws after each
    # reception, independent scoring, natural ends and no skipped control ticks.
    original = game.validate_row
    opponent_version = dict(profile=opponent.PROFILE, implementation=_hash(Path(opponent.__file__)),
                            atlas=_hash(opponent.ATLAS))
    if out.exists() and any(r.get("reach_version") != opponent_version for r in _read(out)["rows"]):
        raise ValueError("Cannot resume across changes to the opponent or support atlas")

    def checked(arena, number, card, row, profile, cap):
        original(arena, number, card, row, profile, cap)
        row["reach_opponent"] = opponent.PROFILE
        row["reach_version"] = opponent_version

    with native.enabled(), patch.object(game, "full", opponent), patch.object(game, "validate_row", checked):
        game.evaluate(args, source, PLAN, out)


def measured_receives(rows):
    """Score every opponent delivery by its requested lane and the actual incoming ball."""
    bins = defaultdict(list)
    shots, missing = [], 0
    for row in rows:
        for offer in row["placements"]["delivered"]:
            x, _, z, _ = offer["target"]
            ix = int(np.searchsorted([-.10, .10], x))
            iz = int(z >= 1.065)
            bins[f"x{ix}-z{iz}"].append((row["shot"]["id"], bool(offer["near_landed"])))
            line = offer["receive_line"]
            if line:
                shots.append([line["xyz"][0], line["xyz"][2], *line["velocity"]])
            else:
                missing += 1
    return dict(
        requested_zones={key: dict(offers=len(offers), returns=sum(won for _, won in offers),
                                   launches=len({j for j, _ in offers}))
                         for key, offers in sorted(bins.items())},
        measured_at_y_m=-1.1, observed=len(shots), missing=missing,
        quantiles=[0., .1, .5, .9, 1.], fields=["x", "z", "vx", "vy", "vz"],
        values=np.quantile(shots, [0., .1, .5, .9, 1.], axis=0).tolist() if shots else [],
    )


def report():
    from . import tt256_reachable_opponent as opponent
    p = _read(PLAN)
    cohorts = {}
    scores = {}
    for role in ROLES:
        doc = _read(GAMES / f"{role}.json.gz")
        deck = "practice" if role == "practice" else "assessment"
        src = GAMES / "practice.json.gz" if role == "after" else SOURCE
        if doc["cards"] != p[deck] or len(doc["rows"]) != len(p[deck]) or doc["carry_sha256"] != _hash(src):
            raise ValueError("Incomplete course or wrong ancestry")
        last = _read(src)["rows"][-1]["memory"]["after"]
        for row in doc["rows"]:
            if row["reach_opponent"] != opponent.PROFILE or row["memory"]["before"] != last:
                raise ValueError("Opponent or bank mismatch")
            last = row["memory"]["after"]
            if deck == "assessment" and last != row["memory"]["before"]:
                raise ValueError("Unintended evaluation update")
        cohorts[role] = previous.bridge.metrics(doc["rows"], previous.bridge.footprint()[0])
        cohorts[role]["reachable_shots"] = measured_receives(doc["rows"])
        scores[role] = [r["score"]["learner"] for r in doc["rows"]]
    _write(ROOT / "results.json", dict(cohorts=cohorts, scores=scores, paired=paired_delta(
        [b-a for a,b in zip(scores["initial"], scores["after"], strict=True)])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "report", *ROLES))
    parser.add_argument("--n", type=int, help="Stop at this assigned game boundary")
    args = parser.parse_args()
    if args.stage == "seal":
        seal()
    elif args.stage == "report":
        report()
    else:
        play(args.stage, args.n)
