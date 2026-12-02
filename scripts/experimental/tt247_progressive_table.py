"""Build exposure to a larger table starting from where bounded practice earned returns."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt240_new_stream_retention as unused
from . import tt243_full_table as game
from . import tt245_bounded_transfer as bridge
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card, opening_candidates

short = bridge.short
ROOT = Path("artifacts/tt247_progressive_table")
PLAN = ROOT / "protocol.json"
PRACTICE = ROOT / "live.json.gz"
INITIAL = 0.0
BLOCK = 4
FULL = np.asarray(game.full.BOUNDS[:2])


def support():
    rows = _read(short.LIVE)["rows"]
    paid = [bridge.landing(d) for r in rows for d in bridge.deliveries(r) if d["near_landed"]]
    return np.quantile(np.asarray(paid), [.05, .95], axis=0).T


def progress(rows):
    """Expand only at a completed practice block and only on earned outcomes."""
    width = INITIAL
    decisions = []
    for i in range(0, len(rows) - BLOCK + 1, BLOCK):
        block = rows[i : i + BLOCK]
        offered = sum(len(bridge.deliveries(r)) for r in block)
        own = sum(r["score"]["learner"] for r in block)
        next_width = min(1.0, width + .25) if offered >= 8 and own >= .70 * offered else width
        decisions.append(dict(first=i + 1, last=i + BLOCK, arm=own, offered=offered,
                              width_during=width, next_width=next_width))
        width = next_width
    return width, decisions


def transform(target, bounds, width):
    draw = np.asarray(target).copy()
    q = (draw[:2] - FULL[:, 0]) / (FULL[:, 1] - FULL[:, 0])
    box = (1.0 - width) * bounds + width * FULL
    draw[:2] = box[:, 0] + q * (box[:, 1] - box[:, 0])
    return draw


def seal(feeds):
    old = _read(unused.PLAN)
    blocked = set(old["excluded"]) | {c["id"] for c in old["assessment"]}
    allshots = short.mpc.measured_launches(feeds)

    def key(j):
        return tuple(v for k, v in sorted(allshots[j].items()) if k != "id")

    seen = {key(j) for j in blocked}
    eligible = []
    for row in sorted(opening_candidates(allshots), key=lambda s: s["id"]):
        j = row["id"]
        if key(j) not in seen:
            eligible.append(j)
            seen.add(key(j))
    rng = np.random.default_rng(247120217)
    exam = []
    for i, j in enumerate(rng.choice(eligible, 24, replace=False)):
        exam.append(dict(card(int(j), "full", i, int(rng.integers(1, 2**30))),
                         reply_seed=int(rng.integers(1, 2**30)), profile="reach", opening="random"))
    cards = _read(bridge.PLAN)["practice"]
    plan = dict(
        practice=cards, assessment=exam, feeds=_hash(feeds), old_course=_hash(bridge.PLAN),
        bounded_source=_hash(short.LIVE), half_table=FULL.tolist(), starting_box=support().tolist(),
        opponent=_hash(Path(game.full.__file__)), eligible_measurements=len(eligible),
        design="Use the same starting bank, twelve measured releases, goal quantiles, opponent physics, pace/brush variation, active learner and full physical point rules as the TT245 direct broad course. Change only practice landing coordinates. Start from the 5th–95th percentile box of actual paid landings in the previous bounded course. Each four games, increase the interpolation fraction toward the full playing surface by 0.25 if at least eight real returns were offered and at least 70 percent paid. Keep all failures, draws and unplayed later balls. Equal number of starts is not equal paid practice dose. The teacher shapes goals; the actor never receives those coordinates, the bounds, stage, or counters.",
        test="Freeze the base, direct broad, and curriculum banks on 24 entirely new measured releases and fresh unfiltered full-table opponent streams. Assess every scheduled game even if earlier ones score zero; count opportunities in each of twelve equal-area cells, paid fraction inside/outside the previous 32-game hull, opening/shared-incoming flips, and whole-point medians/five/fifteen. This is a first independent new-release panel, not two-panel consistency proof. If the centered arm cannot reach a shot, it stays in the denominator."
    )
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Transfer assignments changed")
    _write(PLAN, plan)


def train(feeds):
    plan = _read(PLAN)
    if _hash(feeds) != plan["feeds"] or _hash(short.LIVE) != plan["bounded_source"] or _hash(Path(game.full.__file__)) != plan["opponent"]:
        raise ValueError("Changed practice assignment")
    rows = _read(PRACTICE)["rows"] if PRACTICE.exists() else []
    saved = [dict(r) for r in rows]
    for i, row in enumerate(saved):
        w, _ = progress(saved[:i])
        if row["tt247_width"] != w:
            raise ValueError("Curriculum checkpoint lost chronology")
    bounds = np.asarray(plan["starting_box"])
    original = game.full.draw
    standard_play = short.mpc.play
    used_width, _ = progress(rows)
    row_width = used_width

    def sampled(c, leg):
        # Keep the just-finished game's width for the post-game request audit.
        return transform(original(c, leg), bounds, row_width)

    def play(*args, **kwargs):
        nonlocal row_width, used_width
        row_width = used_width
        r = standard_play(*args, **kwargs)
        r["tt247_width"] = row_width
        rows.append(r)
        used_width, _ = progress(rows)
        return r

    a = argparse.Namespace(n=len(plan["practice"]), mode="live", deck="practice", cap=240, feeds=feeds, resume=PRACTICE.exists())
    with (patch.object(game.full, "draw", sampled), patch.object(game.full, "PROFILE", "tt247-bounded-practice"),
          patch.object(short.mpc, "play", play)):
        game.evaluate(a, short.LIVE, PLAN, PRACTICE)
    _write(ROOT / "practice-summary.json", dict(blocks=progress(rows)[1], score=bridge.metrics(rows, bridge.footprint()[0])))


def examine(which, feeds):
    plan = _read(PLAN)
    if _hash(Path(game.full.__file__)) != plan["opponent"] or _hash(feeds) != plan["feeds"]:
        raise ValueError("Changed examination model or feed bytes")
    src = {"prior": short.LIVE, "direct": bridge.ROOT / "active.json.gz", "course": PRACTICE}[which]
    d = _read(src)
    if which != "prior" and (len(d["rows"]) != 12 or d["cards"] != plan["practice"]):
        raise ValueError("Need both real practice cohorts to finish before their own exam")
    out = ROOT / (which + ".json.gz")
    a = argparse.Namespace(n=len(plan["assessment"]), mode="frozen", deck="assessment", cap=240, feeds=feeds, resume=out.exists())
    game.evaluate(a, src, PLAN, out)


def report():
    p = _read(PLAN)
    hull, _ = bridge.footprint()
    groups = {}
    for which, src in (("prior", short.LIVE), ("course", PRACTICE), ("direct", bridge.ROOT / "active.json.gz")):
        d = _read(ROOT / (which + ".json.gz"))
        expected = _read(src)["rows"][-1]["memory"]["after"]
        if d["carry_sha256"] != _hash(src) or len(d["rows"]) != len(p["assessment"]) or d["cards"] != p["assessment"]:
            raise ValueError("Incomplete or wrong course")
        for r in d["rows"]:
            if r["memory"]["before"] != expected or r["memory"]["after"] != expected:
                raise ValueError("Exam bank changed")
        groups[which] = d["rows"]
    _write(ROOT / "results.json", dict(
        groups={k: bridge.metrics(v, hull) for k, v in groups.items()},
        improvement=bridge.compare(groups["prior"], groups["course"], hull),
        curriculum_vs_direct=bridge.compare(groups["direct"], groups["course"], hull),
        direct_improvement=bridge.compare(groups["prior"], groups["direct"], hull),
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "practice", "prior", "direct", "course", "report"))
    p.add_argument("--feeds", type=Path, default=game.FEEDS)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "practice":
        train(a.feeds)
    elif a.stage == "report":
        report()
    else:
        examine(a.stage, a.feeds)
