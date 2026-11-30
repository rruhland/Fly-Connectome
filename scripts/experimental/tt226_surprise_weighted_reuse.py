"""Learn how surprising a motor outcome is relative to the arm's own recent success."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt198_reused_motion_credit as base, tt216_long_online_course as long
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import records, summarize
from .tt179_generalization_curve import coverage

ROOT = Path("artifacts/tt226_surprise_weighted_reuse")
PLAN = ROOT / "protocol.json"
START = long.ROOT / "live-72.json.gz"
LIVE = ROOT / "live.json.gz"
N = 24


class Uses(base.Uses):
    def select(self, candidates, key, limit):
        ids = [
            base.signature(motion) if online else None for motion, online in candidates
        ]
        histories = self.labeled_history()
        # Jeffreys smoothing avoids assuming a base rate before this body earns data.
        rate = (sum(paid for _, _, paid in histories) + 0.5) / (len(histories) + 1)
        scores = np.arange(len(ids), dtype=float)
        utility = {}
        for motion, query, paid in histories:
            if motion not in ids[2:]:
                continue
            distance = float(np.linalg.norm(key - query))
            if distance > 2.5:
                continue
            weight = np.exp(-0.5 * (distance / 1.25) ** 2)
            utility[motion] = utility.get(motion, 0.0) + weight * 2 * (
                float(paid) - rate
            )
        for i in range(2, len(ids)):
            scores[i] -= np.clip(2.8 * utility.get(ids[i], 0.0), -4.0, 4.0)
        order = list(range(min(2, len(ids)))) + list(
            2 + np.argsort(scores[2:], kind="stable")
        )
        return order[:limit], ids


class Player(base.Player):
    table = Uses


def seal():
    src = _read(long.PLAN)
    cards = src["practice"][72 : 72 + N]
    control = Path("artifacts/tt218_reuse_components/results.json")
    design = dict(
        practice=cards,
        assignment=_hash(long.PLAN),
        evidence=_hash(control),
        rule=(
            "Use the attained TT216 after-72 weights and most recent 256 labeled motor uses; independent reference plays "
            "the exact next 24 positions in its already sealed 216-game course. Start both from identical motor AND outcome "
            "memories. For each lookup replace only TT198's fixed +1/-2 by 2 times (binary outcome minus the "
            "Jeffreys-smoothed recent outcome frequency); full table is already earned at the queried time. "
            "Preserve local Gaussian weight, clipping, protected closest two, seven slots, native 28 budget, and "
            "rules for learning real pay/miss. Change neither competition rewards nor physical shots. "
            "Report each full game, same-arrival flips, entire and half totals, zero/five/fifteen and both players. "
            "Earn a fresh further test only if total and both half totals do not decline, at least one strictly improves, "
            "and games reaching fifteen and five do not decline. No fit on these 24, keep all misses; a qualifying "
            "100 requires fresh independent native certification."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changed prospective 24 assignments")
    _write(PLAN, design)


def run(feeds):
    p = _read(PLAN)
    src = _read(START)
    if (
        _hash(long.PLAN) != p["assignment"]
        or len(src["rows"]) != 72
        or src["cards"][72:96] != p["practice"]
        or _hash(START.with_suffix("").with_suffix(".npz")) != src["checkpoint_sha256"]
    ):
        raise ValueError("Wrong physical starting experience")
    labels = (_read(long.transfer.CACHE) + base.examples(src["rows"]))[-base.CAPACITY :]
    if LIVE.exists():
        labels += base.examples(_read(LIVE)["rows"])

    def actor(*args, **kwargs):
        return Player(*args, prior_examples=labels, **kwargs)

    a = argparse.Namespace(
        n=N,
        cap=240,
        mode="live",
        deck="practice",
        feeds=feeds,
        resume=LIVE.exists(),
        fresh_practice_draws=True,
    )
    learner = base.course.campaign.stream.learner
    with patch.object(learner.season, "Player", actor):
        learner.evaluate(a, START, PLAN, LIVE)
    records(LIVE, PLAN)


def report():
    p = _read(PLAN)
    cards = p["practice"]
    a = _read(long.ROOT / "live-96.json.gz")
    if a["cards"][72:96] != cards or len(a["rows"]) != 96:
        raise ValueError("Different complete comparison")
    original = a["rows"][72:]
    changed = base.course.rows(LIVE, cards, False)
    if original[0]["memory"]["before"] != changed[0]["memory"]["before"]:
        raise ValueError("Starting motor state changed")
    groups = {
        k: summarize(cards, g) for k, g in (("fixed", original), ("surprise", changed))
    }
    blocks = [
        {
            k: sum(r["score"]["learner"] for r in g[i : i + 12])
            for k, g in (("fixed", original), ("surprise", changed))
        }
        for i in (0, 12)
    ]
    a, b = groups["fixed"], groups["surprise"]
    hist = (
        _read(long.transfer.CACHE)
        + base.examples(_read(START)["rows"])
        + base.examples(changed)
    )[-base.CAPACITY :]
    _write(ROOT / "final-reuse.json", hist)
    _write(
        ROOT / "results.json",
        dict(
            groups=groups,
            selection={
                label: dict(
                    changed=sum(r["planner"].get("changed_slate", 0) for r in rows),
                    retrieved=sum(r["planner"].get("reuse_queries", 0) for r in rows),
                    credited=len(base.examples(rows)),
                    paid=sum(x["paid"] for x in base.examples(rows)),
                )
                for label, rows in (("fixed", original), ("surprise", changed))
            },
            half_totals=blocks,
            paired=base.course.campaign.compare(cards, original, changed),
            coverage={
                k: coverage(g) for k, g in (("fixed", original), ("surprise", changed))
            },
            advance=bool(
                b["own"] > a["own"]
                and b["at_least_15"] >= a["at_least_15"]
                and b["thresholds"]["5"] >= a["thresholds"]["5"]
                and all(w["surprise"] >= w["fixed"] for w in blocks)
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a.feeds)
