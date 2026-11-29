"""Carry short-game practice and reward-sensitive acquisition through two full seasons."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt143_carry_the_teacher as stream
from . import tt151_motor_consolidation as memory
from . import tt152_single_game_transfer as lesson
from . import tt156_risk_action as qualification
from . import tt165_rally_age as ages
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt168_sustained_adaptation")
PLAN = ROOT / "protocol.json"
OUT = ROOT / "live.json.gz"


class EfficientSelective(memory.Player, ContinuePlayer):
    """Use the parity-tested ordinary continuation engine under unchanged paid credit."""


def seal(feeds):
    lab = _read(qualification.PLAN)
    src = stream.learner.trial
    used = set(_read(src.PLAN)["exclude"])
    for file, key in [
        (src.PLAN, "practice"),
        (src.prior.PLAN, "practice"),
        (memory.school.OUT, "rows"),
        (qualification.SEASON.CARRY, "cards"),
        (qualification.MP.BANK.with_suffix(".json"), "practice"),
        (qualification.COURSE.PRACTICE.with_suffix(".json"), "practice"),
        (qualification.SEASON.fresh.RISK, "rows"),
        (lesson.POST, "cards"),
    ]:
        used.update(qualification.main_keys(_read(file), key))
    measured = {
        s["id"]
        for s in src.opening_candidates(
            stream.learner.course.mpc.measured_launches(feeds)
        )
    }
    rng = np.random.default_rng(168291126)
    pool = sorted(measured - used)
    if len(pool) < 72:
        raise ValueError(
            f"Insufficient distinct training-disjoint measured launches: {len(pool)}"
        )
    subset = rng.permutation(pool)
    train = subset[:48]
    held = subset[48:72]

    def cards(ids):
        return [
            dict(
                src.card(int(i), "full", j, int(rng.integers(1, 2**30))),
                profile="reach",
                opening="random",
                reply_seed=int(rng.integers(1, 2**30)),
            )
            for j, i in enumerate(ids)
        ]

    roster = cards(np.concatenate([rng.permutation(train), rng.permutation(train)]))
    assessment = cards(held)
    plan = dict(
        practice=roster,
        assessment=assessment,
        exclusions=sorted(used),
        eligible=len(pool),
        source=_hash(lesson.POST),
        weights=_hash(lesson.POST.with_suffix(".npz")),
        risk=_hash(memory.FIT),
        lesson_game=_hash(stream.ROOT / "assessment.json.gz"),
        past_protocol_seen_ids=sorted(
            (
                set(qualification.main_keys(_read(stream.PLAN), "practice"))
                | set(qualification.main_keys(_read(stream.PLAN), "assessment"))
                | {c["id"] for c in lab["cards"]}
            )
            & set(map(int, subset[:72]))
        ),
        rule="Use one independently validated seven-return lesson, then use selective credit on truly earned movements and actual labeling of misses, on 96 chronological, full-range uniformly randomized physical games. One learner continues across all 96. Two separately shuffled 48-release seasons have independent continuous goal streams on every launch and every rally leg. All 48 practice releases and all 24 exam releases are disjoint from actual bank and risk-model training. Earlier research may have examined these opening recordings on other draws. The first 24 games have comparisons with both an ordinary learning and a frozen copy of the exact initial motor bank. Evaluate frozen initial, post-24 and post-96 motor knowledge on the same separate 24 release recordings with new independent reply streams. All scores including zero count. No post-hoc draw or game rejection. Scores of 68 or more get independent full action/referee/CAD replay; 100 own on a single launch is the milestone.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed course")
    _write(PLAN, plan)


def factory(rows):
    return lambda *v, **kw: EfficientSelective(
        *v, policy="surprise", prior_rows=rows, **kw
    )


def parity(a):
    truth = _read(memory.ROOT / "surprise.json.gz")["rows"][0]
    a.deck = "practice"
    a.mode = "live"
    a.n = 1
    a.resume = False
    with (
        TemporaryDirectory() as tmp,
        patch.object(stream.learner.season, "Player", factory([])),
    ):
        out = Path(tmp) / "test.json.gz"
        stream.learner.evaluate(a, stream.TRAINED, stream.PLAN, out)
        row = _read(out)["rows"][0]
    for k in ("actions", "events", "score", "placements", "memory", "motor_audit"):
        if truth[k] != row[k]:
            raise ValueError(f"Different efficient actor {k}")
    _write(
        ROOT / "parity.json",
        dict(
            id=row["shot"]["id"],
            controls=len(row["actions"]),
            bank=row["memory"]["after"],
            source=_hash(memory.ROOT / "surprise.json.gz"),
        ),
    )


def run(a):
    d = _read(PLAN)
    if d["weights"] != _hash(lesson.POST.with_suffix(".npz")) or d["risk"] != _hash(
        memory.FIT
    ):
        raise ValueError("Changed initial learner")
    out = ROOT / (a.stage + ".json.gz")
    source = lesson.POST
    a.deck = "practice"
    a.n = 24
    a.mode = "frozen"
    player = ContinuePlayer
    if a.stage == "live":
        if not (ROOT / "parity.json").exists():
            raise ValueError("Missing parity confirmation")
        a.n = 96
        a.mode = "live"
        short = _read(stream.ROOT / "assessment.json.gz")
        if (
            _hash(stream.ROOT / "assessment.json.gz") != d["lesson_game"]
            or short["cards"][0]["id"] != _read(lesson.POST)["cards"][0]["id"]
        ):
            raise ValueError("Wrong short-game experience")
        earlier = [short["rows"][0]]
        if out.exists():
            earlier.extend(_read(out)["rows"])
        player = factory(earlier)
    elif a.stage == "ordinary":
        a.mode = "live"
    elif a.stage.startswith("exam"):
        a.deck = "assessment"
        if a.stage == "exam24":
            source = ROOT / "live-24.json.gz"
        elif a.stage == "exam96":
            source = OUT
        if a.stage != "exam0" and len(_read(source)["rows"]) != int(a.stage[4:]):
            raise ValueError("Incomplete acquisition")
    a.resume = out.exists()
    with patch.object(stream.learner.season, "Player", player):
        stream.learner.evaluate(a, source, PLAN, out)


def compare(cards, u, v):
    return dict(
        paired=paired_delta(
            [
                b["score"]["learner"] - a["score"]["learner"]
                for a, b in zip(u, v, strict=True)
            ]
        ),
        shared=matched_subset(u, v),
        changes_by_depth=ages.effects(
            dict(cards=cards, rows=u), dict(cards=cards, rows=v)
        ),
    )


def exposure_curve(rows):
    """How much additional physical play preceded each attained rally depth?"""
    milestones = {}
    elapsed = 0.0
    offered = 0
    own = 0
    failed_receives = 0
    for game, row in enumerate(rows, 1):
        scored = [
            e for e in row["events"] if e["kind"] == "legal_return" and e["side"] == 1
        ][1:]
        if len(scored) != row["score"]["learner"]:
            raise ValueError(
                "Opening serve was counted or a physical reward is missing"
            )
        for target in (1, 5, 15, 25, 50, 75, 100):
            if target <= len(scored) and str(target) not in milestones:
                when = scored[target - 1]
                milestones[str(target)] = dict(
                    game=game,
                    additional_simulated_seconds=elapsed + when["time"],
                    actual_opponent_returns=offered
                    + sum(
                        e["kind"] == "legal_return"
                        and e["side"] == -1
                        and e["time"] <= when["time"]
                        for e in row["events"]
                    ),
                    actual_own_returns=own + target,
                    missed_receives_in_earlier_games=failed_receives,
                )
        own += row["score"]["learner"]
        offered += row["score"]["opponent"]
        failed_receives += sum(not paid for _, _, paid in ages.offers(row))
        elapsed += row["events"][-1]["time"]
    return milestones


def report():
    plan = _read(PLAN)
    groups = {}
    hist = {}
    for k in ("live", "ordinary", "frozen", "exam0", "exam24", "exam96"):
        f = ROOT / (k + ".json.gz")
        if not f.exists():
            continue
        d = _read(f)
        rows = d["rows"]
        n = 96 if k == "live" else 24
        if len(rows) != n:
            continue
        cards = plan["assessment" if k.startswith("exam") else "practice"][:n]
        if d["cards"] != cards:
            raise ValueError("Wrong release schedule")
        for i, (c, r) in enumerate(zip(cards, rows, strict=True)):
            validate(c, r)
            if i and r["memory"]["before"] != rows[i - 1]["memory"]["after"]:
                raise ValueError("Learner reset between games")
            if (k.startswith("exam") or k == "frozen") and r["memory"]["before"] != r[
                "memory"
            ]["after"]:
                raise ValueError("Frozen motor bank changed")
        hist[k] = rows
        groups[k] = summarize(cards, rows)
    result = dict(
        groups=groups,
        comparisons={},
        first_attainment={k: exposure_curve(v) for k, v in hist.items()},
    )
    if "live" in hist:
        result["chronological_blocks"] = [
            summarize(plan["practice"][i : i + 24], hist["live"][i : i + 24])
            for i in range(0, 96, 24)
        ]
        for k in ("ordinary", "frozen"):
            if k in hist:
                result["comparisons"][k + "_to_live"] = compare(
                    plan["practice"][:24], hist[k], hist["live"][:24]
                )
    for k in ("exam24", "exam96"):
        if k in hist and "exam0" in hist:
            result["comparisons"]["exam0_to_" + k] = compare(
                plan["assessment"], hist["exam0"], hist[k]
            )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "seal",
            "parity",
            "live",
            "ordinary",
            "frozen",
            "exam0",
            "exam24",
            "exam96",
            "report",
        ),
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "parity":
        parity(a)
    elif a.stage == "report":
        report()
    else:
        run(a)
