"""Test continued low-cost learning after removing regulation-only discovery search."""

import argparse
from pathlib import Path

import numpy as np

from . import tt119_short_experience as learner
from . import tt123_continual_transfer as standard
from . import tt130_search_transfer as previous
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt143_carry_the_teacher")
PLAN = ROOT / "protocol.json"
INITIAL = standard.PLAN
TRAINED = previous.FINAL
OLD = learner.trial.ROOT / "live.json.gz"
ANCESTOR = learner.trial.prior.CARRY
N = 48


def seal(feeds):
    prior = _read(previous.ROOT / "transfer.json")
    if not (
        prior["all"]["change"]["mean_interval"][0] > 0
        and prior["untouched"]["change"]["mean_interval"][0] > 0
    ):
        raise ValueError(
            "Previous teaching result did not carry to the ordinary controller"
        )
    excluded = set(_read(learner.trial.PLAN)["exclude"])
    for p, deck in [
        (learner.trial.PLAN, "practice"),
        (learner.trial.prior.PLAN, "practice"),
        (standard.PLAN, "assessment"),
        (previous.pilot.PLAN, "cards"),
        (previous.course.PLAN, "cards"),
    ]:
        excluded.update(c["id"] for c in _read(p)[deck])
    excluded.update(c["id"] for c in _read(previous.pilot.tt.PLAN)["cases"])
    for p in [Path("artifacts/tt75/forward-only/fresh-dense.protocol.json")]:
        excluded.update(c["id"] for c in _read(p)["practice"])
    ids = sorted(
        s["id"]
        for s in learner.trial.opening_candidates(
            learner.course.mpc.measured_launches(feeds)
        )
        if s["id"] not in excluded
    )
    rng = np.random.default_rng(143662019)
    cards = [
        dict(
            learner.trial.card(int(i), "full", j, int(rng.integers(1, 2**30))),
            profile="reach",
            opening="random",
            reply_seed=int(rng.integers(1, 2**30)),
        )
        for j, i in enumerate(rng.choice(ids, N, replace=False))
    ]
    design = dict(
        assessment=_read(standard.PLAN)["assessment"],
        practice=cards,
        previous=_hash(previous.ROOT / "transfer.json"),
        teacher=_hash(TRAINED),
        ordinary=_hash(OLD),
        ancestor=_hash(ANCESTOR),
        feeds=_hash(feeds),
        rule="First enable normal learning after the expanded 72-game teacher is removed on the established TT123 assessment, sharing both ordinary controls. Then compare the two independently acquired post-training banks on 48 further release-disjoint measured launches with all normal motor updates carried throughout, the same public sensing, ordinary controller, actual rewards and complete random opponent. Include every game. This tests whether the teaching advantage survives when low-cost learning resumes and on genuinely new shots. The assessment starts from the original final teacher checkpoint for each separate deck. The source teacher and ordinary policies experienced identical assigned training starts and goal laws; their own shots changed subsequent physically received trajectories.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changed prospective continuation")
    _write(PLAN, design)


def run(a):
    design = _read(PLAN)
    source = TRAINED if a.stage in ("assessment", "teacher") else OLD
    if _hash(source) != design["teacher" if source == TRAINED else "ordinary"]:
        raise ValueError("Wrong starting motor memory")
    a.deck = "assessment" if a.stage == "assessment" else "practice"
    a.n = len(design[a.deck])
    dest = ROOT / (a.stage + ".json.gz")
    a.resume = a.resume and dest.exists()
    learner.evaluate(a, source, PLAN, dest)


def compare(paths, deck):
    cards = _read(PLAN)[deck]
    groups = {}
    for k, path in paths.items():
        d = _read(path)
        if d["cards"] != cards or len(d["rows"]) != len(cards):
            raise ValueError("Incomplete paid course")
        previous_bank = d["rows"][0]["memory"]["before"]
        for c, r in zip(cards, d["rows"], strict=True):
            validate(c, r)
            if r["memory"]["before"] != previous_bank:
                raise ValueError("Motor bank was reset between assigned games")
            previous_bank = r["memory"]["after"]
        groups[k] = d["rows"]
    scores = {
        k: np.array([r["score"]["learner"] for r in rows]) for k, rows in groups.items()
    }
    pairs = {}
    for a, b in (
        [("ordinary", "teacher")]
        if deck == "practice"
        else [
            ("ordinary_frozen", "teacher_frozen"),
            ("ordinary_live", "teacher_live"),
            ("teacher_frozen", "teacher_live"),
        ]
    ):
        pairs[b + "_vs_" + a] = dict(
            delta=paired_delta(scores[b] - scores[a]),
            same_offers=matched_subset(groups[a], groups[b]),
        )
    return dict(
        groups={k: summarize(cards, rr) for k, rr in groups.items()},
        pairs=pairs,
        per_game=[
            dict(id=c["id"], scores={k: int(v[i]) for k, v in scores.items()})
            for i, c in enumerate(cards)
        ],
    )


def report(stage):
    if stage == "assessment-report":
        out = compare(
            dict(
                ordinary_frozen=standard.output("post288"),
                ordinary_live=standard.output("post288-active"),
                teacher_frozen=previous.ROOT / "ordinary-after-search.json.gz",
                teacher_live=ROOT / "assessment.json.gz",
            ),
            "assessment",
        )
    else:
        out = compare(
            {k: ROOT / (k + ".json.gz") for k in ("ordinary", "teacher")}, "practice"
        )
    _write(ROOT / (stage + ".json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "plan",
            "assessment",
            "teacher",
            "ordinary",
            "assessment-report",
            "fresh-report",
        ),
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(mode="live", cap=240)
    a = p.parse_args()
    if a.stage == "plan":
        seal(a.feeds)
    elif a.stage.endswith("report"):
        report(a.stage)
    else:
        run(a)
