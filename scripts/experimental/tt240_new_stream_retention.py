"""Check whether the short-origin learner's age-32 to age-96 skill change recurs on untouched launches."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt216_long_online_course as long, tt230_sustained_short_origin as current
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card, opening_candidates
from .tt111_course_report import records, summarize, paired_delta
from .tt179_generalization_curve import coverage

short = current.short
ROOT = Path("artifacts/tt240_new_stream_retention")
PLAN = ROOT / "protocol.json"
SOURCES = {"age32": short.LIVE, "age96": current.LIVE}
HISTORY = [
    current.LIVE,
    short.LIVE,
    short.START,
    Path("artifacts/tt124_contact_curriculum/sustain-final.json"),
    Path("artifacts/tt111_fresh_continuation/live-120.json.gz"),
    Path("artifacts/tt107_continued_interception/live.json.gz"),
    Path("artifacts/tt51_point_transfer/after-09.json.gz"),
    Path("artifacts/tt46_search/practice-48.json.gz"),
    Path("artifacts/tt42/learning.json.gz"),
]
PER_VISIT = 12


def seal(feeds):
    used = set()
    previous = None
    for source in HISTORY:
        d = _read(source)
        if previous and _hash(source) != previous:
            raise ValueError("Different history along acquired learner ancestry")
        used.update(c["id"] for c in d["cards"][: len(d["rows"])])
        previous = d.get("carry_sha256") or d.get("origin_receipt_sha256")
    if previous:
        raise ValueError("Training lineage incomplete")
    for bank in (short.mpc.BANK, short.course.PRACTICE):
        used.update(
            v["card"]["id"] for v in _read(bank.with_suffix(".json"))["practice"]
        )
    # Also keep this test disjoint from the prior tests, the parallel long course
    # and the entire untruncated TT187 schedule on the other curriculum.
    for source in (short.PLAN, long.PLAN, short.full.PLAN):
        d = _read(source)
        for deck in ("assessment", "practice"):
            used.update(c["id"] for c in d[deck])
    shots = short.mpc.measured_launches(feeds)

    def fingerprint(i):
        return tuple(x for k, x in sorted(shots[i].items()) if k != "id")

    seen = {fingerprint(i) for i in used}
    pool = []
    for s in sorted(opening_candidates(shots), key=lambda row: row["id"]):
        i = s["id"]
        fp = fingerprint(i)
        if fp not in seen:
            pool.append(i)
            seen.add(fp)
    rng = np.random.default_rng(240301126)
    selected = rng.choice(pool, PER_VISIT, replace=False)
    roster = []
    for _ in range(2):
        for i in rng.permutation(selected):
            c = card(int(i), "full", len(roster), int(rng.integers(1, 2**30)))
            roster.append(
                dict(
                    c,
                    opening="random",
                    profile="reach",
                    reply_seed=int(rng.integers(1, 2**30)),
                )
            )
    if any(len({c[k] for c in roster}) != len(roster) for k in ("seed", "reply_seed")):
        raise ValueError("Repeated stream")
    plan = dict(
        assessment=roster,
        source={k: _hash(v) for k, v in SOURCES.items()},
        bank={k: _hash(short.weights(v)) for k, v in SOURCES.items()},
        history={str(v): _hash(v) for v in HISTORY},
        excluded=sorted(used),
        eligible_unique=len(pool),
        feeds=_hash(feeds),
        rule=(
            "Test the already acquired short-origin after-32 and after-96 checkpoints on two independent "
            "full random opponent streams for each of twelve measured releases, out of the whole motor "
            "training lineage, both initial demonstration banks listed in the ordinary course, the TT211/187 "
            "held and practice sets, and TT216. Exclude duplicate measured launch values even under a different ID. "
            "All 24 games count in both groups; no learning during examination, no choosing draws by performance. "
            "The 158 to 88 decline occurred on a previously observed 16-game assessment. Here report each visit "
            "separately, use the measured release as the paired sampling unit for mean difference, and keep "
            "literal incoming changes distinct from later physically diverging rallies. A later memory candidate "
            "may read the sealed roster for preassigned verification only if it passed its earlier qualification."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Course reassignment")
    _write(PLAN, plan)


def run(name, feeds):
    p = _read(PLAN)
    src = SOURCES[name]
    if (
        _hash(src) != p["source"][name]
        or _hash(short.weights(src)) != p["bank"][name]
        or _hash(feeds) != p["feeds"]
    ):
        raise ValueError("Retained source changed")
    out = ROOT / (name + ".json.gz")
    a = argparse.Namespace(
        deck="assessment",
        n=len(p["assessment"]),
        mode="frozen",
        cap=240,
        feeds=feeds,
        resume=out.exists(),
    )
    with patch.object(short.season, "Player", short.ContinuePlayer):
        short.drill.history.learner.evaluate(a, src, PLAN, out)
    records(out, PLAN, "assessment")


def report():
    p = _read(PLAN)
    cards = p["assessment"]
    sets = {}
    for name, src in SOURCES.items():
        d = _read(ROOT / (name + ".json.gz"))
        short.id_line(d, cards, _read(src)["rows"][-1]["memory"]["after"], True)
        sets[name] = d["rows"]
    younger, older = sets.values()
    differences = {}
    for c, u, v in zip(cards, younger, older, strict=True):
        differences.setdefault(c["id"], []).append(
            v["score"]["learner"] - u["score"]["learner"]
        )
    if len(differences) != PER_VISIT or any(len(v) != 2 for v in differences.values()):
        raise ValueError("Wrong matched exposure per release")
    release_means = [sum(v) / 2 for v in differences.values()]
    # paired_delta's integer sum is designed for integral game counts. Bootstrap
    # the two-stream release sums, then express the mean/interval per game.
    clusters = paired_delta([sum(v) for v in differences.values()])
    mean = float(np.mean(release_means))
    _write(
        ROOT / "results.json",
        dict(
            groups={k: summarize(cards, v) for k, v in sets.items()},
            per_visit=[
                {
                    k: summarize(cards[i : i + PER_VISIT], v[i : i + PER_VISIT])
                    for k, v in sets.items()
                }
                for i in (0, PER_VISIT)
            ],
            release_cluster=dict(
                mean_per_game=mean,
                interval_per_game=[v / 2 for v in clusters["mean_interval"]],
                two_visit_differences=differences,
            ),
            same=short.matched_subset(younger, older),
            coverage={k: coverage(v) for k, v in sets.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "age32", "age96", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "report":
        report()
    else:
        run(a.stage, a.feeds)
