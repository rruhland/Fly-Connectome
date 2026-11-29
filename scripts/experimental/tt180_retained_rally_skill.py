"""Check a learned long-rally improvement on 32 independent release IDs and new partner streams."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt157_retained_corrections as retention
from . import tt168_sustained_adaptation as campaign
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt180_retained_rally_skill")
PLAN = ROOT / "protocol.json"
SOURCES = dict(before=retention.course.TRAINED, after=retention.CASES["ordinary48"])


def seal(feeds):
    result = _read(retention.ROOT / "results.json")["groups"]
    if (
        result["ordinary48"]["own"] <= result["initial"]["own"]
        or result["ordinary48"]["at_least_15"] <= result["initial"]["at_least_15"]
    ):
        raise ValueError("Expected a retained gain after 48 ordinary games")
    old, active = _read(retention.PLAN), _read(campaign.PLAN)
    exclude = set(active["exclusions"])
    for cases in (old["practice"], old["assessment"], active["assessment"]):
        exclude.update(c["id"] for c in cases)
    trial = campaign.stream.learner.trial
    pool = sorted(
        {
            s["id"]
            for s in trial.opening_candidates(trial.course.mpc.measured_launches(feeds))
        }
        - exclude
    )
    if len(pool) < 32:
        raise ValueError("Need at least 32 release-disjoint openings")
    rng = np.random.default_rng(180291126)
    order = rng.choice(pool, 32, replace=False)
    cards = [
        dict(
            trial.card(int(i), "full", j, int(rng.integers(1, 2**30))),
            profile="reach",
            opening="random",
            reply_seed=int(rng.integers(1, 2**30)),
        )
        for j, i in enumerate(order)
    ]
    d = dict(
        assessment=cards,
        source={k: _hash(p) for k, p in SOURCES.items()},
        weights={
            k: _hash(p.with_suffix("").with_suffix(".npz")) for k, p in SOURCES.items()
        },
        motivating=_hash(retention.ROOT / "results.json"),
        exclusions=sorted(exclude),
        rule="Both frozen checkpoints receive the same 32 actual points in fixed order with independent continuous broad goals at every reception. Measured openings are absent from both models' training, the development retention exam and TT168's reserved assessment. Other parallel independent runs may exercise a release with different draws. Report every score, both consecutive 16-release blocks, early and late depth contributions, physically matched outcomes, a full replay of any opposed legal outcome or new qualifying record. Training had ordinary learning active throughout 48 games. Favor the trained bank for continued refinement only if it improves the total and counts reaching 15 on all 32 and raises total returns on both successive blocks.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed assessment")
    _write(PLAN, d)


def run(a):
    path = SOURCES[a.stage]
    plan = _read(PLAN)
    if (
        _hash(path) != plan["source"][a.stage]
        or _hash(path.with_suffix("").with_suffix(".npz")) != plan["weights"][a.stage]
    ):
        raise ValueError("Changed acquired actor")
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    with patch.object(campaign.stream.learner.season, "Player", ContinuePlayer):
        campaign.stream.learner.evaluate(a, path, PLAN, out)


def report():
    cards = _read(PLAN)["assessment"]
    cases = {}
    for k in SOURCES:
        d = _read(ROOT / (k + ".json.gz"))
        rows = d["rows"]
        if (
            cards != d["cards"]
            or len(rows) != len(cards)
            or any(
                r["memory"]["before"] != rows[0]["memory"]["before"]
                or r["memory"]["after"] != r["memory"]["before"]
                for r in rows
            )
        ):
            raise ValueError("Invalid frozen full assessment")
        cases[k] = rows
    overall = {k: summarize(cards, v) for k, v in cases.items()}
    blocks = [
        {k: summarize(cards[i : i + 16], v[i : i + 16]) for k, v in cases.items()}
        for i in (0, 16)
    ]
    _write(
        ROOT / "results.json",
        dict(
            overall=overall,
            blocks=blocks,
            paired=campaign.compare(cards, cases["before"], cases["after"]),
            improved=all(b["after"]["own"] > b["before"]["own"] for b in blocks)
            and overall["after"]["at_least_15"] > overall["before"]["at_least_15"],
        ),
    )


def verify():
    from .tt143_matched_rescue import verify as replay

    replay(
        {k: ROOT / (k + ".json.gz") for k in SOURCES},
        _read(PLAN)["assessment"],
        _read(ROOT / "results.json")["paired"]["shared"]["outcomes"],
        ROOT,
        "held",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", *SOURCES, "report", "verify"))
    parser.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    parser.set_defaults(mode="frozen", cap=240, n=32, deck="assessment")
    a = parser.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "report":
        report()
    elif a.stage == "verify":
        verify()
    else:
        run(a)
