"""Continue the qualified two-timescale motor learner on 96 completely assigned reactive games."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt166_stable_rally_learning as stable
from . import tt168_sustained_adaptation as season
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize, validate
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt176_continued_rally_skill")
PLAN = ROOT / "protocol.json"
SOURCE = stable.OUT


class EfficientStable(stable.Player, ContinuePlayer):
    """Consolidate after the first three paid returns under the unchanged native search."""


def seal(feeds):
    prior = _read(stable.ROOT / "results.json")
    if not prior["advance"]:
        raise ValueError("The stage-conditioned schedule failed its comparison")
    older = _read(season.PLAN)
    old = _read(SOURCE)
    if (
        len(old["rows"]) != 48
        or _hash(SOURCE.with_suffix("").with_suffix(".npz")) != old["checkpoint_sha256"]
    ):
        raise ValueError("Incomplete actual parent course")
    used = set(older["exclusions"]) | {
        c["id"] for c in old["cards"] + older["assessment"]
    }
    source = season.stream.learner.trial
    eligible = sorted(
        s["id"]
        for s in source.opening_candidates(source.course.mpc.measured_launches(feeds))
        if s["id"] not in used
    )
    n = min(32, len(eligible))
    if n < 24:
        raise ValueError(
            f"Only {n} unused recorded openings after training/evaluation separation"
        )
    rng = np.random.default_rng(176291126)
    pool = rng.choice(eligible, n, replace=False)
    order = np.concatenate([rng.permutation(pool) for _ in range((96 + n - 1) // n)])[
        :96
    ]
    cards = [
        dict(
            source.card(int(s), "full", i, int(rng.integers(1, 2**30))),
            profile="reach",
            opening="random",
            reply_seed=int(rng.integers(1, 2**30)),
        )
        for i, s in enumerate(order)
    ]
    packet = dict(
        practice=cards,
        source=_hash(SOURCE),
        weights=old["checkpoint_sha256"],
        earlier=_hash(stable.ROOT / "results.json"),
        excluded=sorted(used),
        pool=list(map(int, pool)),
        feeds=_hash(feeds),
        rule="Continue the actual 48-game TT166 learner through all 96 assigned points on the same centered body and continuously randomized reactive opponent. Prior practice releases and the pending TT168 retained assessment are excluded. Repeat the assigned pool in shuffled seasons with independent opening and reply seeds. In parallel evaluate the first 16 games from the exact same parent's bank using ordinary immediate learning or completely frozen motor memory. Neither a selected maximum nor an alternate trajectory counts as the active natural continuation. Test a higher-rate incoming camera only if it wins both TT155 preassigned total-return comparison blocks; compare it on the identical first 16 starts and keep every subsequent update. A promotion requires more total actual returns on those 16, no decline in median or count reaching 15 and a positive same-arrival or verified new longer physical game. Ordinary learning, stage timing, and camera remain distinct controls.",
        controls=16,
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed continual qualification")
    _write(PLAN, packet)


def parity(a):
    truth = _read(SOURCE)
    row = truth["rows"][36]
    if row["planner"].get("consolidated_searches", 0) < 1:
        raise ValueError("Need an actual stable-view search")
    a.n = 1
    a.mode = "live"
    a.resume = False
    with (
        TemporaryDirectory() as tmp,
        patch.object(season.stream.learner.season, "Player", EfficientStable),
    ):
        plan = Path(tmp) / "deck.json"
        out = Path(tmp) / "live.json.gz"
        _write(plan, dict(practice=[truth["cards"][36]]))
        season.stream.learner.evaluate(a, stable.ROOT / "live-36.json.gz", plan, out)
        actual = _read(out)["rows"][0]
    for k in ("actions", "events", "score", "placements", "motor_audit", "memory"):
        if row[k] != actual[k]:
            raise ValueError(f"Efficient stabilized controller differed at {k}")
    _write(
        ROOT / "parity.json",
        dict(
            release=row["shot"]["id"],
            controls=len(actual["actions"]),
            own=row["score"]["learner"],
            searches=row["planner"]["consolidated_searches"],
            source=_hash(SOURCE),
        ),
    )


def run(a):
    if not (ROOT / "parity.json").exists():
        raise ValueError("Verify the stabilized motor-search replay first")
    plan = _read(PLAN)
    if plan["source"] != _hash(SOURCE) or plan["weights"] != _hash(
        SOURCE.with_suffix("").with_suffix(".npz")
    ):
        raise ValueError("Changed starting learner")
    out = ROOT / (a.stage + ".json.gz")
    a.n = 96 if a.stage == "stable" else plan["controls"]
    a.mode = "frozen" if a.stage == "frozen" else "live"
    a.resume = out.exists()
    family = EfficientStable if a.stage == "stable" else ContinuePlayer
    with patch.object(season.stream.learner.season, "Player", family):
        season.stream.learner.evaluate(a, SOURCE, PLAN, out)


def report():
    plan = _read(PLAN)
    rows = {}
    groups = {}
    for k, n in [("stable", 96), ("ordinary", 16), ("frozen", 16)]:
        f = ROOT / (k + ".json.gz")
        if not f.exists():
            continue
        doc = _read(f)
        rs = doc["rows"]
        cards = plan["practice"][: len(rs)]
        if doc["cards"] != plan["practice"][:n] or not rs:
            raise ValueError("Comparison changed")
        for i, (c, r) in enumerate(zip(cards, rs, strict=True)):
            validate(c, r)
            if i and r["memory"]["before"] != rs[i - 1]["memory"]["after"]:
                raise ValueError("Motor state discontinuity")
            if k == "frozen" and r["memory"]["before"] != r["memory"]["after"]:
                raise ValueError("Frozen arm updated")
        rows[k] = rs
        groups[k] = summarize(cards, rs)
    result = dict(
        groups=groups,
        compared={},
        first_attainment={k: season.exposure_curve(rs) for k, rs in rows.items()},
    )
    n = plan["controls"]
    for k in ("ordinary", "frozen"):
        if k in rows and len(rows[k]) == n and len(rows.get("stable", [])) >= n:
            result["compared"][k] = season.compare(
                plan["practice"][:n], rows[k], rows["stable"][:n]
            )
    if "stable" in rows:
        result["blocks"] = [
            summarize(plan["practice"][i : i + 24], rows["stable"][i : i + 24])
            for i in range(0, len(rows["stable"]) - 23, 24)
        ]
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("seal", "parity", "stable", "ordinary", "frozen", "report")
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(deck="practice", cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "parity":
        parity(a)
    elif a.stage == "report":
        report()
    else:
        run(a)
