"""Test whether the one short practice point preceding the 72 also helps unrelated releases."""

import argparse
from pathlib import Path

import numpy as np

from . import tt119_short_experience as banks
from . import tt125_first_three as integrity
from . import tt143_carry_the_teacher as comparison
from . import tt147_learning_timescale as timing
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt152_single_game_transfer")
PLAN = ROOT / "protocol.json"
POST = ROOT / "single-game.json"
CONTROLS = {
    "known": comparison.previous.ROOT / "ordinary-after-search.json.gz",
    "fresh": ROOT / "fresh-initial.json.gz",
}


def seal():
    source = comparison.ROOT / "assessment.json.gz"
    course = _read(source)
    c0 = course["cards"][0]
    ordinary = course["rows"][0]
    witness = _read(timing.ROOT / "boundary-frozen-game-002-72.json")
    if (
        ordinary["score"]["learner"] != 7
        or witness["own"] != 72
        or witness["card"] != course["cards"][1]
    ):
        raise ValueError("Wrong short practice or second release")
    root = comparison.TRAINED
    with np.load(root.with_suffix(".npz")) as f:
        serial = int(f["serial"])
    states = integrity.previous_states(
        load_rows(root), load_rows(source), course["rows"], serial
    )
    next(states)
    after = banks.bank_model(next(states), serial + 1)
    if (
        after.priors.digest() != ordinary["memory"]["after"]
        or after.priors.digest() != course["rows"][1]["memory"]["before"]
    ):
        raise ValueError("One-game checkpoint does not reproduce the exact 72 start")
    ROOT.mkdir(exist_ok=True)
    checksum = banks.course.save(after, POST.with_suffix(".npz"))
    _write(
        POST,
        dict(
            cards=[c0],
            rows=[dict(memory=dict(after=after.priors.digest()))],
            checkpoint_sha256=checksum,
            serial=serial + 1,
            source=_hash(source),
            earned_returns=7,
            earned_fragments=ordinary["planner"]["credited_fragments"],
        ),
    )
    fresh = _read(comparison.PLAN)["practice"][:24]
    if {c["id"] for c in fresh} & {c["id"] for c in course["cards"]}:
        raise ValueError("Fresh exams overlap source")
    d = dict(
        known=course["cards"][1:],
        fresh=fresh,
        source=_hash(source),
        one_game=_hash(POST),
        original=_hash(root),
        selection_case=course["cards"][1],
        rule="The seven-return practice point was identified through its striking subsequent result. The previous assessment examination after removing the practice release includes the selected 72. Separately tabulate the remaining 22. Primary replication is the first 24 distinct releases from the already assigned fresh course, all absent from the 24-case assessment. Freeze each checkpoint through the entire independent course and charge one actual seven-return game plus its wall/CPU time for acquisition. Identical measured starts and per-hit continuous draws are used by both policies. No scanner of alternative practice points.",
    )
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed course")
    _write(PLAN, d)


def run(a):
    d = _read(PLAN)
    key = "fresh" if a.stage.startswith("fresh") else "known"
    source = comparison.TRAINED if a.stage == "fresh-initial" else POST
    if d["one_game"] != _hash(POST) or _hash(comparison.TRAINED) != d["original"]:
        raise ValueError("Changed source checkpoint")
    a.deck = key
    a.n = len(d[key])
    path = ROOT / (a.stage + ".json.gz")
    a.resume = path.exists()
    banks.evaluate(a, source, PLAN, path)


def report():
    d = _read(PLAN)
    ans = {}
    source = _read(comparison.ROOT / "assessment.json.gz")["rows"][0]
    ans["short_practice"] = {
        k: source[k] for k in ("runtime_cpu_s", "score", "planner")
    }
    for mode in ("known", "fresh"):
        a = _read(CONTROLS[mode])
        b = _read(ROOT / (mode + "-after.json.gz"))
        cards = d[mode]
        a_cards = a["cards"][1:] if mode == "known" else a["cards"]
        aa = a["rows"][1:] if mode == "known" else a["rows"]
        if (
            a_cards != cards
            or b["cards"] != cards
            or len(aa) != len(b["rows"])
            or len(aa) != len(cards)
        ):
            raise ValueError("Incomplete or unpaired course")
        for i, (c, u, v) in enumerate(zip(cards, aa, b["rows"], strict=True)):
            validate(c, u)
            validate(c, v)
            if (
                u["memory"]["after"] != u["memory"]["before"]
                or v["memory"]["before"] != v["memory"]["after"]
            ):
                raise ValueError("Unexpected online update")
            if (
                mode == "known"
                and i == 0
                and (u["score"]["learner"] != 17 or v["score"]["learner"] != 72)
            ):
                raise ValueError("Could not independently reproduce the 17/72 point")
        for label, off in [(mode, 0)] + (
            [("known_without_selected", 1)] if mode == "known" else []
        ):
            l, r = aa[off:], b["rows"][off:]
            ans[label] = dict(
                before=summarize(cards[off:], l),
                after=summarize(cards[off:], r),
                common=matched_subset(l, r),
                delta=paired_delta(
                    [
                        v["score"]["learner"] - u["score"]["learner"]
                        for u, v in zip(l, r, strict=True)
                    ]
                ),
            )
    _write(ROOT / "results.json", ans)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("seal", "known-after", "fresh-initial", "fresh-after", "report"),
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(mode="frozen", cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)
