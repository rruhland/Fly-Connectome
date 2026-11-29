"""Save results and causal learned state at exact visit boundaries in the long course."""

import argparse

from . import tt216_long_online_course as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import records, summarize
from .tt179_generalization_curve import coverage, transition


def evaluate(age):
    p = _read(course.PLAN)
    path = course.ROOT / f"live-{age:02d}.json.gz"
    d = _read(path)
    cards = d["cards"][:age]
    if (
        d["cards"] != p["practice"]
        or cards != p["practice"][:age]
        or len(d["rows"]) != age
    ):
        raise ValueError("Incomplete or unassigned continued course")
    weights = path.with_suffix("").with_suffix(".npz")
    if _hash(weights) != d["checkpoint_sha256"]:
        raise ValueError("Learned state and tape differ")
    initial = _read(course.SOURCE)["rows"][-1]["memory"]["after"]
    previous = initial
    for row in d["rows"]:
        if row["memory"]["before"] != previous:
            raise ValueError("Memory was reset during play")
        previous = row["memory"]["after"]
    labels = course.base.examples(d["rows"])
    reserve = (_read(course.transfer.CACHE) + labels)[-course.base.CAPACITY :]
    _write(course.ROOT / f"reuse-{age:02}.json", reserve)
    visits, paired = [], []
    for i in range(0, age, course.BLOCK):
        window = d["rows"][i : i + course.BLOCK]
        measure = {
            c["id"]: r["score"]["learner"]
            for c, r in zip(cards[i : i + course.BLOCK], window, strict=True)
        }
        if len(measure) != course.BLOCK:
            raise ValueError("Repeated measured opening within this visit")
        visits.append(
            dict(
                scores=summarize(cards[i : i + course.BLOCK], window),
                coverage=coverage(window),
            )
        )
        paired.append(measure)
    f = course.base.course.rows(
        course.ROOT / "frozen.json.gz", cards[: course.SCREEN], True
    )
    if f[0]["memory"]["before"] != initial:
        raise ValueError("The early control has a different motor bank")
    result = dict(
        through=age,
        source=_hash(path),
        bank=_hash(weights),
        reuse_examples=len(reserve),
        new_use_labels=len(labels),
        new_paid_labels=sum(q["paid"] for q in labels),
        all=summarize(cards, d["rows"]),
        visits=visits,
        paired_releases=[transition(a, b) for a, b in zip(paired, paired[1:])],
        early_frozen=summarize(cards[: course.SCREEN], f),
        early_live=summarize(cards[: course.SCREEN], d["rows"][: course.SCREEN]),
        early_comparison=course.base.course.campaign.compare(
            cards[: course.SCREEN], f, d["rows"][: course.SCREEN]
        ),
    )
    _write(course.ROOT / f"visit-{age:02}.json", result)
    # Receipts are named for the continuing course, even while its full file grows.
    records(course.ROOT / "live.json.gz", course.PLAN)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("age", type=int, choices=(72, 144, 216))
    evaluate(p.parse_args().age)
