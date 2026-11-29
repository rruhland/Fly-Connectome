"""Follow recurring measured releases with fresh random replies and audit same-depth coverage."""

import argparse
from collections import Counter
from pathlib import Path

from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import paired_delta, validate
from .tt165_rally_age import offers

DEPTHS = (0, 1, 5, 15, 30, 50, 100)
COURSES = {
    "selective": ("tt168_sustained_adaptation", "live", 48),
    "stable": ("tt176_continued_rally_skill", "stable", 32),
    "ordinary": ("tt187_continued_ordinary_skill", "live", 32),
}


def depth(score):
    return max(k for k in DEPTHS if k <= score)


def coverage(rows):
    bands = {}
    for row in rows:
        for i, region, paid in offers(row):
            band = bands.setdefault(region, Counter())
            band["offers"] += 1
            band["own_returns"] += paid
            if not i:
                band["opening_offers"] += 1
                band["opening_returns"] += paid
    return bands


def transition(before, after):
    if before.keys() != after.keys():
        raise ValueError("Seasons must use identical recorded release IDs")
    cells = {}
    differences = []
    for release, old in before.items():
        new = after[release]
        cells.setdefault(depth(old), Counter())[depth(new)] += 1
        differences.append(new - old)
    return dict(
        transition_counts=cells,
        paired_by_release=paired_delta(differences),
        zero_to_five=sum(old == 0 and after[i] >= 5 for i, old in before.items()),
        five_to_zero=sum(old >= 5 and after[i] == 0 for i, old in before.items()),
        under_five_to_fifteen=sum(
            old < 5 and after[i] >= 15 for i, old in before.items()
        ),
        fifteen_to_under_five=sum(
            old >= 15 and after[i] < 5 for i, old in before.items()
        ),
    )


def run(key):
    folder, name, size = COURSES[key]
    out = Path("artifacts") / folder
    source, protocol = out / (name + ".json.gz"), out / "protocol.json"
    d, plan = _read(source), _read(protocol)
    rows, cards = d["rows"], d["cards"]
    if cards != plan["practice"] or len(rows) != len(cards) or len(cards) != 96:
        raise ValueError("Complete the original assigned course before assessment")
    left = rows[0]["memory"]["before"]
    for c, r in zip(cards, rows, strict=True):
        validate(c, r)
        if r["memory"]["before"] != left:
            raise ValueError("Lost chronological learner state")
        left = r["memory"]["after"]
    if len({(c["id"], c["seed"]) for c in cards}) != len(cards) or len(
        {(c["id"], c["reply_seed"]) for c in cards}
    ) != len(cards):
        raise ValueError("Repeated opponent goal stream on a reused recording")
    seasons, scores = [], []
    for ix in range(0, len(cards), size):
        cohort = rows[ix : ix + size]
        sample = {r["shot"]["id"]: r["score"]["learner"] for r in cohort}
        if len(sample) != size:
            raise ValueError("Duplicate release within season")
        scores.append(sample)
        seasons.append(
            dict(
                games=size,
                arm=sum(sample.values()),
                opponent=sum(r["score"]["opponent"] for r in cohort),
                total_at_depth={
                    k: sum(s >= k for s in sample.values()) for k in DEPTHS
                },
                coverage=coverage(cohort),
            )
        )
    _write(
        out / "fresh-draw-revisits.json",
        dict(
            source=_hash(source),
            protocol=_hash(protocol),
            learner=key,
            seasons=seasons,
            consecutive=[transition(a, b) for a, b in zip(scores, scores[1:])],
            first_to_last=transition(scores[0], scores[-1]),
            interpretation=(
                "Recording identity is paired; the first far aim and later draws are new. "
                "A transition describes real later performance, including both gains and losses, "
                "and cannot isolate motor learning from different deliveries. Independent exams "
                "from pre- and post-practice checkpoints on identical draws test retention. "
                "Coverage uses projected x,z on the same receiving plane y=-1.53 m. "
                "Only bona fide delivered offers with a near bounce are denominators."
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("course", choices=COURSES)
    run(p.parse_args().course)
