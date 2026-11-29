"""Separate a failed feeding launch from a missed return by the reactive far paddle."""

from collections import Counter
from pathlib import Path

from .tt4_transfer_trial import _hash, _read, _write
from . import tt200_new_recorded_flights as flights


def summarize(path):
    doc = _read(path)
    if len(doc["rows"]) != len(doc["cards"]):
        raise ValueError("Incomplete game course")
    counts = Counter()
    for row in doc["rows"]:
        legs = row["placements"]["delivered"]
        opening = bool(legs and legs[0].get("near_bounce"))
        if opening:
            counts["legal_far_opening"] += 1
        else:
            # No scored near-player stroke can precede the far player's opening.
            # The referee registers a legal feed as a near-side score event,
            # then the game's own-return scorer excludes this external launch.
            legal_feed = any(
                e["kind"] == "legal_return" and e["side"] == 1 for e in row["events"]
            )
            key = (
                "legal_feed_without_far_answer" if legal_feed else "initial_feed_fault"
            )
            counts[key] += 1
        paid = 0
        answers = 0
        for j, leg in enumerate(legs):
            if leg.get("near_landed"):
                paid += 1
                answers += int(
                    j + 1 < len(legs) and bool(legs[j + 1].get("near_bounce"))
                )
        if (
            paid != row["score"]["learner"]
            or int(opening) + answers != row["score"]["opponent"]
        ):
            raise ValueError(
                "Opening, return and reply events do not reconstruct both scores"
            )
        counts["arm_legal"] += paid
        counts["far_answered_arm"] += answers
    return dict(games=len(doc["rows"]), source=_hash(path), outcomes=counts)


def main():
    paths = {
        "ordinary": flights.training.ROOT / "live.json.gz",
        "delayed": flights.training.stable.ROOT / "stable.json.gz",
        "wider_openings": flights.ROOT / "live.json.gz",
        "reuse_held": Path("artifacts/tt207_reuse_retention/reuse.json.gz"),
    }
    _write(
        flights.ROOT / "partner-answers.json",
        {k: summarize(p) for k, p in paths.items()},
    )


if __name__ == "__main__":
    main()
