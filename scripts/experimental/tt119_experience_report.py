"""Evaluate transfer from short or long genuine rallies at the same motor-memory dose."""

import argparse

from . import tt119_short_experience as experiment
from .tt4_transfer_trial import _read, _write
from .tt66_memory_report import compare
from .tt80_course_report import matched_subset
from .tt111_course_report import summarize


def report(deck):
    if deck == "practice":
        files = dict(
            original=experiment.trial.ROOT / "before.json.gz",
            full=experiment.trial.ROOT / "after.json.gz",
        )
    else:
        files = dict(original=experiment.ROOT / "assessment-original.json.gz")
    for k in ("long", "short"):
        files[k] = experiment.ROOT / f"{deck}-{k}.json.gz"
    result = compare(files, 24)
    cards = _read(experiment.PLAN)[deck]
    rows = {}
    for k, path in files.items():
        doc = _read(path)
        rows[k] = doc["rows"]
        if (
            doc["cards"] != cards
            or len(rows[k]) != 24
            or any(
                r["memory"]["before"] != r["memory"]["after"]
                or r["memory"]["before"] != rows[k][0]["memory"]["before"]
                for r in rows[k]
            )
        ):
            raise ValueError("Unmatched or changing assessment")
        result["groups"][k].update(summarize(cards, rows[k]))
    result["matched"] = {
        k: matched_subset(rows[k], rows["short"]) for k in files if k != "short"
    }
    result["advance"] = any(
        p["total"] >= 12 and p["better"] > p["worse"]
        for k in ("short_minus_original", "short_minus_long")
        if (p := result["pairs"][k])
    )
    result["scores"] = [
        dict(id=c["id"], **{k: r[i]["score"]["learner"] for k, r in rows.items()})
        for i, c in enumerate(cards)
    ]
    _write(experiment.ROOT / (deck + "-comparison.json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deck", choices=("practice", "assessment"))
    report(p.parse_args().deck)
