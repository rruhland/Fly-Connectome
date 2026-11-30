"""Compare frozen play at a long-course checkpoint to the same held games at entrance."""

import argparse

from . import tt216_long_online_course as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import records, summarize
from .tt179_generalization_curve import coverage


def measure(age):
    p = _read(course.PLAN)
    cards = p["assessment"]
    path = course.ROOT / f"exam{age}.json.gz"
    acquired = course.ROOT / f"live-{age:02}.json.gz"
    source = course.transfer.ROOT / "reuse.json.gz"
    before, after = (course.base.course.rows(w, cards, True) for w in (source, path))
    d = _read(acquired)
    if (
        len(d["rows"]) != age
        or d["rows"][-1]["memory"]["after"] != after[0]["memory"]["before"]
        or _read(path)["carry_sha256"] != _hash(acquired)
        or course.base.examples(after)
    ):
        raise ValueError("Held exam did not use the frozen attained state")
    records(path, course.PLAN, "assessment")
    _write(
        course.ROOT / f"held-age-{age}.json",
        dict(
            through=age,
            exam=_hash(path),
            motor=_hash(acquired.with_suffix("").with_suffix(".npz")),
            bank=_hash(course.ROOT / f"reuse-{age:02}.json"),
            entrance=summarize(cards, before),
            attained=summarize(cards, after),
            measures={
                name: coverage(rows)
                for name, rows in (("entrance", before), ("attained", after))
            },
            paired=course.base.course.campaign.compare(cards, before, after),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("age", type=int, choices=(72, 216))
    measure(p.parse_args().age)
