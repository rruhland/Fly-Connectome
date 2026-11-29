"""Measure what the newly learned movements do from identical attained rally states."""

from collections import defaultdict

from . import tt115_earned_state as assay
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt80_course_report import matched_subset


def report():
    plan = _read(assay.PLAN)
    d = _read(assay.DATA)
    if (
        d["plan"] != _hash(assay.PLAN)
        or [r["case"] for r in d["rows"]] != plan["cases"]
    ):
        raise ValueError("Incomplete or changed prefix and draw assignments")
    strata = defaultdict(list)
    overall = []
    for row in d["rows"]:
        case = row["case"]
        a, b = row["retained"], row["restored"]
        t = a["switch"]["tick"]
        if (
            a["switch"] != b["switch"]
            or a["actions"][: t + 1] != b["actions"][: t + 1]
            or a["memory"]["before"] != b["memory"]["before"]
        ):
            raise ValueError("Unmatched attained state")
        for v in (a, b):
            source = [e for e in v["events"] if e["step"] <= t + 1]
            if (
                digest_json(source) != a["switch"]["prefix_event_sha256"]
                or audit(v["events"], opening_side=1) != v["score"]
            ):
                raise ValueError(
                    "Physical prefix or independently recounted score differs"
                )
        if (
            a["memory"]["after"] != a["switch"]["earned"]
            or b["memory"]["after"] != b["memory"]["before"]
        ):
            raise ValueError("Future updates changed frozen branches")
        diff = next(
            (i for i, (u, v) in enumerate(zip(a["actions"], b["actions"])) if u != v),
            None,
        )
        offers = matched_subset([b], [a])
        result = dict(
            release=case["card"]["id"],
            at=case["at"],
            seed=case["seed"],
            retained=a["additional"],
            restored=b["additional"],
            retained_cap=a["at_horizon"],
            restored_cap=b["at_horizon"],
            first_different_control_after_switch=None if diff is None else diff - t,
            earned_prefix=a["switch"]["earned"],
            identical_incomings=offers,
        )
        strata[case["card"]["id"], case["at"]].append(result)
        overall.append(result)

    def summary(rows):
        ea = [r["retained"] for r in rows]
        ba = [r["restored"] for r in rows]
        return dict(
            pairs=len(rows),
            retained=sum(ea),
            restored=sum(ba),
            stayed_to_horizon_retained=sum(x == assay.HORIZON for x in ea),
            stayed_to_horizon_restored=sum(x == assay.HORIZON for x in ba),
            improved=sum(x > y for x, y in zip(ea, ba)),
            shortened=sum(x < y for x, y in zip(ea, ba)),
            tied=sum(x == y for x, y in zip(ea, ba)),
        )

    _write(
        assay.ROOT / "paired-results.json",
        dict(
            total=summary(overall),
            by_attained_state=[
                dict(release=i, at=n, **summary(v)) for (i, n), v in strata.items()
            ],
            pairs=overall,
            source_sha256=_hash(assay.DATA),
        ),
    )


if __name__ == "__main__":
    report()
