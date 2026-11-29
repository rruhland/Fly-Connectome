"""Verify native outcomes of the acquired response and its ordinary-transfer test."""

from pathlib import Path
import argparse
import numpy as np
from . import tt132_sensor_action_recall as run
from .tt39_rally_witness import witness
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize, paired_delta
from .tt80_course_report import matched_subset


def verify():
    d = _read(run.SEQUENCE)
    item = d["rows"][0]
    c = item["card"]
    _, _, ready, _ = run.settings()
    native = {}
    for mode, arm in item["arms"].items():
        file = run.ROOT / (mode + "-source.json.gz")
        path = run.ROOT / (mode + "-replay.json")
        _write(
            file,
            dict(
                ready=ready.tolist(),
                cards=[c],
                rows=[arm["result"]],
                plan=_hash(run.SEQ_PLAN),
            ),
        )
        witness(file, c["id"], path, False, 0)
        proof = _read(path)
        if proof["launches"] != 1 or proof["clearance"]["penetration_samples"]:
            raise ValueError("Invalid physical replay")
        native[mode] = dict(
            score=arm["result"]["score"]["learner"],
            far=arm["result"]["score"]["opponent"],
            proof=_hash(path),
            samples=proof["clearance"]["samples"],
        )
    teacher = _read(run.pilot.OUT)["rows"][0]["arms"]["regulation"]
    for arm in item["arms"].values():
        r = arm["result"]
        if not all(
            run.pilot.same_trace(
                r["placements"]["delivered"][1][key],
                teacher["placements"]["delivered"][1][key],
            )
            for key in ("far_contact", "near_bounce")
        ):
            raise ValueError("Different physical incoming")
    for mode in ("aligned", "shuffled"):
        r = item["arms"][mode]["result"]
        native[mode]["matches_teacher_return"] = all(
            run.pilot.same_trace(
                r["placements"]["delivered"][2][key],
                teacher["placements"]["delivered"][2][key],
            )
            for key in ("far_contact", "near_bounce")
        )
        native[mode]["commands_copied"] = len(item["arms"][mode]["used"])
        native[mode]["first_command_different_from_ordinary"] = next(
            (
                t
                for t, (u, v) in enumerate(
                    zip(r["actions"], item["arms"]["ordinary"]["result"]["actions"])
                )
                if u != v
            ),
            None,
        )
    _write(run.ROOT / "exact.json", native)


def report():
    d = _read(run.SEQUENCE)
    expected = _read(run.PLAN)["games"]
    if (
        len(d["rows"]) != 13
        or [r["card"] for r in d["rows"]] != expected
        or not d["exact_repair"]
    ):
        raise ValueError("Complete preassigned twelve fresh redraws required")
    rows = d["rows"][1:]
    arms = {
        mode: [x["arms"][mode]["result"] for x in rows]
        for mode in ("ordinary", "aligned")
    }
    results = {k: summarize(expected[1:], v) for k, v in arms.items()}
    change = paired_delta(
        [
            b["score"]["learner"] - a["score"]["learner"]
            for a, b in zip(*arms.values(), strict=True)
        ]
    )
    offers = matched_subset(*arms.values())
    use = []
    for row in rows:
        active = row["arms"]["aligned"]
        ticks = [u["tick"] for u in active["used"]]
        use.append(
            dict(
                reply_seed=row["card"]["reply_seed"],
                used_controls=len(ticks),
                earliest=min(ticks, default=None),
                matched=row["matched"],
                score={
                    k: r["result"]["score"]["learner"] for k, r in row["arms"].items()
                },
            )
        )
    _write(
        run.ROOT / "transfer.json",
        dict(
            course=_hash(run.SEQUENCE),
            groups=results,
            change=change,
            shared_offers=offers,
            assignments=use,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("verify", "report"))
    {"verify": verify, "report": report}[p.parse_args().stage]()
