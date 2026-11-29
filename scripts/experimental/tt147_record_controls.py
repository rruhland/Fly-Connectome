"""Replay both counterfactuals to the 72-return point and find the first changed command."""

from . import tt147_learning_timescale as trial
from .tt4_transfer_trial import _hash, _read, _write
from .tt29_endurance import audit
from .tt39_rally_witness import witness
from .tt80_course_report import matched_subset


def certify():
    d = _read(trial.OUT)
    card, record = d["cards"][1], d["rows"][1]
    replay = _read(trial.ROOT / "boundary-frozen-game-002-72.json")
    if replay["own"] != record["score"]["learner"] or replay["own"] != 72:
        raise ValueError("Missing verified new record")
    out = {}
    for kind, path in (
        ("initial", trial.live.previous.ROOT / "ordinary-after-search.json.gz"),
        ("live", trial.live.ROOT / "assessment.json.gz"),
    ):
        comp = _read(path)
        row = comp["rows"][1]
        if card != comp["cards"][1] or d["ready"] != comp["ready"]:
            raise ValueError("Different release, opponent draw or body")
        if (row["memory"]["before"] == record["memory"]["before"]) != (kind == "live"):
            raise ValueError("Different learning comparison")
        first = next(
            i
            for i, (a, b) in enumerate(zip(record["actions"], row["actions"]))
            if a != b
        )
        prefix = [e for e in record["events"] if e["step"] <= first]
        if prefix != [e for e in row["events"] if e["step"] <= first]:
            raise ValueError("Divergence before changed command")
        own = audit(prefix, opening_side=1)["learner"]
        target = trial.ROOT / ("comparison-" + kind + ".json")
        witness(path, card["id"], target, False, 1)
        check = _read(target)
        if (
            check["own"] != row["score"]["learner"]
            or check["launches"] != 1
            or check["clearance"]["penetration_samples"]
        ):
            raise ValueError("Counterfactual failed full-body replay")
        out[kind] = dict(
            first_different_command=first,
            own_returns_before_divergence=own,
            own=check["own"],
            opponent=check["opponent"],
            samples=check["clearance"]["samples"],
            shared_arrivals=matched_subset([record], [row]),
            proof=_hash(target),
        )
    _write(trial.ROOT / "record-controls.json", out)


if __name__ == "__main__":
    certify()
