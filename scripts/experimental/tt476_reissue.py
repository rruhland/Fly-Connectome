"""Reissue one teacher demonstration with the independent native referee and CAD audit."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt462_streak_witness as witness
from . import tt463_reactive_repair as opponent
from .tt4_transfer_trial import _hash, _read, _write

SOURCE = Path("artifacts/tt476_teacher_capacity")
ROOT = Path("artifacts/tt476_teacher_witness")


def verify(path):
    source = _read(path)
    record = source["record"]
    card = record["placements"]["card"]
    plan = _read(SOURCE / "protocol.json")
    if card != plan["assessment"][card["index"]] or source["plan"] != _hash(SOURCE / "protocol.json"):
        raise ValueError("Point differs from the sealed assignment")
    signed = dict(record, card=card)
    with witness.court(plan["ready"]) as (arena, clearance), opponent.enabled([]):
        proof = witness.replay_point(arena, clearance, signed, source["role"])
    if not proof["clearance"]["clear"] or proof["stats"]["near"] != source["summary"]["legal"]:
        raise ValueError("Teacher count or arm clearance failed independent replay")
    replies = record["placements"]["delivered"][1:]
    if len(replies) != proof["stats"]["answered"]:
        raise ValueError("Earned physical reply count differs from referee")
    bounces = np.array([leg["near_bounce"]["location"] for leg in replies])
    speeds = [np.linalg.norm(leg["receive_line"]["velocity"]) for leg in replies if leg["receive_line"]]
    return dict(source=str(path), source_sha256=_hash(path), proof=proof, earned_replies=len(replies),
                lanes=dict(Counter(leg["observed_lane"] for leg in replies)),
                landing_x_m=[min(bounces[:, 0]), max(bounces[:, 0])],
                landing_y_m=[min(bounces[:, 1]), max(bounces[:, 1])],
                median_lateral_change_m=float(np.median(np.abs(np.diff(bounces[:, 0])))),
                actual_receive_line_speed_range_mps=[min(speeds), max(speeds)], observed_speeds=len(speeds))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, help="Zero-based assigned point in the sealed cohort")
    idx = parser.parse_args().index
    if not 0 <= idx < len(_read(SOURCE / "protocol.json")["assessment"]):
        parser.error("Point index outside the sealed assignment")
    point = f"{idx:03d}"
    result = verify(SOURCE / "teacher" / f"{point}.json.gz")
    _write(ROOT / f"reissue-{point}.json", result)
