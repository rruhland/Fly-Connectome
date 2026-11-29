"""Independently reconstruct all 192 memory updates from their achieved checkpoints."""

from collections import Counter

import numpy as np

from . import tt111_continual_retention as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_opportunity_map import projected_height
from .tt49_cumulative_memory import load_rows
from .tt116_validate_memory import read_bank
from .tt125_first_three import previous_states


def run():
    source = course.ROOT / "live.json.gz"
    played = _read(source)
    cards = _read(course.PLAN)["practice"]
    if len(played["rows"]) != 192 or cards != played["cards"]:
        raise ValueError("Need the entire assigned course")
    bank = load_rows(course.LAST)
    initial = course.LAST.with_suffix("").with_suffix(".npz")
    with np.load(initial) as f:
        serial = int(f["serial"])
    history, terminal, run_lengths = [], Counter(), Counter()
    for start in range(0, len(cards), 12):
        n = start + 12
        path = course.ROOT / (f"live-{n:02}.npz" if n < 192 else "live.npz")
        with np.load(path) as f:
            end = read_bank(f)
            if int(f["serial"]) != serial + n:
                raise ValueError("Wrong number of achieved games")
        block = played["rows"][start:n]
        if sum(1 for _ in previous_states(bank, end, block, serial + start)) != 12:
            raise ValueError("A point boundary is missing")
        history.append(
            dict(
                game=n,
                checkpoint=path.name,
                sha256=_hash(path),
                earned_fragments=sum(
                    r["planner"].get("credited_fragments", 0) for r in block
                ),
            )
        )
        bank = end
    for r in played["rows"]:
        if r["events"][-1]["kind"] != "point":
            raise ValueError("Unexpected cap on the ordinary course")
        e = r["events"][-1]
        end = r["placements"]["delivered"][-1] if r["placements"]["delivered"] else {}
        if e["winner"] == 1:
            terminal["opponent_lost"] += 1
        elif end.get("receive_line"):
            side = "center" if abs(end["receive_line"]["xyz"][0]) < 0.1 else "wing"
            height = "low" if projected_height(end["receive_line"]) < 1.0 else "other"
            terminal[
                (side + "_" + height + "_")
                + ("contact" if end.get("near_contact") else "untouched")
            ] += 1
        else:
            terminal["learner_lost_no_crossing"] += 1
        scores = r["score"]["learner"]
        for k, k2 in [(0, 1), (1, 5), (5, 15), (15, 30), (30, 100)]:
            if scores >= k:
                run_lengths[f"reached_{k}"] += 1
                run_lengths[f"reached_{k}_and_{k2}"] += int(scores >= k2)
    _write(
        course.ROOT / "carry-integrity.json",
        dict(
            source=_hash(source),
            initial=_hash(initial),
            initial_serial=serial,
            final_serial=serial + len(cards),
            boundaries=history,
            point_terminations=dict(terminal),
            lengths=dict(run_lengths),
        ),
    )


if __name__ == "__main__":
    run()
