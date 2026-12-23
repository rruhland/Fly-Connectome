"""Condition the next lift on the fraction of the first goal actually reached."""
import numpy as np

from .bounce_pitch import PITCH, response


def update(previous,rows,active):
    """Filter the early pitch response once per attempt in a single Ready pose.

    The old absolute travel score penalized bigger commands even at the
    same response ratio. Compare with the acknowledged opening, using the
    same sample and signed encoder displacement as the logged travel. Skip
    weak or delayed openings and never pair readings across a verified gap.
    """
    if not 0.<=previous<=1.:
        raise ValueError("Invalid pitch weight")
    previous = min(previous,.5)  # Also bound a legacy full-range prior.
    if active is None:
        return previous
    start = []
    for row in rows:
        if "verified_gap" in row:
            break
        if row["sampled"]>=active:
            start.append(row)
            if row["sampled"]-active>=.083:
                break
    if not start or start[0]["sampled"]!=active or not start[0]["wrote"]:
        return previous
    opening = start[0]
    demand = -np.degrees(np.subtract(opening["issued"][PITCH],opening["ref"][PITCH])).sum()
    if not np.isfinite(demand) or demand<1.:
        return previous
    travel = response(start,active)
    if travel is None:
        return previous
    # Reserve at least half the graded wrist allowance even when repeated
    # samples show most of the step is complete by 100 ms. One trial can
    # change the weight by at most 1/8 of the original full range.
    target = float(np.clip(travel/demand-.25,0.,.5))
    return previous+.25*(target-previous)
