"""CL1966. Online preparation against a visibly turning racket."""
import numpy as np

from . import posture_reserve_prior as legacy, rally_pursuit as urgent


def turn(origin,reference,packets,limits,remaining,side):
    return legacy.move(origin,reference,limits,.55*side,remaining,packets)


def stroke(model,ready,ref,side,forecast,base,limits):
    # Ordinary path keeps its own future revisions. Its withdrawal uses only
    # the next ordinary command. No later gain enters the early choice.
    gap = ref-ready
    valid = urgent.low(forecast) and side*forecast[0]>0
    if valid:
        drive = legacy.policy.approach(model.code(forecast),ref,limits)
        return drive,drive,True
    return (legacy.policy.rejoin(base,gap,forecast,limits),urgent.join(base,gap,limits[0]),False)
