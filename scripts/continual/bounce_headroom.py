"""Limit extra requested lift to what a pitch joint can use over its delay."""
import numpy as np

from .bounce_body import vector
from .bounce_pitch import PITCH


def allowance(body,mode="carry"):
    """Estimated dead travel plus travel until the next target can arrive, degrees."""
    if mode in ("one","two","three"):
        return np.full(3,float(("one","two","three").index(mode)+1))
    if mode in ("small","medium"):
        return np.full(3,.7 if mode=="small" else 1.3)
    if mode not in ("carry","local","swap","opposite","breakaway","reverse","responsive"):
        raise ValueError("Unknown headroom model")
    loss = body.loss if mode=="local" else body.preference()
    weights = np.exp(-(loss-loss.min(axis=0))/.32)
    speed = 34.-body.speed if mode=="opposite" else body.speed
    travel = body.slack+speed*((body.delay+3)/90)
    if mode=="breakaway":
        travel = .62+body.slack
    if mode=="reverse":
        travel = 1.37-body.slack
    if mode=="responsive":
        travel = .85+body.slack-.5*(body.speed>12)
    room = (travel*weights).sum(axis=0)/weights.sum(axis=0)
    return np.roll(room,1) if mode=="swap" else room


def restrict(body,reference,action,stride,mode="carry"):
    """Only shorten new upward increments. Never force reversal or catch-up."""
    result = vector(action)
    if body.measured is None:
        raise ValueError("Missing current feedback")
    gap = body.measured-np.degrees((vector(reference)-body.home)[PITCH])
    room = np.maximum(0.,allowance(body,mode)-gap)
    result[PITCH] = np.maximum(result[PITCH],-np.radians(room)/stride[PITCH])
    return result


def unload(body,reference,action,stride,mode="balance"):
    """Wind back outstanding upward targets after a measured ball rise.

    Never lower the target past the starting reference. The additional
    adjustment can only unwind a previously accepted lift.
    """
    result = vector(action)
    target = np.degrees((vector(reference)-body.home)[PITCH])
    if mode=="balance":
        keep = np.full(3,1.)
    elif mode=="home":
        keep = np.zeros(3)
    elif mode=="pending":
        keep = np.maximum(0.,-body.measured)
    elif mode=="learned":
        keep = np.maximum(0.,-body.measured)-body.forecasts(reference,3)["retained"]
        keep = np.clip(keep,0.,2.)
    elif mode=="partial":
        keep = np.maximum(0.,-target*.6)
    else:
        raise ValueError("Unknown unload rule")
    correction = np.clip(-target-keep,0.,1.75)
    change = np.minimum(.8,np.radians(correction)/stride[PITCH])
    result[PITCH] = np.where(target<0.,np.maximum(result[PITCH],change),result[PITCH])
    return result
