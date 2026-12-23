"""Reduce new lift as the encoders leave the initial loaded pitch."""
import numpy as np

from .bounce_pitch import PITCH


def taper(body,ref,action,mode):
    """The existing learner decides the sign. Keep every lowering increment."""
    if body.measured is None:
        raise ValueError("Missing current feedback")
    measured = -body.measured
    if mode=="target":
        measured = -np.degrees((ref-body.home)[PITCH])
    if mode=="axis":
        lift = measured*3
    else:
        lift = np.sum(measured)
    if mode=="fixed":
        factor = .4
    else:
        start = {"early":0.,"late":3.}.get(mode,1.5)
        factor = np.clip(1.-(lift-start)/2.,.0 if mode=="stop" else .15,1.)
    out = action.copy()
    out[PITCH] = np.maximum(out[PITCH],out[PITCH]*factor)
    return out
