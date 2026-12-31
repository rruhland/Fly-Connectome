"""CL1994. Differences between unoccupied views, independent of a target label."""
from math import asin

import numpy as np

from .ready_orientation import Reading, MISSING, bearing
from .ready_orientation_gravity import relative


def change(a,b,body_turn=0.):
    if not (a.present and b.present):
        return MISSING
    return Reading(b.tilt-a.tilt-body_turn,float(np.hypot(a.sigma,b.sigma)),True)


def wrist_change(a,b):
    """The same gripper-fixed lens sees changes of tool orientation."""
    if a is None or b is None:
        return MISSING
    return Reading(asin(b.normal[2])-asin(a.normal[2]),.012,True)


def resolve(first,delta):
    """Transfer an earlier measured orientation, with uncertainty."""
    if not first.present or not delta.present:
        return MISSING
    return Reading(first.tilt+delta.tilt,float(np.hypot(first.sigma,delta.sigma)),True)


def side_changes(before,after,a,b,body_turn=0.):
    if a is None or b is None:
        return MISSING, MISSING
    plain = Reading(bearing(b)-bearing(a)-body_turn,.014,True)
    r = relative(before,after,a,b)
    shifted = Reading(r.tilt-body_turn,r.sigma,True) if r.present else MISSING
    return plain,shifted
