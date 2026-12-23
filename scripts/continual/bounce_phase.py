"""Predict next idle sampling time from completed camera processing times."""
import numpy as np


def interval(now,processing,margin=.006):
    """Target readback just after the next likely completed table frame."""
    regular = 1/30
    if len(processing)<5:
        return regular
    stamp,completed,_ = np.asarray(processing[-9:]).T
    if (not np.isfinite(now) or completed[-1]>now or now-completed[-1]>.065 or
            not np.isfinite(stamp).all() or not np.isfinite(completed).all() or
            np.any(completed<stamp) or np.any(completed-stamp>.065)):
        return regular
    period = np.median(np.diff(stamp))
    if not .028<period<.056:
        return regular
    after = stamp[-1]+np.median(completed-stamp)+margin-now
    # Skip phase targets too close for a fresh exchange. Subdivide long
    # camera periods to maintain regular feedback while still in hold.
    after = .019+(after-.019)%period
    if after>.042:
        after /= 2
    return float(np.clip(after,.021,.042))
