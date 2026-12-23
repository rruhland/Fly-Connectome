"""Schedule a held readback from completed image history only."""
import numpy as np


def arrival(now,history,*,margin=.006,regular=True):
    """Return the desired interval to the next encoder sample, or None.

    Estimate the short period of the table stream and allow enough time
    for processing. Use two readbacks across a long frame gap. The next
    sample after an occasional skipped frame should use the later stamp.
    """
    if len(history)<5:
        return None
    stamps,ends,native = np.asarray(history[-9:],float).T
    costs = ends-stamps
    gaps = np.diff(stamps)
    if (not np.isfinite(now) or not np.all(native==1) or
            not np.isfinite(costs).all() or not 0<=now-ends[-1]<.064
            or costs.min()<0. or costs.max()>.035 or np.any(ends>now)
            or gaps.min()<.015 or gaps.max()>.09):
        return None
    period = float(np.median(gaps))
    if not .028<period<.056:
        return None
    # Ignore isolated long gaps, but require two thirds of the recent
    # periods to predict arrival within a quarter of the normal margin.
    if regular and 3*np.count_nonzero(abs(gaps-period)<=.0015)<2*len(gaps):
        return None
    after = stamps[-1]+period+np.median(costs)+margin-now
    # Skip an imminent completion if still inside the usual frame
    # period. If already overdue, read again at the short interval.
    if after<.012 and now-stamps[-1]<period:
        after += period
    if after>.042:
        after /= 2
    return float(np.clip(after,.022,.042))
