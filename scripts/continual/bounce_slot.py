"""Predict idle encoder read times from the recent table camera clock."""
from statistics import median

import numpy as np

from .bounce_arrival import arrival


def forecast(stamps,*,paced=False):
    """Predict the next frame interval on a regular, quantized clock.

    A camera can deliver mostly short intervals and spend an extra clock
    interval every few frames. Infer the extra interval from the stream.
    With only one long gap, estimate recurrence from the nearest nominal
    20 or 30 FPS period. After two long gaps use the observed spacing.
    The paced variant tests spacing learned from archived host times.
    """
    gaps = np.diff(stamps)
    if len(gaps)<5:
        return None
    period = float(np.median(gaps))
    if not .028<period<.056:
        return None
    short = abs(gaps-period)<.0015
    if short.mean()<.72:
        return None
    period = float(np.median(gaps[short]))
    long = np.flatnonzero(~short)
    if not len(long):
        return period
    extra = gaps[long]-period
    tick = float(np.median(extra))
    if not .011<tick<.022 or np.max(abs(extra-tick))>.002:
        return None
    distance = len(gaps)-long[-1]
    if len(long)>1:
        counts = np.diff(long)
        interval = round(float(np.median(counts)))
        if np.max(abs(counts-interval))>1:
            return None
    else:
        frames = round(period/tick)
        nominal = {2:1/30,3:1/20}.get(frames)
        if nominal is None or abs(frames*tick-period)>.003:
            return None
        # The difference between consecutive stamp errors can exceed
        # the mean excess period. Average over the short exposures.
        step = float(gaps[short].mean())
        if not .0007<nominal-step<.0035:
            return None
        interval = round(tick/(nominal-step))
    # On the saved 16 ms clock, the ~30 Hz stream usually needs
    # the extra tick on the 13th frame. The ~20 Hz stream usually
    # needs it on the 8th. If the 8th was short, expect the 9th.
    if paced and abs(tick-.016)<.001:
        if abs(period-.032)<.001 and 11<=interval<=14:
            interval = 13
        elif abs(period-.048)<.001 and 7<=interval<=9:
            interval = 9 if distance==9 else 8
    if not 5<=interval<=17:
        return None
    return period+(tick if distance==interval else 0.)


def slot(now,history,*,method="adaptive"):
    """Plan only an idle interval. Never change the motor output rate."""
    base = arrival(now,history)
    if base is None:
        return None
    rows = history[-32:]
    if not all(r[2] for r in rows):
        return base
    stamps = [r[0] for r in rows]
    gap = forecast(stamps,paced=method=="paced")
    if gap is None:
        return base
    costs = [r[1]-r[0] for r in rows[-9:]]
    margin = .006 if method in ("phase","paced") else .004
    if method=="regular":
        gap = median(np.diff(stamps[-9:]))
    if method=="spread":
        center = median(costs)
        margin = float(np.clip(1.8*median(abs(x-center) for x in costs),.003,.006))
    elif method not in ("regular","adaptive","phase","paced"):
        raise ValueError("Unknown idle schedule")
    due = stamps[-1]+gap+median(costs)+margin-now
    if due<.012 and now-stamps[-1]<gap:
        due += median(np.diff(stamps[-9:]))
    if due>.042:
        due /= 2
    return float(np.clip(due,.022,.042))
