"""Post-attempt encoder motion near the first predicted desk crossing."""
import numpy as np


def crossing(approach,sync,active,rows,terminal,arm):
    """Blend neither targets nor contact events into the measured trajectory.

    This is a finite-window velocity at the *starting plane* arrival from
    the camera track. The actual contact can be earlier or absent.
    """
    if active is None or not approach or approach["fall_ms"] is None:
        return None
    period = approach["period_ms"]
    if period is None or not 16<=period<=65:
        return None
    delay = sync["delay_ms"] if sync else 1.25*period
    when = approach["fall_ms"]-delay
    if not 0<=when<=200:
        return None
    points = [r for r in rows if -.15<=r["sampled"]-active<=.31]
    if terminal and points and terminal["sampled"]>points[-1]["sampled"] and terminal["sampled"]-active<=.31:
        points.append(terminal)
    times = np.array([1000*(r["sampled"]-active) for r in points])
    if len(times)<5 or np.any((np.diff(times)<16-1.e-6)|(np.diff(times)>55+1.e-6)):
        return None
    home = times<=0.
    span = 15 if sync else 30
    if home.sum()<3 or times[0]>when-span-33 or times[-1]<when+span+33:
        return None
    q = np.array([r["q"][:5] for r in points])
    if not np.isfinite(q).all() or np.any(abs(np.diff(q,axis=0))>np.deg2rad(6.)):
        return None
    z = 1000.*arm.pose(q)[:,2]
    if not np.isfinite(z).all() or np.ptp(z[home])>5.:
        return None
    z -= np.median(z[home])
    def rate(t):
        return (np.interp(t+33,times,z)-np.interp(t-33,times,z))/.066
    # Sweep the assumed lag across an explicit sensitivity range. Include
    # every knot of the piecewise linear velocity interpolation.
    knots = np.r_[times-33,times+33,when-span,when+span]
    speeds = rate(knots[abs(knots-when)<=span])
    heights = np.interp(np.r_[when-span,times[abs(times-when)<=span],when+span],times,z)
    return dict(crossing_ms=round(when),delay_source="blade" if sync else "period",
                variation_ms=span,speed_mm_s=round(float(rate(when))),
                range_mm_s=[round(float(speeds.min())),round(float(speeds.max()))],
                lift_range_mm=[round(float(heights.min()),1),round(float(heights.max()),1)],
                lift_mm=round(float(np.interp(when,times,z)),1))
