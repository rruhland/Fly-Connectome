"""Estimate the table image delay relative to measured paddle motion after a drop."""
import numpy as np


def reversal(z,threshold=6.):
    """Require a resolved change of direction, in either order."""
    left = np.minimum.accumulate(z)
    right = np.minimum.accumulate(z[::-1])[::-1]
    return bool(np.any(z-np.maximum(left,right)>=threshold))


def align(times,height,stamps,visible,*,strict=True):
    """Fit a time shift and local scale from overlapping vertical paths in mm.

    The first sample at time zero precedes the first active output. Include
    held samples before zero. Compare identical frames at every candidate lag.
    """
    t,z,s,y = [np.asarray(v,float) for v in (times,height,stamps,visible)]
    if (t.ndim!=1 or s.ndim!=1 or z.shape!=t.shape or y.shape!=s.shape
            or not all(np.isfinite(v).all() for v in (t,z,s,y))
            or np.any(np.diff(t)<=0) or np.any(np.diff(s)<=0)):
        raise ValueError("Expected increasing clocks and finite heights")
    base = (t>=-.20)&(t<=0.)
    rest = (s>=-.20)&(s<=0.)
    if base.sum()<3 or rest.sum()<3:
        return None
    z = z-np.median(z[base])
    y = y-np.median(y[rest])
    keep = (s>0.)&(s<=t[-1])&(s>=t[0]+.10)
    if (keep.sum()<7 or np.ptp(z[base])>5. or np.ptp(y[rest])>6.
            or np.max(np.diff(t))>.065):
        return None
    s,y = s[keep],y[keep]
    if np.ptp(z)<9. or np.ptp(y)<9.:
        return None
    if strict and not (reversal(z) or reversal(-z)):
        return None
    lag = np.arange(51)*.002
    path = np.interp(s[None,:]-lag[:,None],t,z)
    # Prior equivalent to one 10 mm excursion at the nominal scale.
    w = 1.
    for _ in range(3):
        scale = (100.+(w*path*y).sum(axis=1))/(100.+(w*path**2).sum(axis=1))
        error = abs(path*np.clip(scale,.5,1.6)[:,None]-y)
        w = np.minimum(1.,3./np.maximum(.01,error))
    loss = np.minimum(error,6.).mean(axis=1)
    i = int(loss.argmin())
    band = lag[loss<=loss[i]+.25]
    if strict and (band[0]==0. or band[-1]==lag[-1] or np.ptp(band)>.0301):
        return None
    if (np.ptp(band)>.0401 or not .60<=scale[i]<=1.45 or
            loss[i]>2.8 or (error[i]<4.).mean()<.75):
        return None
    return dict(delay_ms=round(1000*lag[i]),scale=round(float(scale[i]),3),
                frames=len(s),width_ms=round(1000*np.ptp(band)),
                median_error_mm=round(float(np.median(error[i])),2))


def registration(samples,marks,active,blade,exchanges,terminal,arm,*,strict=True):
    """Use only measured joints and registered blade centers, never targets."""
    if active is None or not 45.<blade[2]<178.:
        return None
    rows = [r for r in exchanges if r["sampled"]>=active-.25]
    if terminal and rows and terminal["sampled"]>rows[-1]["sampled"]:
        rows.append(terminal)
    seen = [(s["stamp"]-active,(blade[1]-m[0][1])*76./blade[2])
            for s,m in zip(samples,marks,strict=True) if m[0] is not None and s["stamp"]>=active-.20]
    if len(rows)<8 or not seen:
        return None
    times = [r["sampled"]-active for r in rows]
    height = 1000*arm.pose(np.asarray([r["q"][:5] for r in rows]))[:,2]
    stamps,visible = zip(*seen)
    return align(times,height,stamps,visible,strict=strict)
