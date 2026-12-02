"""Measure an outgoing ball in stereo without estimating time of paddle contact."""
import numpy as np

PLANES = (-1.05, -.65)


def crossings(samples, planes=PLANES, max_gap=4):
    """Interpolate (control clock, lateral position, height) on a forward transit."""
    result = [None] * len(planes)
    for (t0,p0),(t1,p1) in zip(samples,samples[1:]):
        if t1 <= t0 or t1-t0 > max_gap or p1[1]<=p0[1]:
            continue
        for k,y in enumerate(planes):
            if result[k] is None and p0[1]<=y<=p1[1]:
                fraction=(y-p0[1])/(p1[1]-p0[1])
                q=p0+fraction*(p1-p0)
                result[k]=[float(t0+fraction*(t1-t0)),float(q[0]),float(q[2])]
    return result


def describe(samples, cue_tick, planes=PLANES):
    """Use only (60 Hz tick, public stereo XYZ or None) after the observed approach cue.

    Missing crossings remain None. A lower-bound travel distance describes an observed
    reversal that fell short. It is not a referee award or a named collision outcome.
    """
    points=[(t,np.asarray(p,dtype=float)) for t,p in samples
            if cue_tick<=t<=cue_tick+65 and p is not None and np.all(np.isfinite(p))]
    view=dict(status='insufficient_visibility',clock=None,crossings=[None]*len(planes),observed_forward_m=None)
    for j in range(1,len(points)-1):
        t0,p0=points[j-1];t1,p1=points[j];t2,p2=points[j+1]
        if t1>cue_tick+33:
            break
        if not (max(t1-t0,t2-t1)<=4 and p0[1]<-.76 and p1[1]-p0[1]>.012 and p2[1]-p1[1]>.012
                and p2[1]-p0[1]>.055):
            continue
        # Discard the first leg of the apparent turn: it can straddle physical contact.
        outward=[points[j],points[j+1]]
        for t,p in points[j+2:]:
            last_t,last_p=outward[-1]
            if t-last_t>6 or p[1]<last_p[1]-.018 or last_p[1]>.05:
                break
            outward.append((t,p))
        seen=crossings(outward,planes)
        return dict(status='observed_outward',clock=t1,crossings=seen,
                    observed_forward_m=float(max(p[1] for _,p in outward)-p1[1]))
    if len(points)>=4:
        view['status']='no_confirmed_outward'
    return view
