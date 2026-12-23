"""Estimate local paddle response and transverse rebound from a completed encounter."""
import numpy as np

from .bounce_outline import normal
from .bounce_plumb import descent, observe, transverse


def match(times,encoders,delay=.040):
    """Interpolate pitch and roll on the camera clock, without crossing gaps."""
    clock = np.array([t for t,_ in encoders])
    if len(clock)<2 or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):
        return None
    q = np.array([q[:5] for _,q in encoders])
    if q.shape!=(len(clock),5) or not np.isfinite(q).all():
        return None
    at = np.asarray(times)-delay
    i = np.clip(np.searchsorted(clock,at),1,len(clock)-1)
    keep = (at>=clock[0]) & (at<=clock[-1]) & (clock[i]-clock[i-1]<.075)
    return keep,np.column_stack([np.interp(at,clock,x) for x in (q[:,1:4].sum(1),q[:,4])])


def fit(x,y):
    """Robust complex slope taking joint displacements to optical tangent motion.

    The two columns of x are pitch and roll, the two of y point across
    the image and into it. A rotation and common scale share two parameters.
    """
    a,b = np.asarray(x,float).T
    c,d = np.asarray(y,float).T
    size = np.hypot(a,b)
    keep = (size>.012)&(size<.35)&np.isfinite(c)&np.isfinite(d)
    if keep.sum()<3 or np.max(size[keep])<.022:
        return None
    dot = np.column_stack([a*c+b*d,b*c-a*d])[keep]
    size = size[keep]
    sq = size**2
    initial = dot/sq[:,None]
    beta = np.median(initial,axis=0)
    for _ in range(4):
        err = np.linalg.norm(initial-beta,axis=1)*size
        # One degree is comparable to the scatter of actual held blade fits.
        w = np.minimum(1.,np.deg2rad(1.)/np.maximum(err,1.e-8))
        beta = (w@dot)/(w@sq)
    gain = np.linalg.norm(beta)
    err = np.linalg.norm(initial-beta,axis=1)*size
    if not .36<gain<1.75 or np.median(err)>.032:
        return None
    return dict(axis=beta/gain,gain=float(gain),pairs=len(size),
                residual=float(np.median(err)))


def coupling(rows,active,h,encoders,delay=.040):
    """Use pairs of visible normals and simultaneous measured angles."""
    views = [(t,normal(c,m)) for t,_,c,m in rows if active-.28<=t<=active+.98]
    views = [(t,n) for t,n in views if n is not None]
    if len(views)<4:
        return None
    ts,n = map(np.array,zip(*views))
    matched = match(ts,encoders,delay)
    if matched is None:
        return None
    keep,q = matched
    ts,n,q = ts[keep],n[keep],q[keep]
    if len(n)<4:
        return None
    base = np.median(n,axis=0)
    base /= np.linalg.norm(base)
    across = np.cross(base,h)
    if np.linalg.norm(across)<.1:
        return None
    across /= np.linalg.norm(across)
    xy = n@np.stack((np.cross(across,base),across)).T
    dt = ts[None,:]-ts[:,None]
    i,j = np.nonzero((dt>=.075)&(dt<=.36)&(ts[None,:]>=active+.06))
    return fit(q[j]-q[i],xy[j]-xy[i])


def transverse_speed(rows,line,active):
    """Estimate m/s over long chords to reduce sensitivity to a blurred low point."""
    seen = [(t,x[0],x[1]) for t,x,_,_ in rows if active-.055<=t<=active+.53
            and x is not None and 8.<x[2]<55.]
    radii = [np.sqrt(np.linalg.eigvalsh(m)[-1]) for t,_,_,m in rows
             if active-.32<=t<=active and valid_shape(m)]
    if len(seen)<4 or not radii or not 45.<np.median(radii)<150.:
        return None
    scale = np.median(radii)/.076
    t,x,y = np.array(seen).T
    if np.any(np.diff(t)<=0):
        return None
    for i in range(1,len(t)-2):
        if t[i]>active+.22:
            break
        if y[i]-y[i-1]<4. or y[i+1]>y[i]-5.:
            continue
        end = i+1
        # End at the next low point, with a fixed cap for lost marks.
        while end+1<len(t) and t[end+1]-t[i]<=.32 and t[end+1]-t[end]<.12:
            if y[end]-y[end+1]>6. and y[end]-min(y[i:end])>.035*scale:
                break
            end += 1
        if end-i<2 or y[i]-min(y[i:end+1])<.025*scale:
            return None
        z = (x-line[0]*y)[i:end+1]/scale
        u = t[i:end+1]
        dt = u[:,None]-u
        pairs = dt>=max(.075,.4*(u[-1]-u[0]))
        if not pairs.any():
            return None
        rates = (z[:,None]-z)[pairs]/dt[pairs]
        v = float(np.median(rates))
        if abs(v)<.8:
            return v
        return None
    return None


def valid_shape(m):
    return (m is not None and np.shape(m)==(2,2) and np.isfinite(m).all()
            and max(m[0][0],m[1][1])>0.)


def estimate(rows,active,encoders,*,motion=True,flight=True):
    m = observe(rows,active,encoders)
    if m is None:
        return None
    line = descent([(t,x) for t,x,_,_ in rows],active)
    if motion:
        measured = coupling(rows,active,transverse(line),encoders)
        if measured is not None:
            m["axis"] = measured["axis"]
            m["coupling"] = measured
    if flight:
        v = transverse_speed(rows,line,active)
        if v is not None:
            m["drift"] = v/3.  # Same nominal impact impulse as the short-rise estimate.
            m["arc"] = True
    return m


def report(record):
    """Read an ordinary completed Ready record. No reference pose or motor output."""
    shapes = dict(record.get("table_outlines",()))
    active = record["active"]
    if active is None or not shapes:
        return None
    rows = [(s["stamp"],m[1],m[0],shapes.get(s["stamp"]))
            for s,m in zip(record["samples"],record["marks"],strict=True)
            if active-.45<=s["stamp"]<=active+.98]
    enc = [(r["sampled"],r["q"]) for r in record["exchanges"]
           if active-.45<=r["sampled"]<=active+1.]
    line = descent([(t,x) for t,x,_,_ in rows],active)
    # Without a reliable fall only the image horizontal is available.
    # It can still test the camera/encoder relation, never a leveling command.
    h = transverse(line) if line is not None else np.array([1.,0.,0.])
    measured = coupling(rows,active,h,enc)
    flight = transverse_speed(rows,line,active) if line is not None else None
    result = dict(reference="descent" if line is not None else "image",
                  outlines=sum(m is not None for _,_,_,m in rows),
                  transverse_mm_s=None if flight is None else round(1000*flight),
                  response=None)
    if measured is not None:
        result["response"] = dict(pitch_roll=measured["axis"].round(5).tolist(),
                                  gain=round(measured["gain"],4),pairs=measured["pairs"],
                                  assumed_lag_ms=40,
                                  residual_deg=round(float(np.rad2deg(measured["residual"])),3))
    return result
