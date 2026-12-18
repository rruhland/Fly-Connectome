"""CL583. Compare constant velocity and free fall from timestamped bearing rays."""
import numpy as np


def fit(times,rays):
    """Fit initial position and velocity using perpendicular distance to each ray."""
    t = np.asarray(times)
    z = np.asarray(rays)
    if (t.shape!=(8,) or z.shape!=(8,2,3) or not np.isfinite(t).all() or
            not np.isfinite(z).all() or np.any(np.diff(t.reshape(4,2),axis=0)<=0)):
        raise ValueError('Expected four time-ordered pairs of rays')
    eye,n = z[:,0,:],z[:,1,:]
    if np.max(abs(np.linalg.norm(n,axis=1)-1))>1.e-6:
        raise ValueError('Unnormalized bearing')
    span = np.ptp(t)
    t = (t-t.min())[:,None]
    projection = np.eye(3)-n[:,:,None]*n[:,None,:]
    a = np.concatenate([projection,projection*t[:,:,None]/span],axis=-1).reshape(-1,6)
    gravity = t**2*np.array([0.,0.,-4.905])
    rhs = np.stack([eye,eye-gravity],axis=2)
    b = (projection@rhs).reshape(-1,2)
    theta,_,rank,s = np.linalg.lstsq(a,b,rcond=None)
    if rank<6 or s[0]>1000*s[-1]:
        return dict(reason='geometry')
    miss = np.linalg.norm((a@theta-b).reshape(-1,3,2),axis=1)*1000
    depth = theta[:3,1]+t/span*theta[3:,1]+gravity-eye
    rms = np.sqrt((miss*miss).mean(0))
    return dict(linear=float(rms[0]),gravity=float(rms[1]),worst=float(miss[:,1].max()),
                depth=float((depth*n).sum(1).min()),drop=float(1000*(4.905*span**2-theta[5,1])))


def decision(measure,noise_mm):
    if not np.isfinite(noise_mm) or noise_mm<1:
        raise ValueError('Expected calibrated residual bound in mm')
    if 'reason' in measure:
        return measure['reason']
    if not all(np.isfinite(measure[k]) for k in ('depth','worst','drop','linear','gravity')):
        raise ValueError('Invalid fit')
    if measure['depth']<=0 or measure['worst']>=8:
        return 'inconsistent'
    if measure['drop']<10:
        return 'no_descent'
    if measure['linear']-measure['gravity']<=noise_mm:
        return 'ambiguous'
    return 'falling'


def bearings(rows,samples,ends,scheduled,tick,deadline,ray):
    """At a proposed exchange, never wait for a later pair or skip a bad view."""
    idx = [i for i,t in enumerate(scheduled) if t<=tick][-4:]
    if len(idx)<4:
        return dict(reason='short')
    if max(ends[i] for i in idx)>deadline:
        return dict(reason='late')
    times,rays = [],[]
    for i in idx:
        cameras,outside,wrist,_ = samples[i]
        if outside is None or wrist is None:
            return dict(reason='missing')
        for label,camera,sight in zip(('outside_ns','wrist_ns'),cameras,(outside,wrist),strict=True):
            times.append((rows[i][label]-deadline)*1.e-9)
            rays.append(ray(camera,sight))
    if max(times)>0:
        raise ValueError('Future exposure')
    return fit(times,rays)
