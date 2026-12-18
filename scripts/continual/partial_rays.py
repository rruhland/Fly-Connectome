"""CL584. Overdetermined release fitting with a partially visible gripper view."""
import numpy as np


def fit(times,rays):
    t = np.asarray(times,float)
    z = np.asarray(rays,float)
    if (t.ndim!=1 or len(t) not in (7,8) or z.shape!=(len(t),2,3) or
            not np.isfinite(t).all() or not np.isfinite(z).all() or np.ptp(t)<=0):
        raise ValueError('Expected seven or eight finite observations')
    eye,n = z[:,0],z[:,1]
    if np.max(abs(np.linalg.norm(n,axis=1)-1))>1.e-6:
        raise ValueError('Unnormalized bearing')
    span = np.ptp(t)
    t = (t-t.min())[:,None]
    normal = np.eye(3)-n[:,:,None]*n[:,None,:]
    x = np.concatenate([normal,normal*t[:,:,None]/span],axis=2).reshape(-1,6)
    g = t**2*np.array([0.,0.,-4.905])
    y = (normal@np.stack([eye,eye-g],axis=2)).reshape(-1,2)
    w,_,rank,s = np.linalg.lstsq(x,y,rcond=None)
    if rank<6 or s[0]>1000*s[-1]:
        return dict(reason='geometry')
    err = np.linalg.norm((x@w-y).reshape(-1,3,2),axis=1)*1000
    depth = w[:3,1]+t/span*w[3:,1]+g-eye
    rms = np.sqrt((err*err).mean(0))
    return dict(n=len(t),linear=float(rms[0]),gravity=float(rms[1]),worst=float(err[:,1].max()),
                depth=float((depth*n).sum(1).min()),drop=float(1000*(4.905*span**2-w[5,1])))


def bearings(rows,samples,ends,scheduled,tick,deadline,ray):
    idx = [i for i,t in enumerate(scheduled) if t<=tick][-4:]
    if len(idx)<4:
        return dict(reason='short')
    if max(ends[i] for i in idx)>deadline:
        return dict(reason='late')
    times,rays = [],[]
    last = {}
    for i in idx:
        cameras,a,b,_ = samples[i]
        for label,cam,sight in zip(('outside_ns','wrist_ns'),cameras,(a,b),strict=True):
            stamp = rows[i][label]
            if stamp>deadline or stamp<=last.get(label,-1):
                raise ValueError('Exposure order or deadline')
            last[label] = stamp
            if sight is not None:
                times.append((stamp-deadline)*1.e-9)
                rays.append(ray(cam,sight))
    if len(rays)<7:
        return dict(reason='missing',n=len(rays))
    return fit(times,rays)
