"""CL1994. Conditional wrist estimate from the two faces of a circular disk."""
from dataclasses import replace
import numpy as np

from .ready_orientation import ellipse, MISSING
from .ready_orientation_gravity import measured


def crossing(image, starts, direction):
    """Find the halfway color change between the two sides of an edge."""
    import cv2
    t = np.arange(-7.,7.01,.5)
    xy = starts[:,None,:]+t[None,:,None]*direction[:,None,:]
    valid = ((xy[:,:,0]>0.) & (xy[:,:,0]<image.shape[1]-1)
             & (xy[:,:,1]>0.) & (xy[:,:,1]<image.shape[0]-1)).all(axis=1)
    colors = cv2.remap(image,np.float32(xy),None,cv2.INTER_LINEAR).astype(float)
    low,high = colors[:,:3].mean(axis=1),colors[:,-3:].mean(axis=1)
    contrast = high-low
    power = np.sum(contrast**2,axis=1)
    alpha = np.sum((colors-low[:,None,:])*contrast[:,None,:],axis=2)/np.maximum(power,1.)[:,None]
    change = (alpha[:,1:]>=.5)&(alpha[:,:-1]<.5)
    idx = np.argmin(np.where(change,np.abs(t[:-1]),np.inf),axis=1)
    i = np.arange(len(starts))
    a,b = alpha[i,idx],alpha[i,idx+1]
    offset = t[idx]+.5*(.5-a)/np.maximum(1.e-8,b-a)
    return starts+offset[:,None]*direction, valid & (power>58**2) & change.any(axis=1) & (abs(offset)<5.8)


def refine(image, center, shape):
    """Refit the top face around the original R8 ellipse."""
    import cv2
    d,V = np.linalg.eigh(shape)
    t = np.arange(144)*np.pi/72.
    points = np.column_stack((np.cos(t),np.sin(t)))
    start = center+(points*np.sqrt(d))@V.T
    normal = (points/np.sqrt(d))@V.T
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    samples,ok = crossing(image,start,normal)
    if ok.sum()<104:
        return None
    c,(a,b),theta = cv2.fitEllipse(np.float32(samples[ok]))
    u = np.deg2rad(theta)
    R = np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
    return np.array(c),R@np.diag([(a/2.)**2,(b/2.)**2])@R.T


def underside(center,shape,x):
    dx = x-center[0]
    det = np.linalg.det(shape)
    return center[1]+dx*shape[1,0]/shape[0,0]+np.sqrt(np.maximum(
        0.,det/shape[0,0]*(1.-dx**2/shape[0,0])))


def outer_edge(image,center,shape):
    """Measure the lower edge at columns passing through both disk faces."""
    from .desk_marks import red_mask
    mask = red_mask(image)
    radius = np.sqrt(shape[0,0])
    x = np.unique(np.rint(center[0]+radius*np.linspace(-.62,.62,99)).astype(int))
    if min(x)<0 or max(x)>=image.shape[1]:
        return None
    y = np.rint(underside(center,shape,x)).astype(int)
    v = (y[:,None]+np.arange(7,95)).clip(0,len(image)-1)
    stop = np.argmax(mask[v,x[:,None]]==0,axis=1)
    start = np.column_stack([x,y+stop+7])
    pts,valid = crossing(image,start,np.tile([0.,1.],(len(x),1)))
    keep = valid & (stop>9)
    if keep.sum()<.55*len(x):
        return None
    return pts[keep].T


def lower(center,shape,focal):
    """Project the underside using radius units and nominal edge thickness."""
    n = np.array(ellipse(center,shape,480,640,focal).normal)
    c0 = np.array([239.5,319.5])
    c = (center-c0)/focal
    B = np.linalg.inv(shape)*focal**2
    K = np.zeros((3,3))
    K[:2,:2] = B
    K[:2,2] = K[2,:2] = -B@c
    K[2,2] = c@B@c-1.
    lo,mid,hi = np.linalg.eigvalsh(K)
    d = -mid/np.sqrt(-lo*hi)
    P = np.eye(3)-np.outer(n,n)
    # The intersection with the top plane is a unit circle. Move its
    # center by the thickness before projecting the second circle.
    xyz = d*(n-P@K@n/mid)-n*(12./76.)
    S = np.outer(xyz,xyz)-P
    p = S[:2,2]/S[2,2]
    return p*focal+c0,(np.outer(p,p)-S[:2,:2]/S[2,2])*focal**2


def calibrated(image, vertical):
    """Return a conditional wrist measurement and estimated focal length."""
    from .desk_marks import black_face
    if vertical is None or image.shape!=(640,480,3):
        return MISSING,None
    center,shape = black_face(image)
    if center is None:
        return MISSING,None
    refined = refine(image,center,shape)
    if refined is None:
        return MISSING,None
    center,shape = refined
    edge = outer_edge(image,center,shape)
    if edge is None or ellipse(center,shape,480,640,245.) is None:
        return MISSING,None
    x,y = edge
    lo,hi = 180.,310.
    for _ in range(10):
        f = .5*(lo+hi)
        residual = underside(*lower(center,shape,f),x)-y
        if np.median(residual)>0:
            lo = f
        else:
            hi = f
    if not 184.<f<306. or np.percentile(abs(residual),75)>1.25:
        return MISSING,None
    normal = ellipse(center,shape,480,640,f)
    up = np.array(vertical.up)*np.array([1.,1.,f/245.])
    up /= np.linalg.norm(up)
    return measured(normal,replace(vertical,up=tuple(up)),True),float(f)


def estimate(images, now):
    """Absolute orientation if scene verticals and the wrist rim are reliable.

    The side image and optional already-rotated gripper image must be known
    empty and processed. No new reference angle, camera settings or pose.
    The wrist estimate assumes a known visible 12:76 rim thickness ratio.
    """
    from .ready_orientation_gravity import inspect, pair
    def read(item,shape):
        if item is None or not item.stamp<=item.processed<=now:
            return MISSING
        if item.bgr.shape!=shape or item.bgr.dtype!=np.uint8:
            return MISSING
        _,v,side = inspect(item.bgr)
        return side if shape[1]==640 else calibrated(item.bgr,v)[0]
    if images is None or not np.isfinite(now):
        return MISSING
    return pair(read(images.empty_side,(480,640,3)),
                read(images.empty_wrist,(640,480,3)))
