"""Estimate mounting rotation from the outline of a public RGB paddle."""
import numpy as np
from scipy.ndimage import label


def directions(n):
    t = np.arange(n)*(2*np.pi/n)
    return np.stack((np.cos(t),np.sin(t)),axis=-1)


def width(points,rays):
    return np.ptp(points@rays.T,axis=-2)


def silhouette(rgb):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    groups,n = label((r>60)&(r>2.3*g)&(r>2.4*b))
    if n==0:
        return None
    i = 1+np.argmax(np.bincount(groups.ravel())[1:])
    y,x = np.nonzero(groups==i)
    if (len(x)<500 or min(x)==0 or min(y)==0 or max(x)==r.shape[1]-1 or max(y)==r.shape[0]-1):
        return None
    return np.column_stack((x,y))


def measure(rgb,lens,q,arm):
    pixels = silhouette(rgb)
    if pixels is None:
        return None
    rays = directions(24)[:12]
    observed = width(pixels,rays)
    # Support widths ignore common translation in the image. Compare shape
    # independently from magnification error caused by imperfect optical depth.
    angles = np.arange(-8.,8.01,.25)
    poses = arm.pose(np.array(q)[:5]+np.deg2rad(angles[:,None])*np.eye(5)[4])
    axes = poses[:,3:]
    a = np.cross(axes,[0.,1.,0.])
    a /= np.linalg.norm(a,axis=1,keepdims=True)
    basis = np.stack((a,np.cross(axes,a)),axis=1)
    circle = .076*(directions(160)@basis)
    rim = np.concatenate([circle+s*.006*axes[:,None,:] for s in (-1,1)],axis=1)
    uvz = lens.project(poses[:,None,:3]+rim)
    if np.min(uvz[:,:,2])<=0:
        return None
    expected = width(uvz[:,:,:2],rays)
    loss = np.linalg.norm(expected/expected.mean(1,keepdims=True)-observed/observed.mean(),axis=1)
    i = np.argmin(loss)
    return float(angles[i]),float(loss[i])


class Survey:
    def __init__(self,arm,degrees):
        self.arm = arm
        self.offset = np.eye(5)[4]*np.deg2rad(degrees)

    def pose(self,q):
        return self.arm.pose(q+self.offset)

    def tangent(self,q):
        return self.arm.tangent(q+self.offset)
