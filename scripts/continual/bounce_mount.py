"""Infer coarse grip rotation from a moving plane with unknown in-plane shape."""
from dataclasses import dataclass

import cv2
import numpy as np

from .bounce_body import vector
from .bounce_wrist import tool


def outline(rgb):
    """Ellipse of the outer red contour in squared pixel units."""
    r, g, b = cv2.split(rgb.astype(np.int16))
    mask = ((r > 85) & (r > 2*g) & (r > 2*b)).astype("uint8")
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if len(contour) < 16 or cv2.contourArea(contour) < 100:
            continue
        x,y,w,h = cv2.boundingRect(contour)
        if min(x,y,rgb.shape[1]-x-w,rgb.shape[0]-y-h) <= 0:
            continue
        center, (a,b), angle = cv2.fitEllipse(contour)
        if min(a,b) < .2*max(a,b) or cv2.contourArea(contour) < .58*np.pi*a*b/4:
            continue
        t = np.deg2rad(angle)
        rot = np.array([[np.cos(t),-np.sin(t)], [np.sin(t),np.cos(t)]])
        return np.array(center), rot @ np.diag([(a/2)**2,(b/2)**2]) @ rot.T
    return None


def projection(lens, arm, q):
    """Local projection of tool-frame displacements into the table camera."""
    p, axes = tool(arm,vector(q))
    x,y,z = lens.rotation @ (p-lens.origin)
    if not np.isfinite(z) or z < .1:
        raise ValueError("Blade outside the camera model")
    jac = lens.focal/z * np.array([[1.,0.,-x/z], [0.,1.,-y/z]])
    return jac @ lens.rotation @ axes


@dataclass(frozen=True)
class Grip:
    degrees: float
    conditioning: float
    thickness_ratio: float
    relative_error: float
    marks: int


def infer(lens, arm, observations):
    """Solve the six independent shape entries across poses via robust least squares."""
    if len(observations) < 12:
        raise ValueError("Need more unobstructed blade outlines")
    p = np.stack([projection(lens,arm,q) for q,_ in observations])
    observed = np.stack([m for _,m in observations])
    if observed.shape != (len(p),2,2) or not np.isfinite(observed).all():
        raise ValueError("Invalid face shapes")
    basis = np.zeros((6,3,3))
    i,j = np.triu_indices(3)
    basis[np.arange(6),i,j] = basis[np.arange(6),j,i] = 1.
    design = np.einsum("nij,kjl,nml->nimk",p,basis,p)
    area = np.trace(observed,axis1=1,axis2=2)
    if np.min(area) <= 0:
        raise ValueError("Invalid projected area")
    design /= area[:,None,None,None]
    target = observed/area[:,None,None]
    weights = np.ones(len(observations))
    for _ in range(6):
        w = np.sqrt(weights)
        a = (design*w[:,None,None,None]).reshape(-1,6)
        y = (target*w[:,None,None]).ravel()
        coef, _, rank, s = np.linalg.lstsq(a,y,rcond=None)
        if rank < 6 or s[-1] < s[0]*.005:
            raise ValueError("Need more independent blade orientations")
        error = np.linalg.norm(design@coef-target,axis=(1,2))
        weights = np.minimum(1., max(.02,1.5*np.median(error))/np.maximum(error,1.e-10))
    shape = np.einsum("k,kij->ij",coef,basis)
    values, vectors = np.linalg.eigh(shape)
    if values[1] <= 0 or abs(values[0]) > .5*values[1]:
        raise ValueError("Unresolved thin face")
    normal = vectors[:,0]
    if normal[2] < 0:
        normal = -normal
    return Grip(float(np.degrees(np.arctan2(-normal[0],normal[2]))), float(s[0]/s[-1]),
                float(values[0]/values[1]), float(np.median(error)),len(observations))


class Mounted:
    """Change the face normal and tangent, keeping the measured handle center."""
    def __init__(self, arm, degrees):
        self.arm, self.sign = arm, arm.sign
        self.roll = np.deg2rad(degrees)
        if not np.isfinite(self.roll) or abs(self.roll) > np.pi/2:
            raise ValueError("Expected a finite grip rotation")

    def pose(self, q):
        x = np.atleast_2d(np.asarray(q, dtype=float))
        poses = self.arm.pose(x).copy()
        shifted = x.copy()
        shifted[:,4] += self.roll
        poses[:,3:] = self.arm.pose(shifted)[:,3:]
        return poses

    def tangent(self, q):
        u = np.eye(5)*.0001
        q = vector(q)
        p = self.pose(np.vstack((q+u, q-u)))
        return (p[:5]-p[5:]).T/.0002
