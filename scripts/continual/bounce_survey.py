"""Recover fixed pinhole views from public body and image correspondences."""
from dataclasses import dataclass

import cv2
import numpy as np


def blade(rgb):
    """Return the center of an approximately elliptical red blade."""
    red, green, blue = cv2.split(rgb.astype(np.int16))
    mask = ((red>85) & (red>green*2) & (red>blue*2)).astype("uint8")
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if len(contour)<10 or cv2.contourArea(contour)<100:
            continue
        (x,y), (a,b), _ = cv2.fitEllipse(contour)
        if min(a,b) > .2*max(a,b) and cv2.contourArea(contour) > .58*np.pi*a*b/4:
            return np.array([x,y])
    return None


@dataclass
class Lens:
    center: np.ndarray
    rotation: np.ndarray
    origin: np.ndarray
    focal: float

    def ray(self, xy):
        ray = self.rotation.T @ np.r_[np.subtract(xy,self.center),self.focal]
        return ray/np.linalg.norm(ray)

    def project(self, xyz):
        uvw = (xyz-self.origin) @ self.rotation.T
        return self.center+self.focal*uvw[...,:2]/uvw[...,2,None]

    @classmethod
    def fit(cls, xyz, pixels, shape):
        """Weak perspective initialization, then robust centered pinhole fit."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        points, uv = np.asarray(xyz), np.asarray(pixels)
        mean = points.mean(axis=0)
        if len(points)<8 or np.linalg.svd(points-mean,compute_uv=False)[-1]<.015:
            raise ValueError("Need more independent directions of motion")
        center = (np.array(shape[1::-1])-1.)/2
        base = np.linalg.lstsq(points-mean,uv-uv.mean(axis=0),rcond=None)[0].T
        left, scale, right = np.linalg.svd(base,full_matrices=False)
        rot = left@right
        initial = Rotation.from_matrix(np.vstack((rot,np.cross(*rot)))).as_rotvec()
        magnification = scale.mean()
        displacement = (uv.mean(axis=0)-center)/magnification

        def decode(param):
            matrix = Rotation.from_rotvec(param[:3]).as_matrix()
            origin = mean-matrix.T@param[3:6]
            return cls(center,matrix,origin,float(np.exp(param[6])))

        def error(param):
            return (decode(param).project(points)-uv).ravel()

        f = float(shape[1])
        start = np.r_[initial,displacement,f/magnification,np.log(f)]
        result = least_squares(error,start,loss="soft_l1",f_scale=.6,
                               bounds=(np.r_[np.full(5,-np.inf),.12,np.log(.2*f)],
                                       np.r_[np.full(5,np.inf),8.,np.log(6*f)]))
        if not result.success:
            raise ValueError("Could not recover camera")
        return decode(result.x)


def intersect(lenses, points):
    a,b = lenses
    x,y = (lens.ray(p) for lens,p in zip(lenses,points,strict=True))
    distances = np.linalg.lstsq(np.stack((x,-y),axis=1),b.origin-a.origin,rcond=None)[0]
    if np.min(distances)<=0:
        return None
    return .5*(a.origin+x*distances[0]+b.origin+y*distances[1])
