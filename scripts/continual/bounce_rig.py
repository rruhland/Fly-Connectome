"""Recover a fixed view and a moving view from measured poses and public pixels."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .bounce_body import vector
from .bounce_survey import Lens
from .bounce_wrist import attach, estimate, fit_wrist, tool


@dataclass
class Rig:
    fixed: Lens
    wrist: Lens

    def locate(self, arm, q, table, wrist):
        return estimate(self.fixed, attach(self.wrist, arm, vector(q)), table, wrist)["fused"]


def rgb_mark(value, shape, n):
    x = np.asarray(value, dtype=float)
    if (x.shape != (n,) or not np.isfinite(x).all() or
            np.any(x[:2] < 0) or np.any(x[:2] >= shape[1::-1]) or (n == 3 and x[2] <= 0)):
        raise ValueError("Malformed image detection")
    return x.copy()


@dataclass
class Survey:
    """An observation can contribute a blade mark, a pair of ball marks, or both."""
    shape: tuple
    blade: list = field(default_factory=list)
    pairs: list = field(default_factory=list)

    def observe(self, q, blade, table, wrist):
        q = vector(q)
        if blade is not None:
            self.blade.append((q, rgb_mark(blade, self.shape, 2)))
        if table is not None and wrist is not None:
            self.pairs.append((q, rgb_mark(table, self.shape, 3), rgb_mark(wrist, self.shape, 3)))

    def blade_points(self, arm):
        if min(len(self.blade), len(self.pairs)) < 8:
            raise ValueError("Need more blade and paired ball observations")
        poses = np.array([arm.pose(q)[0] for q, _ in self.blade])
        return poses[:, :3]+.006*poses[:, 3:], np.array([p for _, p in self.blade])

    def fit(self, arm):
        xyz, uv = self.blade_points(arm)
        fixed = Lens.fit(xyz, uv, self.shape)
        return Rig(fixed, fit_wrist(arm, fixed, self.pairs, self.shape))

    def refine(self, arm, initial):
        xyz, uv = self.blade_points(arm)
        centers, frames = map(np.asarray, zip(*(tool(arm, q) for q, _, _ in self.pairs)))
        left, hand = map(np.asarray, zip(*[(a,b) for _, a,b in self.pairs]))

        def encode(lens):
            return np.r_[Rotation.from_matrix(lens.rotation).as_rotvec(), lens.origin,
                         np.log(lens.focal)]

        def decode(params, lens):
            return Lens(lens.center, Rotation.from_rotvec(params[:3]).as_matrix(),
                        params[3:6], np.exp(params[6]))

        def rays(lens, marks):
            uv = (marks[:, :2]-lens.center)/lens.focal
            slant = np.sqrt(1+np.sum(uv*uv, axis=1))
            scale = 1+(marks[:, 2]/lens.focal)**2/slant
            local = np.column_stack((uv/scale[:, None], np.ones(len(marks))))
            return local @ lens.rotation, slant

        def radius(lens, depth, slant):
            # TT1061 sphere projection. Do not query scene depth.
            return .020*lens.focal*np.sqrt(slant)/np.sqrt(np.maximum(depth, .04)**2-.020**2)

        def unpack(params):
            return Rig(decode(params[:7], initial.fixed), decode(params[7:], initial.wrist))

        def dot(a,b):
            return np.sum(a*b, axis=1)

        def residual(params):
            rig = unpack(params)
            a, tilt_a = rays(rig.fixed, left)
            hand_local, tilt_b = rays(rig.wrist, hand)
            b = np.einsum("nij,nj->ni", frames, hand_local)
            d = centers + frames @ rig.wrist.origin - rig.fixed.origin
            # Eliminate the unknown ball position along each ray. Keep the
            # separation and both projected radii as independent residuals.
            aa, bb, ab = dot(a,a), dot(b,b), dot(a,b)
            ad, bd = dot(a,d), dot(b,d)
            det = np.maximum(aa*bb-ab**2, 1.e-8)
            za, zb = (bb*ad-ab*bd)/det, (ab*ad-aa*bd)/det
            miss = za[:,None]*a - d - zb[:,None]*b
            return np.concatenate(((rig.fixed.project(xyz)-uv).ravel(),
                                   (miss/.002).ravel(),
                                   (radius(rig.fixed,za,tilt_a)-left[:,2])/.8,
                                   (radius(rig.wrist,zb,tilt_b)-hand[:,2])/.8,
                                   np.minimum(0.,za-.04)/.01, np.minimum(0.,zb-.04)/.01))

        w = self.shape[1]
        low = np.r_[np.full(6,-np.inf),np.log(.12*w)]
        high = np.r_[np.full(6,np.inf),np.log(6*w)]
        start = np.r_[encode(initial.fixed), encode(initial.wrist)]
        fit = least_squares(residual, start, loss="soft_l1", f_scale=1.,
                            bounds=(np.tile(low,2), np.tile(high,2)), max_nfev=400)
        if not fit.success or not np.isfinite(fit.fun).all():
            raise ValueError("Paired lens fit failed")
        return unpack(fit.x)
