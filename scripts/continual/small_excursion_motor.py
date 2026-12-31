"""CL2002. Continuous interpolation of public response predictions."""
from dataclasses import dataclass
import numpy as np

from . import small_excursion_predict as public

EARLY = 6


def early(q,u):
    """Pitch positions relative to Ready and issued offsets in previous intervals."""
    q,u = (np.asarray(v,dtype=float) for v in (q,u))
    if (q.shape!=u.shape or q.ndim!=3 or q.shape[1:]!=(EARLY,3)
            or not np.isfinite(q).all() or not np.isfinite(u).all()):
        raise ValueError("Bad observed movement")
    return np.concatenate([q-u,np.diff(u,axis=1,prepend=0.)],axis=2).reshape(len(q),-1)


@dataclass(frozen=True)
class Map:
    center: np.ndarray
    projection: np.ndarray
    knots: np.ndarray

    def coordinates(self,predicted):
        return ((np.atleast_2d(predicted)-self.center)@self.projection).clip(-3.,3.)

    def mixing(self,predicted):
        x = self.coordinates(predicted)
        delta = x[:,None]-self.knots[None]
        raw = -np.sum(delta**2,axis=-1)/1.55
        k = np.exp(raw-raw.max(axis=1,keepdims=True))
        return k/k.sum(axis=1,keepdims=True)


@dataclass(frozen=True)
class Policy:
    signature: np.ndarray
    response: public.Forecast
    moving: public.Forecast
    mapping: Map
    gains: np.ndarray
    default: np.ndarray

    def conditioned(self,y):
        return self.mapping.mixing(y)@self.gains

    def calibrate(self,encoder,issued):
        """One complete simulation record of the declared pre-drop motion."""
        x = public.evidence(encoder,issued,self.signature)
        y = self.response.response(x)
        powers = self.conditioned(y)
        absent = (abs(x).max(axis=1)==0)
        powers[absent] = self.default
        return powers

    def during(self,q,issued):
        return self.conditioned(self.moving.response(early(q,issued)))
