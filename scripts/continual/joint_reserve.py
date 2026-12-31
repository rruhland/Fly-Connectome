"""CL2020. Direct rate feedback on joint target and measured position neighborhoods."""
import numpy as np

from . import edge_return, edge_return_session
from .small_wave import strength

K = 10
DIM = 3*K


def posture(ref, q):
    """Three joint references and the distance still to follow in each joint."""
    return np.column_stack((ref/16., (ref-q)/12.))


def local(x, centers):
    """Smooth interpolation near the practiced postures. Fade toward zero away."""
    d2 = np.sum(x*x, axis=1)[:, None]+np.sum(centers**2, axis=1)-2.*x@centers.T
    mass = np.exp(-.9*d2)
    return mass/(.16+mass.sum(axis=1, keepdims=True))


def amplitude(memory):
    """Require prior evidence for comparatively weak contact and slow response."""
    level, slope, _, _ = np.asarray(memory).T
    return strength(memory)*((.68-level-.75*slope)/.048).clip(0., 1.)


class Frame(edge_return.Frame):
    def __init__(self, n, memory, centers, adjustment):
        super().__init__(n, "follow")
        coords, weights, state = (np.array(v, dtype=float) for v in (centers, adjustment, memory))
        if (coords.shape!=(K,6) or weights.shape not in ((DIM,), (n,DIM)) or state.shape!=(n,4)
                or not all(np.isfinite(v).all() for v in (coords, weights, state))):
            raise ValueError("Expected posture centers, rate weights and learned response")
        self.centers = coords
        self.gains = weights.reshape(-1,K,3)
        self.scale = amplitude(state)[:,None]

    def rates(self, w, ref, rate, q, dq, gap, speed, goal, active):
        base = super().rates(w, ref, rate, q, dq, gap, speed, goal, active)
        phi = local(posture(ref,q),self.centers)
        delta = np.sum(self.gains*phi[:,:,None],axis=1)
        proposal = edge_return.rates.bound(base+self.scale*delta.clip(-6.,6.),ref,rate)
        step = np.where(active[:,None],proposal,0.)
        # As in CL2011 only credit the part of a lateral adjustment still issued.
        kept = np.clip(self.last+step-base,np.minimum(self.last,0.),np.maximum(self.last,0.))
        self.center += kept-self.last
        self.last = kept
        return step


class Session(edge_return_session.Session):
    def __init__(self, weights, steering, state, centers, adjustment, *, empty=None):
        super().__init__(weights,steering,state,empty=empty)
        self.frame = Frame(1,self.state[None],centers,adjustment)
