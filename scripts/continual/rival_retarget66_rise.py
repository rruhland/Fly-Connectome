"""CL2066. Detect a visible upward turn and revise an ordinary motor in motion."""
import numpy as np

from .rival_retarget66 import K, motor, smooth, transit


def inbound(x):
    return (x is not None and len(x)==6 and np.isfinite(x).all() and
            -8.5 < x[4] < -1.3 and -1.47 < x[1] < .4 and .70 < x[2] < 1.8)


def projection(f, k, packets):
    """Key from the end of the first three-read rise, only at the current read."""
    a, m, b = map(np.asarray, packets[-3:])
    g = transit.cam.flight(b, bounced=True)[0]
    g[2] += k/60.
    if not .18 < g[2] < .85:
        return None
    s = np.array([-1. if f[0] < 0. else 1., 1., 1.])
    side = np.r_[s,s]
    key = (g*side-[.2,1.,.44,.1,-3.2,.5])/[.16,.14,.12,.6,1.,1.]
    correction = (g-f)*side/transit.WIDTH
    secant = (30.*(b[:3]-a[:3])-b[3:])*s/[.1,.24,.32]
    variation = (b[:3]-2*m[:3]+a[:3])*s/[.008,.015,.01]
    context = np.array([(k-20.)/8., (b[1]+.95)/.3, (b[2]-.92)/.1])
    features = np.r_[1.,key,correction,secant,variation,context,key*context[1]]
    return g, side, np.clip(features,-5.,5.)


class Turn:
    """Accept only a rising run after an observed descent. Decide at most once."""
    def __init__(self, active):
        self.f = np.asarray(active)
        self.falling = False
        self.rising = []
        self.k = -1
        self.key = None

    def read(self, packet):
        if self.key is not None or self.k >= 44:
            return None
        self.k += 1
        if not inbound(packet) or packet[5] <= .2:
            self.rising.clear()
            self.falling |= bool(inbound(packet) and packet[5] < -.2)
            return None
        if self.falling:
            self.rising.append(packet)
            if self.k > K and len(self.rising) >= 3:
                self.key = projection(self.f, self.k, self.rising)
                return self.key
        return None


def transition(old, new, k, span):
    """Smooth handover after k rates, matching the accumulated displacement and last rate."""
    n = np.clip(span-k-3.2, 5., 30.)
    gap = (old[:k]-new[:k]).sum(0)
    delta = old[k-1]-new[k-1]
    t = np.minimum(np.arange(len(old)-k+1)/n, 1.)
    correction = (1.-smooth(t))[:,None]*gap + (n*t*(1.-t)**2)[:,None]*delta
    u = old.copy()
    u[k:] = np.clip(new[k:]+np.diff(correction,axis=0), -.8,.8)
    return u


def urgent(active, predicted):
    if predicted is None:
        return 0.
    return float(smooth((abs(predicted[2]-active[2])-.040)/.020))


def height(active, g, symmetric=False):
    dz = (g[1]-active[1])-.5*(g[2]-active[2])*(g[5]+active[5])
    rise = smooth((abs(dz) if symmetric else dz)/.010)
    length = smooth((g[2]-.35)/.10)
    ascending = smooth((g[5]-.25)/.60)
    return float(rise*length*ascending)


def change(bank, home, limits, old, active, g, k, *, urgent_weight=0., symmetric=False, full=False):
    """Reissue the remaining direct rates after a causal cue, before CL2055 repayment."""
    if (g is None or not np.isfinite(g).all() or not .2 < g[2] < .75 or
            not .76 < g[1] < 1.55 or abs(g[0]) > .55 or k < K or k >= 46):
        return old, 0.
    amount = urgent_weight or (1. if full else height(active, g, symmetric))
    if not amount:
        return old, 0.
    ids, coef = motor.address(bank[0], g)
    z = coef @ bank[1][ids]
    clock = 60.*g[2]
    span = z[10]+clock
    amount *= float(smooth((span-k-4.)/3.))
    if not amount:
        return old, 0.
    new = motor.decode(z, clock, home, limits)
    u = transition(old, new, k, span)
    result = old.copy()
    result[k:] = np.clip(old[k:]+amount*(u[k:]-old[k:]), -.8, .8)
    return result, amount
