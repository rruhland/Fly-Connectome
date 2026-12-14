"""Forecast where an incoming track will cross a plane, from public estimates only."""
from math import sqrt
import numpy as np

Y = -1.25


def project(track, drag=.13):
    """Fixed single-bounce model, piecewise constant acceleration at 240 Hz."""
    x, y, z, u, v, w = track
    assert v < 0 and y > Y
    dt = 1./240
    bounce = None
    upward = w >= 0
    elapsed = 0.
    for _ in range(360):
        beta = drag*sqrt(u*u+v*v+w*w)
        au, av, aw = -u*beta, -v*beta, -9.81-w*beta
        end = (Y-y)/v
        end = (Y-y)/(v+.5*av*end) if end < 2*dt else end
        hit = dt+1
        if not upward and bounce is None and z + (w+.5*aw*dt)*dt <= .78:
            gap = max(0., z-.78)
            hit = 2*gap/(-w+sqrt(max(0., w*w-2*aw*gap)))
        h = min(dt, hit, end)
        x += h*(u+.5*h*au)
        y += h*(v+.5*h*av)
        z += h*(w+.5*h*aw)
        elapsed += h
        if h == end:
            return np.array([x,z,4*elapsed]), bounce
        u, v, w = u+h*au, v+h*av, w+h*aw
        if h == hit:
            bounce = elapsed
            z, u, v, w = .78, .88*u, .88*v, -.87*w
    raise ValueError('No crossing within the forecast horizon')


def features(older, now):
    base, bounce = project(now)
    prior = project(older)[0] - [0,0,4*2/60]
    obs = (np.array(now)-[0,-.5,1.,0,-4.,-2.]) / [.2,.1,.2,1.,1.,2.]
    forecast = (base-[0.,.95,.8])/[.2,.2,.2]
    change = (base-prior)/[.02,.04,.04]
    clock = 0. if bounce is None else bounce/.15
    return base, np.r_[1., obs, forecast, clock, change]


def crossing(a, b, k):
    """Interpolate on the public 60 Hz track. k indexes the second sample."""
    assert a[1] > Y >= b[1] and k >= 1
    f = (Y-a[1])/(b[1]-a[1])
    pos = np.asarray(a[:3])*(1-f) + np.asarray(b[:3])*f
    return np.array([pos[0],pos[2],4*(k-1+f)/60])


class Residual:
    def __init__(self, size):
        self.weights = np.zeros((size, 3))
        self.cov = np.eye(size)
        self.count = 0

    def predict(self, key):
        return key @ self.weights

    def observe(self, key, residual):
        v = self.cov @ key
        gain = v/(1+key@v)
        self.weights += np.outer(gain, residual-self.predict(key))
        self.cov -= np.outer(gain, v)
        self.count += 1
