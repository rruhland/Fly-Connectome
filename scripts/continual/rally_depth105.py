"""CL2105. Direct opening correction from late public observations only."""
from pathlib import Path
import json

import numpy as np

from . import arrival_clock

ROOT = Path("artifacts/cl2105_rally_depth")
MODEL = ROOT/"movement.json"


def features(f, k, packet):
    """Read the later arrival once, after the visible bounce."""
    if packet is None or not (-1.23 < packet[1] <= -1.05 and
                              packet[4] < -.85 and packet[2] > .80):
        return None
    g = arrival_clock.flight(packet, True)[0]
    g[2] += k/60
    x,z,t,vx,vy,vz = f
    # The correction must depend on where the ball goes behind the
    # reference plane. Estimate vertical travel over another 19 cm.
    dt = -.19/g[4]
    tail = (g[1]-z)+dt*(g[5]-4.905*dt)
    return np.array([1., abs(x)/.20, x*x/.04, (z-1.05)/.05, (t-.44)/.08,
                     (vy+3.2)/.55, vz/.5, x*vx/.12, vx**2,
                     (g[1]-z)/.035, (g[2]-t)/.012, (g[5]-vz)/.35,
                     tail/.060, tail*abs(x)/.012])


def correction(direction, f, amount, limits):
    """Smooth two-basis residual, with learned joint travel and closure rates."""
    t = np.arange(1, 16)
    first = np.where(t <= 8, 1.-np.cos(t*np.pi/4), 0.)
    second = np.where(t >= 6, 1.-np.cos((t-6)*np.pi/4), 0.)
    both = np.outer(first, direction[:5]) + np.outer(second, direction[5:])
    orientation = np.array([np.sign(f[0]), 1., 1., 1., np.sign(f[0])])
    return both * (.0125 * amount) * orientation / limits[0,:5]
