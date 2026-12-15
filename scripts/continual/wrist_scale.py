"""CL208. An unknown roll scale in the public position and reference interface."""
import numpy as np

HOME = -np.pi/4
GAINS = (1.,.75,1.25)
ACTIONS = ((1.,0.),(.75,0.),(1.25,0.),(1.,-.12),(1.,.12))


def convert(value,gain):
    if gain==1.:
        return value
    return HOME+gain*(value-HOME)


def sense(tick,gain):
    result = {k:np.array(tick[k],dtype=float) for k in ('x','q','ref')}
    for field in ('q','ref'):
        result[field][4] = convert(result[field][4],1/gain)
    return result


def motor(s,bank,optics,limits,observed,estimate,offset):
    """Use only the public packet, learned motor and a candidate calibration."""
    tick = sense(observed,1./estimate)
    target,eta = s.K.predict(tick['x'],optics)
    z = s.L.infer(s.W.key([tick],None,0),bank)[0]
    u = s.T.motion(tick['ref'],limits,target,eta,z)[0]
    if estimate==1. and not offset:
        return u
    # Express the TT2032 roll targets, including their slope, in reported radians.
    side = 1. if target[0]>0 else -1.
    center = target[4]+z[4]*side*.16
    ramp = np.clip(-.02+z[9]*.035,-.069,.069)*side
    stride,lo,hi = limits[:,4]
    current = observed['ref'][4]
    for j in range(32):
        phase = np.clip(j+1-eta+1.6,-5.,5.)
        goal = convert(np.clip(center+phase*ramp,lo,hi),1./estimate)+offset
        u[j,4] = np.clip((np.clip(goal,lo,hi)-current)/stride,-.8,.8)
        current += stride*u[j,4]
    return u


def actuate(u,reported,limits,gain):
    """Environment adapter. Saturation is enforced at both interfaces."""
    assert np.max(np.abs(u))<=.80000000001
    if gain==1.:
        return u.copy()
    stride,lo,hi = limits[:,4]
    r = reported
    a = convert(r,gain)
    out = u.copy()
    for j in range(len(u)):
        r = np.clip(r+stride*u[j,4],lo,hi)
        target = np.clip(convert(r,gain),lo,hi)
        out[j,4] = np.clip((target-a)/stride,-.8,.8)
        a += stride*out[j,4]
    return out
