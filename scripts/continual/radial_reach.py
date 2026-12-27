"""CL1879. Split pan travel demand between rotation and radial extension."""
from pathlib import Path

import numpy as np

from . import pulse_feedback as grid, stroke_update as optical

ROOT = Path('artifacts/cl1879_radial_reach')
PLAN = ROOT / 'PROTOCOL.md'
LOCK = 'a1a3af298e831c8f915a2c2c69a816d61fce1b8229872a356643118c21fbad9c'
OUT = ROOT / 'trials.json.gz'
REPORT = ROOT / 'results.json'
K = 8
SPEEDS = ('carry', 'clear', 'frozen', 'constant', 'recent', 'wrong')
MECHANICAL = ('flex', 'roll', 'pan', 'mirror', 'early', 'late')
ROLES = ('base', *SPEEDS, *MECHANICAL)
PROFILE = 1.-np.exp(-(np.arange(K)+.5)/2.5)


class Travel:
    """Fit the speed envelope only under sustained pan demand."""
    def __init__(self):
        self.n = 0
        self.total = 0.

    def update(self, pan, direction):
        if np.shape(pan) != (K+1,):
            raise ValueError('only the common opening is observable')
        onset = 60.*np.diff(pan)*direction
        speed = float(PROFILE@onset/(PROFILE@PROFILE))
        self.n += 1
        self.total += speed
        return dict(carry=self.total/self.n, clear=speed, frozen=4.16, constant=2.6,
                    recent=float(onset[-2:].mean()), wrong=self.total/self.n)


def lag(pose, pan, clock, speed):
    """Signed requested minus predicted pan at crossing."""
    requested = pose[0]-pan[0]
    direction = np.sign(requested)
    left = direction*(pose[0]-pan[-1])
    return direction*max(0., left-max(0., speed)*(clock-K)/60.)


def pulse(base, limits, clock, delta, offset):
    """Smooth rate perturbation with position and rate limits on all writes."""
    step = limits[0, :5]
    length = min(len(base)-K, max(3, round(clock)+offset-K))
    w = np.sin(np.pi*(np.arange(length)+.5)/length)**2
    u = base.copy()
    u[K:K+length] += (w/w.sum())[:, None]*(delta/step)
    return np.clip(u, -.8, .8)


def adjustment(arm, pose, gap, direction, shortfall, kind):
    reached = pose.copy()
    reached[0] -= shortfall
    centers = arm.pose(np.stack((pose, reached)))[:, :3]
    lateral = gap[0]+centers[0, 0]-centers[1, 0]
    active = -direction*lateral > .058 and abs(gap[2]) < .060
    out = np.zeros(5)
    if active:
        jac = arm.tangent(reached)
        flex = -min(.18, (abs(lateral)-.045)/max(.03, abs(jac[0, 3])))
        if kind == 'pan':
            out[0] = direction*min(.18, (abs(lateral)-.045)/max(.03, abs(jac[0, 0])))
        else:
            if kind != 'roll':
                out[3] = flex
            if kind != 'flex' and abs(jac[3, 4]) > .1:
                # Restore the lateral component of the planned normal.
                out[4] = np.clip(.60*(shortfall*jac[3, 0]-out[3]*jac[3, 3])/jac[3, 4], -.24, .24)
        if kind == 'mirror':
            out *= -1.
    return out, float(lateral)


def movements(memory, f, ref, limits, base, pan, arm, shift, long_history):
    """One observation prefix and one unmodified sequence of acquired commands."""
    actions = dict.fromkeys(ROLES, base)
    info = dict(previous=memory.n)
    if not long_history:
        return actions, info
    ctx = optical.context(f, base, ref, limits, arm, shift)
    if ctx is None:
        return actions, info
    _, t, pose, _, gap, _ = ctx
    demand = (pose[0]-ref[0])/t
    if abs(demand) < .037 or t-K < 6:
        return actions, info
    direction = np.sign(demand)
    rates = memory.update(pan, direction)
    info.update(time=float(t), gap=gap.tolist(), pose=pose.tolist(), rates=rates,
                lag={}, lateral={}, delta={})
    for role in ROLES[1:]:
        speed = rates.get(role, rates['carry'])
        short = lag(pose, pan, t, speed)*(-1. if role == 'wrong' else 1.)
        delta, dx = adjustment(arm, pose, gap, direction, short, role)
        info['lag'][role] = float(short)
        info['lateral'][role] = dx
        info['delta'][role] = delta.tolist()
        if np.any(delta):
            offset = {'early': -4, 'late': 6}.get(role, 0)
            actions[role] = pulse(base, limits, t, delta, offset)
    return actions, info


def pack(actions, ref, limits, rounded):
    tapes, index = [], {}
    for role in ROLES:
        u = actions[role]
        if rounded:
            u = grid.quantize(ref, limits, u)
        i = next((i for i, v in enumerate(tapes) if np.array_equal(u, v)), len(tapes))
        if i == len(tapes):
            tapes.append(u)
        index[role] = i
    batch = np.stack(tapes)
    assert np.all(batch[:, :K] == batch[0, :K]) and np.max(abs(batch)) <= .8
    return index, batch
