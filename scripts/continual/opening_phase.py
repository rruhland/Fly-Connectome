"""CL1432. Compare public command and encoder timing at visible low points."""
import numpy as np

from . import return_spot
from .opening_replay import LEVER
from .cross_axis import STEP

LAGS = (20, 40, 60)


def lows(marks):
    """Keep frame time separate from the read confirming a local minimum."""
    detector = return_spot.Drop(return_spot.History())
    result = {}
    for m in marks:
        detector.observe(m.read, m.frame, m.gap, m.dx)
        for name in ('first', 'second'):
            key = name+'_ms'
            if key in detector.result and name not in result:
                result[name] = dict(stamp=detector.result[key], confirmed=m.read)
    return result


def sample(t, command, motion, at, ack=None):
    """Retrospective interpolation. No extrapolation or same-read write."""
    if not t[0] <= at <= t[-1]:
        return None

    def target(stamps):
        i = np.searchsorted(stamps, at, side='left') - 1
        return float(command[i]) if i >= 0 else None

    speed = None
    if t[0] <= at-33 and at+33 <= t[-1]:
        a, b = np.interp([at-33, at+33], t, motion)
        speed = float((b-a)/.066)
    return dict(at=at, target=target(t), acknowledged=target(ack) if ack is not None else None,
                encoder=float(np.interp(at, t, motion)), speed=speed)


def onset(t, command, motion):
    """First sustained millimetre in the first command's direction."""
    sign = np.sign(command[0])
    passed = motion*sign >= 1.
    run = np.flatnonzero(passed[:-1] & passed[1:])
    up = np.flatnonzero(np.diff(command) > 1.e-9) + 1
    return dict(start=float(t[run[0]]) if len(run) else None,
                confirmed=float(t[run[0]+1]) if len(run) else None,
                lift_after_dip=float(t[up[0]]) if sign < 0 and len(up) else None)


def series(tape):
    t, u, q = [np.asarray(a, float) for a in zip(*tape, strict=True)]
    if (len(t) < 7 or t[0] != 0 or q[0].any() or np.any(np.diff(t) <= 0)
            or not all(np.isfinite(a).all() for a in (t,u,q)) or u.shape != q.shape
            or u.shape != (len(t), 3)):
        raise ValueError('Expected three finite activation-relative pitch axes and increasing times')
    return t, u @ LEVER, q @ LEVER


def analyze(tape, marks, responses, *, ack=None):
    t, command, motion = series(tape)
    if ack is not None and (len(ack) != len(t) or not np.isfinite(ack).all()
                            or np.any(ack < t) or np.any(np.diff(ack) <= 0)):
        raise ValueError('Invalid completion times')
    u = np.array([a[1] for a in tape[:6]])
    # The initial position of the velocity convolution is zero. Summing
    # increments through sample six equals convolving the six command levels.
    prefix = dict(at=float(t[6]), command=float(command[5]), encoder=float(motion[6]))
    for name, w in responses.items():
        q = np.sum(u[::-1].T * w.reshape(3, 8)[:, :6], axis=1)
        prefix[name] = float(q @ LEVER)
    marks_at = lows(marks)
    for info in marks_at.values():
        info['samples'] = {str(lag):sample(t, command, motion, info['stamp']-lag, ack)
                           for lag in LAGS}
    return dict(first_counts=(u[0]/STEP).tolist(), first_lift=float(command[0]),
                max_first=float(abs(u[0]).max()/STEP),
                onset=onset(t, command, motion), lows=marks_at, prefix=prefix)


def horizons(motor, approach, speed, body, origin, gravity):
    """Paired first-command diagnostic on simulated prefixes, never a rollout.

    Times in seconds, positive incoming speed in m/s, origin in counts. The
    trained CL1420 readout uses the second horizon with its usual .55 prior.
    """
    z = [0.]*3
    out = {}
    for name, when in [('immediate', approach), ('following', approach + 2*.55*speed/gravity)]:
        delta, blend = motor.propose(30*when, .55, speed, body, z, z, z, .62)
        issued = np.clip(origin + delta, -34, 34) - origin
        out[name] = dict(ms=1000*when, relative=delta, issued=issued.tolist(), blend=blend,
                         lift=float((issued*STEP) @ LEVER))
    return out
