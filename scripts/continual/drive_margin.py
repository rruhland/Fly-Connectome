"""CL1516. A single public rate perturbation and two post-action readouts."""
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cl1516_drive_margin")
REQUEST = .15
MAX_CHANGE = .15


def direction(jac, normal, offset, stride):
    """Change material-point speed in the null space of normal rotation."""
    turn = jac[3:]*stride
    drive = (normal@jac[:3]-offset@jac[3:])*stride*60
    along = drive-np.linalg.pinv(turn, rcond=1e-6)@(turn@drive)
    scale = drive@along
    if scale < 1e-6:
        return np.zeros(5)
    return REQUEST*along/scale


def pulse(h, at, count):
    """One fixed linear filter per axis. Return to the original reference.

    Match a smooth target *measured* velocity pulse, with position constraints
    at the predicted strike and after the short correction. No physics rollout.
    """
    channels, length = h.shape
    t = np.arange(count)
    keep = t[(t >= max(8, at-11)) & (t < at+5)]
    if len(keep) < 5:
        return np.zeros((count, channels))
    lag = t[:, None]-keep
    response = h[:, lag.clip(0, length-1)]*((lag >= 0) & (lag < length))
    x = (t+.5-at)/2.5
    target = (1.-x*x)*np.exp(-.5*x*x)
    identity = np.eye(len(keep))
    smooth = np.diff(np.pad(identity, ((1, 1), (0, 0))), axis=0)
    H = response.transpose(0, 2, 1)@response + .04*identity+.2*smooth.T@smooth
    position = (at-t).clip(0, 1)@response
    constraints = np.stack([position, np.ones_like(position)], axis=1)
    top = np.concatenate([H, constraints.transpose(0, 2, 1)], axis=2)
    bottom = np.pad(constraints, ((0, 0), (0, 0), (0, 2)))
    rhs = np.pad(target@response, ((0, 0), (0, 2)))
    out = np.zeros((count, channels))
    out[keep] = np.linalg.solve(np.concatenate([top, bottom], axis=1), rhs[..., None])[:, :-2, 0].T
    return out


def correct(rate, code, f, player, filters):
    """All inputs originate from the existing practiced motor and current cue."""
    at = max(7., f[2]*60.+code[10])
    q = player.origin+code[:5]
    pose = player.pose.pose(q)[0]
    sign = np.sign(pose[4])
    n = sign*pose[3:]
    jac = player.pose.tangent(q)
    jac[3:] *= sign
    dt = at/60-f[2]
    incoming = f[3:6]
    a = np.array([0., 0., -9.81])-.13*np.linalg.norm(incoming)*incoming
    ball = np.array([f[0], -1.53, f[1]])+dt*(incoming+.5*dt*a)
    offset = ball-pose[:3]-player.shift
    delta = direction(jac, n, offset, player.bank.limits[0, :5])
    edit = pulse(filters, at, len(rate))*delta
    scale = MAX_CHANGE/max(MAX_CHANGE, np.max(abs(edit)))
    changed = np.clip(rate+scale*edit, -.8, .8)
    return changed, dict(at=at, direction=delta.tolist(), scale=float(scale),
                         peak=float(abs(changed-rate).max()),
                         clipped=int((abs(rate+scale*edit) > .8).sum()))


def public(player):
    """Freeze the estimated normal at arrival. Compare to the departing packets."""
    from . import contact_gain as gain
    history = player.recent
    pose = player.pose.pose(np.array([q for _, q in history]))
    pose[:, :3] += player.shift
    packets = [x for x, _ in history]
    impact = next(gain.detect(packets, pose, 0.), None)
    if impact is None:
        return None
    t, n = impact["t"], impact["n"]
    reads = [(i, x[3:]) for i, x in enumerate(packets) if x is not None]
    prior = [gain.flight(v, (t-i)/60.) for i, v in reads if -.006 <= (t-i)/60. <= .05]
    v, = [x for x in prior if abs(x@n-impact["incoming"]) < 1e-8]
    after = [(i, w) for i, w in reads if t+.75 < i < t+11 and w@n > .5][:5]
    assert len(after) >= 2 and after[-1][0] == impact["read"]
    measured = np.median([gain.flight(w, .010-(i-t)/60.) for i, w in after], axis=0)
    # Fixed midrange response. No calibration by racket condition.
    proxy = .9*v + n*(1.7*impact["speed"]-1.6*(v@n))
    return dict(packet=measured.tolist(), proxy=proxy.tolist(), read=int(impact["read"]),
                drive=float(impact["speed"]), normal=n.tolist())
