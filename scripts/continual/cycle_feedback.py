"""CL1801. Phase and direct rate readout from already delivered public observations."""
import math

import numpy as np

DIM = (3, 14)
STEP = 360/4096


def phase(frames, renew=True):
    """A row uses only public history through that row. Inactive rows stay zero."""
    x = np.zeros((len(frames), 7))
    first = current = None
    crossings = {}
    for j, frame in enumerate(frames):
        e, c = frame["effect"], frame["choice"]
        observed = e["request"]
        now = frame["obs"]["now"] + .5
        if observed and e["n"] >= 1:
            lead = 30*(observed["time"]-now)
            period = min(12., max(6., -60*observed["incoming"]/9.81))
            if lead <= 0 and e["n"] not in crossings:
                crossings[e["n"]] = j
            if first is None and e["n"] == 1 and e["ratio"] is not None:
                first = (observed["time"], period)
            if first is not None:
                current = (observed["time"], period)
        if first is None or c["ratio"] <= .71 or c["originalH"] > -.5:
            continue
        at, interval = current if renew else first
        a = 2*math.pi*30*(now-at)/interval
        y, z = math.cos(a), math.sin(a)
        delta = (interval-9)/3
        x[j] = [1., y, z, y*y-z*z, 2*y*z, delta*y, delta*z]
    return x, crossings


def rates(x, phase_rows, weights):
    """Supply coefficients to CL1608's live affine feedback and ordinary limiter."""
    a = np.repeat(x[None], len(weights), axis=0)
    use = np.flatnonzero(phase_rows[:, 0])
    if len(use):
        b = phase_rows[use]
        a[:, use, 2:] = 0.
        a[:, use, 2::11] = b @ weights[:, :, :7].transpose(0, 2, 1)
        a[:, use, 3::11] = b[:, :3] @ weights[:, :, 7:10].transpose(0, 2, 1)
        for k, slot in enumerate((4, 5, 7, 8), 10):
            a[:, use, slot::11] = weights[:, None, :, k]
    return a


def imitate(rows):
    """Regularized regression of the practice player's actual increments."""
    xx, yy = [], []
    for e, detail in rows:
        js = np.flatnonzero(e["phase"][:, 0])
        b = e["phase"][js]
        ids = js+e["r"]["start"]
        u = e["tape"][:, 1:4]-e["origin"]
        v = u[ids-1]-u[ids-2]
        z = np.clip((detail[ids, 3:6]-.45)/.32, -1.5, 1.5)
        q = detail[:, 6:9]/STEP
        state = np.stack([u[ids-1]/24., v/8., np.clip((u[ids-1]+e["origin"]-q[ids])/16., -2., 2.),
                          (q[ids]-q[ids-1])/8.], axis=2)
        xx.append(np.concatenate([np.broadcast_to(b[:, None, :], (len(js), 3, 7)),
                                  z[:, :, None]*b[:, None, :3], state], axis=2))
        yy.append(u[ids]-u[ids-1]-.32*v+.10*u[ids-1])
    x, y = np.concatenate(xx), np.concatenate(yy)
    return np.stack([np.linalg.solve(a.T@a+8*np.eye(a.shape[1]), a.T@b)
                     for a, b in zip(x.transpose(1, 0, 2), y.T, strict=True)])


def forecast_drift(e, u, q):
    """Mean absolute count change over adjacent complete observed return estimates."""
    pairs = [(j, e["cross"][n+1]) for n, j in e["cross"].items() if n+1 in e["cross"]]
    if not pairs:
        return np.zeros((len(u), 0, 2))
    a, b = np.array(pairs).T+e["r"]["start"]
    return np.stack([abs(u[:, a-1, 1:4]-u[:, b-1, 1:4]).mean(axis=2),
                     abs(q[:, a, :3]-q[:, b, :3]).mean(axis=2)/STEP], axis=2)


def heights(h, end):
    """Consecutive physical rises independent of the powered speed gate."""
    a = h[..., 1:, :]
    return np.cumprod((a[..., 3] > 0) & (a[..., 3] < end) & (a[..., 1] >= .045), axis=-1).sum(-1)
