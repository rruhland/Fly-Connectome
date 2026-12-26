"""CL1526. Causal command and encoder differences, indexed by issued interval.

Row j consumes u[j] after read j, predicts q[j+1]-q[j], and can use encoder
increments only through read j. Each tape starts from a shared history.
"""
import numpy as np

LAGS = 8
JOINTS = 5
ORIGIN = 4
RIDGE = .001
HZ = 60


def references(initial, rates, limits):
    """Integrate each branch independently, applying position limits at every step."""
    stride, lo, hi = limits
    levels = np.empty((len(rates), rates.shape[1]+1, JOINTS))
    levels[:, 0] = initial
    for j, u in enumerate(rates.transpose(1, 0, 2)):
        levels[:, j+1] = np.clip(levels[:, j]+stride*np.clip(u, -.8, .8), lo, hi)
    return levels


def design(commands, movement):
    """Return tape × interval × {command, encoder} × joint × lag."""
    if commands.shape != movement.shape:
        raise ValueError('Commands and movement must cover the same intervals')
    history = np.stack([commands, movement], axis=2)
    padded = np.pad(history, ((0, 0), (LAGS, 0), (0, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, LAGS, axis=1)
    # The encoder history is delayed one interval relative to command.
    return np.stack([windows[:, 1:, 0], windows[:, :-1, 1]], axis=2)[..., ::-1]


def excitation(rows):
    x = rows.reshape(len(rows), -1)
    s = np.linalg.svd(x, compute_uv=False)
    rank = np.sum(s > np.finfo(float).eps*max(x.shape)*s[0])
    fractions = []
    for i in range(0, JOINTS*LAGS, LAGS):
        other = np.delete(x, i, axis=1)
        residual = x[:, i]-other@np.linalg.lstsq(other, x[:, i], rcond=None)[0]
        total = x[:, i]@x[:, i]
        fractions.append(float(residual@residual/total) if total else None)
    return dict(rows=len(x), rank=int(rank), singular=s.tolist(), residual_energy=fractions)


def _ridge(x, y):
    return np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]), x.T@y)


def fit(x, y, *, coupled=True, feedback=True):
    """Fit a single linear map. Return zero weights for absent channels."""
    weights = np.zeros((2, JOINTS, LAGS, JOINTS))
    active = weights if feedback else weights[:1]
    a = x[:, :len(active)]
    if coupled:
        active[:] = _ridge(a.reshape(len(a), -1), y).reshape(active.shape)
    else:
        for i in range(JOINTS):
            own = a[:, :, i].reshape(len(a), -1)
            if feedback:
                # Duplicate five times with fixed total feature energy. Collapse
                # the repeated weights back to the original feature coordinates.
                dup = np.tile(own, JOINTS)/np.sqrt(JOINTS)
                w = _ridge(dup, y[:, i]).reshape(JOINTS, -1).sum(0)/np.sqrt(JOINTS)
            else:
                w = _ridge(own, y[:, i])
            active[:, i, :, i] = w.reshape(len(active), LAGS)
    return weights


def rollout(commands, weights):
    """Predict encoder increments from a predeclared tape. No encoder input."""
    history = np.zeros((len(commands), 2, JOINTS, LAGS))
    y = np.zeros_like(commands)
    w = weights.reshape(-1, JOINTS)
    for j in range(commands.shape[1]):
        history[..., 1:] = history[..., :-1].copy()
        history[:, 0, :, 0] = commands[:, j]
        history[:, 1, :, 0] = y[:, j-1] if j else 0.
        y[:, j] = history.reshape(len(commands), -1)@w
    return y


def predict(prefix, commands, center, responses):
    """Independent center forecast plus learned branch changes, in joint angles.

    commands contains the applied increments starting at the cue. The center
    filter is command-only. Only the center's last measured pose is needed.
    """
    if prefix.shape != (ORIGIN+1, JOINTS) or np.any(center[1]):
        raise ValueError('Need the shared prefix and a command-only center')
    if not np.all(commands[:, :ORIGIN] == commands[0, :ORIGIN]):
        raise ValueError('Branches diverged before optical revision')
    base = rollout(commands[:1], center)
    delta = commands[1:]-commands[:1]
    outputs = {}
    for name, weights in responses.items():
        velocity = np.concatenate((base, base+rollout(delta, weights)))
        q = np.empty((len(commands), commands.shape[1]+1, JOINTS))
        q[:, :ORIGIN+1] = prefix
        q[:, ORIGIN+1:] = prefix[-1]+np.cumsum(velocity[:, ORIGIN:], axis=1)
        outputs[name] = q
    return outputs


def measure(q, reads, forecast, pose, shift):
    """CL319 point-speed estimate, loft (degrees), center mismatch (mm)."""
    f = np.asarray(forecast[:6])
    t = reads[:, None]/HZ-f[2]
    v = f[3:]
    acceleration = -.13*np.linalg.norm(v)*v-[0., 0., 9.81]
    ball = np.array([f[0], -1.53, f[1]])+t*(v+.5*t*acceleration)
    pair = q[:, np.stack((reads-1, reads), axis=1)]
    blade = pose(pair.reshape(-1, JOINTS)).reshape(*pair.shape[:-1], 6)
    now = blade[:, :, 1]
    motion = HZ*(now-blade[:, :, 0])
    side = np.sign(now[..., 4:5])
    normal = side*now[..., 3:]
    offset = ball-shift-now[..., :3]
    speed = (motion[..., :3]*normal-side*motion[..., 3:]*offset).sum(-1)
    loft = np.degrees(np.arcsin(normal[..., 2].clip(-1., 1.)))
    miss = 1000*np.linalg.norm(offset-.026*normal, axis=-1)
    return np.stack((speed, loft, miss), axis=-1)


def contrasts(values):
    center, positive, negative = values
    a, b = positive-center, negative-center
    return np.stack((a, b, (a-b)*.5, (a+b)*.5))
