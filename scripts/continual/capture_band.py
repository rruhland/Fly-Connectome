"""CL1697. A shoulder response with separate capture and release thresholds."""
import numpy as np

NAMES = ("delay", "retention", "drive", "gain", "width", "hysteresis",
         "lookahead", "restitution", "decay")
LOW = np.array([0., .00, .05, .5, 0., 0., 0., 0., 0.])
HIGH = np.array([4., .97, .95, 1.5, 6., 6., 1., .8, .8])
MODES = ("capture", "stop", "fixed", "linear")


def simulate(commands, parameters, mode="capture"):
    """Unrounded position at each read, axes time, model, trial, in counts.

    Commands selected at read i can first affect position at i+1.
    No measured position, phase clock, or actual trial length is needed.
    """
    u = np.asarray(commands, float)
    p = np.asarray(parameters, float)
    if u.ndim != 2 or not u.size or p.ndim != 2 or not p.size or p.shape[1] != len(NAMES):
        raise ValueError("Expected nonempty command and parameter matrices")
    if (mode not in MODES or not np.isfinite(u).all() or not np.isfinite(p).all()
            or np.any(p < LOW) or np.any(p > HIGH)):
        raise ValueError("Invalid mode or values")
    lag, rho, drive, gain, width, extra, ahead, bounce, decay = p.T[:, :, None]
    delay = lag[:, 0].astype(int)
    fraction = lag-delay[:, None]
    if mode == "stop":
        bounce = 0.
    if mode == "fixed":
        ahead = 0.
    history = np.pad(u, ((5, 0), (0, 0)))
    out = np.zeros((len(u), len(p), u.shape[1]))
    moving = False
    q = v = out[0]
    for i in range(len(u)-1):
        j = i+5-delay
        target = gain*((1-fraction)*history[j] + fraction*history[j-1])
        gap = target-q
        free = rho*v + drive*gap
        if mode == "linear":
            v = free
        else:
            # Crossing uses the current delayed target against both endpoints.
            crossed = (gap+v)*gap <= 0.
            close = (gap*v > 0.) & (abs(gap) <= width+ahead*abs(v))
            capture = moving & (crossed | close)
            moving = ~capture & (moving | (abs(gap) > width+extra))
            v = np.where(moving, free, np.where(capture, -bounce*v, decay*v))
        q = q+v
        out[i+1] = q
    return out


def stable(p, mode):
    # Odd symmetry is exact. Positive constant steps cover the negative panel too.
    q = simulate(np.tile(np.arange(5., 26., 5.), (90, 1)), p, mode)
    return (abs(np.diff(q[-16:], axis=0)).sum(axis=0) < .5).all(axis=1)


def search(commands, observed, valid, mode):
    """Return the full bank after filtering sustained cycles on synthetic holds."""
    rng = np.random.default_rng(1697)
    history, scores = [], []
    for i in range(13):
        if i == 0:
            unit = rng.random((32768, len(NAMES)))
        else:
            elite = np.argsort(np.concatenate(scores), kind="stable")[:256]
            parents = np.concatenate(history)[rng.choice(elite, 4096)]
            sigma = .15 * (.012/.15)**((i-1)/11)
            unit = np.clip(parents+rng.normal(0., sigma, parents.shape), 0., 1.)
        costs = []
        for part in np.split(unit, len(unit)//4096):
            p = LOW+part*(HIGH-LOW)
            error = simulate(commands, p, mode)-observed[:, None]
            loss = (error[1:]**2 + 4*np.diff(error, axis=0)**2)*valid[1:, None]
            pooled = loss.sum(axis=(0, 2))/valid[1:].sum()
            pooled[~stable(p, mode)] = np.inf
            costs.append(pooled)
        history.append(unit)
        scores.append(np.concatenate(costs))
    cost = np.concatenate(scores)
    keep = np.isfinite(cost)
    return LOW+np.concatenate(history)[keep]*(HIGH-LOW), cost[keep]
