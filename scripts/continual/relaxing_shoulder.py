"""CL1661. Offline shoulder dynamics in encoder counts per nominal 30 Hz step."""
import numpy as np

# The ranges describe numerical sensitivity tests, never device settings.
NAMES = ("delay", "retention", "drive", "gain", "spring", "relax", "friction")
LOW = np.array([0., .00, .05, .5, .00, .04, 0.])
HIGH = np.array([4., .97, .95, 1.5, .95, 1., 4.])


def simulate(commands, parameters, *, measured=None):
    """Predict q[i+1] from issued u through i. Optionally replace only past q.

    commands and measured have shape (time, activation), parameters (models, 7).
    The first position and past commands are zero in activation-relative units.
    """
    u, p = np.asarray(commands, float), np.asarray(parameters, float)
    if u.ndim != 2 or p.ndim != 2 or p.shape[1] != len(NAMES) or not len(u):
        raise ValueError("Need a command matrix and one or more parameter rows")
    if not np.isfinite(u).all() or not np.isfinite(p).all() or (p < LOW).any() or (p > HIGH).any():
        raise ValueError("Outside the simulated range")
    if measured is not None:
        measured = np.asarray(measured, float)
        if measured.shape != u.shape or not np.isfinite(measured).all() or measured[0].any():
            raise ValueError("Expected matching zero-start recordings")
    delay, retention, drive, gain, spring, relax, friction = p.T[:, :, None]
    lag = np.floor(delay[:, 0]).astype(int)
    f = delay - lag[:, None]
    history = np.pad(u, ((5, 0), (0, 0)))
    angles = np.zeros((len(u), len(p), u.shape[1]))
    q = v = anchor = angles[0]
    for i in range(len(u)-1):
        if measured is not None:
            q = measured[i]
            v = q-measured[i-1] if i else 0.
        j = i+5-lag
        target = (1-f)*history[j] + f*history[j-1]
        free = retention*v + drive*(gain*target-q) + spring*(anchor-q)
        v = np.sign(free)*np.maximum(0., abs(free)-friction)
        anchor = anchor + relax*(q-anchor)
        q = q+v
        angles[i+1] = q
    return angles


def objective(predicted, measured, valid):
    """Pool only observed transitions, discarding right padding."""
    residual = predicted-measured[:, None, :]
    loss = residual[1:]**2 + 4*np.diff(residual, axis=0)**2
    return (loss*valid[1:, None, :]).sum(axis=(0, 2))/valid[1:].sum()


def fit(training, mode="full"):
    """Derivative-free search. No evaluation tapes are needed."""
    if mode not in ("full", "no_spring", "no_friction"):
        raise ValueError(mode)
    lengths = [len(u) for u, q in training]
    if not lengths or min(lengths) < 2:
        raise ValueError("Need complete intervals")
    valid = np.arange(max(lengths))[:, None] < lengths
    u = np.zeros(valid.shape)
    q = np.zeros_like(u)
    for i, (a, b) in enumerate(training):
        u[:len(a), i] = a
        q[:len(a), i] = b
    rng = np.random.default_rng(1661)
    population = rng.random((256, len(NAMES)))
    best = np.inf
    for _ in range(20):
        p = LOW + (HIGH-LOW)*population
        if mode == "no_spring":
            p[:, 4] = 0.
        if mode == "no_friction":
            p[:, 6] = 0.
        cost = objective(simulate(u, p), q, valid)
        selected = np.argsort(cost, kind="stable")[:32]
        winner = selected[0]
        if cost[winner] < best:
            answer, best = p[winner].copy(), cost[winner]
        elite = population[selected]
        population = np.clip(rng.normal(elite.mean(axis=0), np.maximum(.005, elite.std(axis=0)),
                                        size=population.shape), 0, 1)
    return answer, float(best)
