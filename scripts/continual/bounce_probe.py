"""Score verified 30 Hz stream exchanges without access to hardware or ball events."""
from copy import deepcopy

import numpy as np

from .bounce_body import vector
from .bounce_lag import WIDTH, impulse
from .bounce_servo import AXES


class StreamResponse:
    """Per-axis finite impulse response on issued increments with a table prior."""
    def __init__(self, prior=None):
        n = WIDTH//2
        prior = np.zeros(n) if prior is None else np.asarray(prior, dtype=float)
        if prior.shape != (n,) or not np.isfinite(prior).all():
            raise ValueError("Invalid transfer coefficients")
        self.gram = np.tile(np.eye(n)*2., (5, 1, 1))
        self.rhs = self.gram @ prior
        self.n = 0

    def coefficients(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]

    def predict(self, changes):
        return np.sum(self.coefficients()*changes, axis=1)

    def learn(self, changes, motion):
        x = changes/.004
        self.gram += x[:, :, None]*x[:, None, :]
        self.rhs += x*vector(motion)[:, None]/.004
        self.n += 1


def seeded(table, earlier):
    """Project the public 60 Hz kernel onto every other command slot."""
    return StreamResponse(impulse(earlier, impulse(table))[::2])


def examples(rows):
    """Use readback, never requested float steps. Gaps discard temporal context."""
    changes = np.zeros((5, WIDTH//2))
    velocity = np.zeros(5)
    for old, new in zip(rows, rows[1:]):
        times = [old[k] for k in ("start", "sampled", "before_write", "ack")] + [new["sampled"]]
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Invalid exchange timing")
        dt = new["sampled"] - old["sampled"]
        issued = vector(old["issued"][:5])
        if (old["late"] or not .016 <= dt <= .055 or
                not np.allclose(issued, vector(new["ref"][:5]), rtol=0., atol=1.e-8)):
            changes.fill(0.)
            velocity.fill(0.)
            continue
        changes[:, 1:] = changes[:, :-1].copy()
        changes[:, 0] = issued - vector(old["ref"][:5])
        movement = vector(new["q"][:5]) - vector(old["q"][:5])
        yield changes.copy(), velocity.copy(), movement, dt
        velocity = movement.copy()


def score(data, prior, history=()):
    """Replay complete earlier sessions, then evaluate the last 30% of this one."""
    axis = AXES.index(data["axis"])
    warm = deepcopy(prior)
    for past in history:
        if past["demo"] != data["demo"]:
            raise ValueError("Cannot mix physical and simulated feedback")
        for x, _, y, _ in examples(past["exchanges"]):
            warm.learn(x, y)
    prior_updates = warm.n
    pairs = list(examples(data["exchanges"]))
    end = int(.7*len(pairs))
    result = dict(pairs=len(pairs), previous_pairs=prior_updates,
                  dropped=max(0,len(data["exchanges"])-1-len(pairs)))
    if end < WIDTH or len(pairs)-end < 5:
        return result
    cold = StreamResponse()
    for x, _, y, _ in pairs[:end]:
        warm.learn(x, y)
        cold.learn(x, y)
    frozen = deepcopy(warm)
    errors = []
    for x, velocity, y, _ in pairs[end:]:
        pred = dict(transferred=prior.predict(x), online=warm.predict(x),
                    frozen=frozen.predict(x), cold=cold.predict(x),
                    still=np.zeros(5), last_motion=velocity)
        errors.append({key: abs(float(np.rad2deg(val[axis]-y[axis]))) for key,val in pred.items()})
        warm.learn(x, y)
        cold.learn(x, y)
    delta = np.array([x[axis,0] for x, *_ in pairs])
    motion = np.array([y[axis] for _,_,y,_ in pairs])
    # A repetitive probe may be consistent with several alignments. Only
    # report a descriptive shift when input and measured response both vary.
    shift = None
    if (len(pairs) == len(data["exchanges"])-1 and np.ptp(motion) > .001
            and np.ptp(delta) > .001):
        alignment = []
        for k in range(WIDTH//2):
            u, v = delta[:len(delta)-k], motion[k:]
            if np.std(u) > 1.e-6 and np.std(v) > 1.e-6:
                alignment.append((float(np.corrcoef(u, v)[0,1]), k))
        if alignment and max(alignment)[0] > .3:
            corr, k = max(alignment)
            shift = dict(extra_intervals=k, correlation=round(corr,3))
    return dict(result, scored=len(errors), association=shift,
                sample_ms_p50_p95=np.percentile([t*1000 for *_,t in pairs], [50,95]).round(2).tolist(),
                mae_deg={k:round(float(np.mean([r[k] for r in errors])),6) for k in errors[0]})
