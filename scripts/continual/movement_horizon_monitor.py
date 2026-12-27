"""Read-only forecasts for already issued commands. No motor or stop authority."""
import numpy as np

from .response_library import Library

ROLES = ("carry", "reset", "fixed", "nominal", "last_speed", "zero")
HORIZONS = (1, 3, 8)


class ReceiptMonitor:
    """Forecast total travel from before this write if the command then holds."""

    def __init__(self, library, goal):
        self.carry = Library(library)
        self.reset_model = Library(library, "reset")
        self.fixed = np.stack((library.mean(axis=0), goal))

    def start(self):
        self.carry.start()
        self.reset_model.start()
        self.previous = None

    def observe(self, q, u):
        # Library.step uses q only to score the previously issued u.
        learned = []
        for actor in (self.carry, self.reset_model):
            actor.step(q, u)
            learned.append(np.einsum("ab,abk->ak", actor.p, actor.models))
        response = np.concatenate((np.stack(learned), self.fixed))
        prior = np.zeros(3) if self.previous is None else np.abs(q-self.previous)
        self.previous = np.array(q, float)
        increments = np.stack([
            (response[:, :, k:]*self.carry.x[:, :8-k]).sum(-1) for k in range(8)])
        movement = abs(increments).cumsum(0).max(2)
        return {k: np.r_[movement[k-1], prior.max()*k, 0.] for k in HORIZONS}

    def finish(self, q):
        for actor in (self.carry, self.reset_model):
            actor.step(q)


def desk(library):
    models = {k: np.asarray(v) for k, v in library["models"].items()}
    reader = ReceiptMonitor(models["broad"], models["narrow"].mean(0))
    movements = []
    for record in library["desk"]["rows"]:
        q, u = np.array(record["q"]), np.array(record["u"])
        assert q.shape == (len(u)+1, 3)
        reader.start()
        forecasts = [reader.observe(x, du) for x, du in zip(q[:-1], u, strict=True)]
        reader.finish(q[-1])
        # Select a held command only after all forecasts have been sealed.
        last = int(np.flatnonzero(u.any(1))[-1])
        row = dict(id=record["id"], last=last, available=len(u)-last, grades={})
        for k, estimate in forecasts[last].items():
            if last+k <= len(u):
                actual = abs(np.diff(q[last:last+k+1], axis=0)).sum(0).max()
                row["grades"][k] = dict(actual=actual, forecast=estimate,
                                        error=abs(estimate-actual))
        movements.append(row)
    assert [m["id"] for m in movements] == list(range(41, 59))
    out = {}
    for name, rows in (("all", movements), ("first", movements[:1]), ("early", movements[1:10]),
                       ("later", movements[10:])):
        out[name] = {}
        for k in HORIZONS:
            error = [r["grades"][k]["error"] for r in rows if k in r["grades"]]
            out[name][k] = dict(n=len(error), mae=np.mean(error, axis=0) if error else None,
                                missing=[r["id"] for r in rows if k not in r["grades"]])
    return dict(roles=ROLES, rows=movements, stats=out)
