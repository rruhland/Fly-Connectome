"""CL2079. Offline identification from the original 10 known public activations."""
from dataclasses import dataclass
import csv
from hashlib import sha256
import io
import json
import subprocess
import time

import numpy as np
from scipy.optimize import least_squares

from .wrist_clock79 import ROOT, AXES, SCALE, COLUMNS, replay

SOURCE = ("aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:"
          "artifacts/real_bouncing/desk65/readings.csv")
DIGEST = "51d398bea6233bae466690045d460c6696e69ab07e6838a22b85e893bf622720"
PROTOCOL = "54affa7489756cc8972c27ade74e41002c537b187503ba41f0337941b779f805"


@dataclass(frozen=True)
class Tape:
    key: int
    rows: np.ndarray  # reset, pre, post, command (3)
    q: np.ndarray  # measured after each row
    wrote: np.ndarray
    cost: np.ndarray  # read through acknowledgement (ms), including last completed row

    @property
    def u(self):
        return self.rows[:, 3:]

    @property
    def ms(self):
        return np.r_[0., np.cumsum(self.rows[:, 1:3].sum(1)) * 1000]


def recordings(keys):
    raw = subprocess.check_output(["git", "show", SOURCE])
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Wrong Desk 65 extract")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    tapes = []
    for k in keys:
        group = [r for r in rows if int(r["id"]) == k]

        def column(name):
            return np.array([float(r[name]) for r in group])

        def counts(prefix):
            return np.rint(np.stack([column(f"{prefix}_{a}_deg") for a in AXES], axis=1) / SCALE)

        q, u = counts("enc"), counts("cmd")
        read = np.diff(column("read_ms"))
        ack = sum(column(s + "_ms") for s in ("sense", "choose", "convert", "ack"))
        wrote = column("wrote").astype(bool)
        if (q[0].any() or (read < ack[:-1]).any() or not (u[0] < 0).all()
                or np.any(np.diff(u, axis=0)[~wrote[1:]])):
            raise ValueError(f"Unexpected exchange in {k}")
        inputs = np.column_stack([np.arange(len(read)) == 0, ack[:-1] * .001,
                                  (read - ack[:-1]) * .001, u[:-1]])
        tapes.append(Tape(k, inputs, q[1:], wrote[:-1], column("read_duration_ms") + ack))
    return tapes


def fit(tapes, kind):
    """Elbow first. Other joints may react to the predicted elbow acceleration."""
    if kind not in {"lag", "uncoupled", "coupled"}:
        raise ValueError(kind)
    rows = np.concatenate([t.rows for t in tapes])
    truth = np.concatenate([t.q for t in tapes])
    previous = np.arange(len(rows)) - 1
    previous[rows[:, 0] > 0] = len(rows)
    lag = kind == "lag"
    p = np.tile([45., 35., .65, 3., 0., 1., 2.e4, 0.], (3, 1))
    lower = np.array([1., 7., .2, 0., -1., .70, 3400., -.8])
    upper = np.array([135., 95., 1.5, 12., 1., 1.30, 65000., .8])
    scales = np.array([30., 30., .45, 4., 1., .20, 2.e4, .35])
    starts = ([(65., 20.), (35., 12.)] if lag else [(55., 46.), (25., 25.)])
    diagnostics = {}
    for axis in (1, 0, 2):
        free = [0, 1, 3, 4, 5] if lag else list(range(7))
        if kind == "coupled" and axis != 1:
            free.append(7)
        center = p[axis].copy()

        def residual(values):
            params = np.r_[p.ravel(), float(lag), 0., 0.]
            params[axis * 8 + np.array(free)] = values
            e = replay(params, rows)[:, axis] - truth[:, axis]
            delta = e - np.r_[e, 0.][previous]
            return np.r_[e / 2.5, delta / 2., (values - center[free]) / scales[free]]

        fitted = []
        for delay, rate in starts:
            initial = center.copy()
            initial[:2] = delay, rate
            result = least_squares(residual, initial[free], bounds=(lower[free], upper[free]),
                                   x_scale=scales[free], diff_step=1.e-4, loss="soft_l1",
                                   max_nfev=80, ftol=2e-6)
            fitted.append(result)
        best = min(fitted, key=lambda r: r.cost)
        diagnostics[AXES[axis]] = [dict(cost=float(r.cost), evaluations=r.nfev,
                                        status=int(r.status)) for r in fitted]
        p[axis, free] = best.x
    return np.r_[p.ravel(), float(lag), 0., 0.], diagnostics


def train():
    if sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Protocol mismatch")
    earlier = recordings(range(41, 51))
    models, fits, omitted = {}, {}, []
    for key in ["lag", "uncoupled", "coupled"] + [f"omit_{t.key}" for t in earlier]:
        train_on = [t for t in earlier if key != f"omit_{t.key}"]
        kind = key if len(train_on) == 10 else "coupled"
        model, fits[key] = fit(train_on, kind)
        models[key] = model.tolist()
        if len(train_on) < 10:
            test = next(t for t in earlier if key == f"omit_{t.key}")
            omitted.append(np.abs(replay(model, test.rows) - test.q))
    for name, option in [("positive_wait", -2), ("coalesce", -1)]:
        models[name] = models["coupled"].copy()
        models[name][option] = 25. if option == -2 else 20.
    errors = np.concatenate(omitted)
    return dict(columns=COLUMNS, source=SOURCE, source_sha256=DIGEST, protocol_sha256=PROTOCOL,
                ids=[t.key for t in earlier], bodies=models, fits=fits,
                omitted_p90_counts=np.quantile(errors, .90, axis=0).tolist())


def save(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"{path} differs from reproduction")
    else:
        with path.open("x") as f:
            f.write(data)


if __name__ == "__main__":
    start = time.process_time()
    payload = train()
    save(ROOT / "bodies.json", payload)
    print("Training CPU seconds", round(time.process_time() - start, 3))
