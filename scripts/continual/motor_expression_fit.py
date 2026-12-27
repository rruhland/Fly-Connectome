"""CL1936. Gradient-free motor practice with fixed CL1928 public load observations."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from . import motor_expression as motor, split_load_trial as old
from . import body_practice_score as score

ROOT = Path("artifacts/cl1936_motor_expression")
FIT = ROOT/"practice.json"
PINS = ROOT/"fit.sha256"
SOURCE = old.RESULT
UNIT = np.zeros(6)
OFFERS = ("stable", "reversed", "absent")


def training():
    data = old.read(SOURCE)
    prior = old.old.prior(old.read(old.LIB)["models"]["broad"])
    rows = []
    for panel in OFFERS:
        for r in data["panels"][panel]:
            if r["slot"] == 6 or r["group"] >= 6:
                continue
            if not r["slot"]:
                learner = motor.split_load.JointMemory(prior)
            u = np.vstack([r["prefix"], np.array(r["u"])[:, 0]])
            law = {k: np.array(x) for k, x in r["law"].items()}
            q = old.trial.plant(law, u, r["delay"], np.array(r["load"]))
            np.testing.assert_array_equal(q[8:], np.array(r["q"])[:, 0])
            learner.begin()
            trace = []
            for j, (step, delta) in enumerate(zip(u, np.diff(q, axis=0), strict=True)):
                if j >= 8:
                    trace.append(learner.estimate()[:, -1])
                learner.predict(step, active=j >= 8)
                learner.observe(delta)
            learner.finish()
            rows.append(dict(**r, bias=trace))
    return rows


class Practice:
    def __init__(self, rows):
        self.n = n = len(rows)
        self.u = np.stack([np.vstack([r["prefix"], np.array(r["u"])[:, 0]]) for r in rows])
        self.load = np.array([r["load"] for r in rows])[:, None]
        self.target = np.array([r["target"] for r in rows])[:, :, None]
        self.trace = np.array([r["bias"] for r in rows])[:, :, None]
        self.law = {k: np.array([r["law"][k] for r in rows])[:, None]
                    for k in rows[0]["law"]}
        self.lag = self.law["lag"][:, 0]+np.array([r["delay"] for r in rows])[:, None]
        self.ri = np.arange(n)[:, None]
        self.raw = self.simulate(UNIT[None])
        np.testing.assert_allclose(self.raw[1][:, :, 0],
                                   np.stack([np.array(r["actual"])[:, 0] for r in rows]), atol=1.e-10)
        np.testing.assert_array_equal(self.raw[0][:, 1:, 0], self.u[:, 8:].cumsum(1))
        self.base = self.metrics(*self.raw)

    def simulate(self, candidates):
        n = len(candidates)
        weights = candidates[None, :, None, :]
        p = np.zeros((40, self.n, 3, n))
        a = np.zeros((self.n, 32, n, 3))
        y, v, g = np.zeros((3, self.n, n, 3))
        gain, slack, speed, omega, decay = [self.law[k] for k in ("gain", "slack", "speed", "omega", "decay")]
        accel, damp = omega**2/8., 1.-2*omega*decay/8.
        origin = self.u[:, :8].sum(axis=1)[:, None]
        reference, pos = np.zeros((2, self.n, n, 3))
        balance = np.zeros((self.n, n))
        previous, before = self.u[:, 7, None], self.u[:, 6, None]
        for t in range(39):
            raw = self.u[:, t, None]
            if t < 8:
                step = raw
            else:
                step = motor.move(weights, raw, self.u[:, t-1, None], previous, before,
                                  pos, origin, reference, self.trace[:, t-8], balance, t >= 24)
                balance += (raw*raw-step*step).sum(axis=-1)
                before, previous = previous, step
                pos += step
                reference += raw
            p[t+1] = p[t]+step.transpose(0, 2, 1)
            cmd = p[np.maximum(0, t+1-self.lag), self.ri, np.arange(3)].transpose(0, 2, 1)*gain
            g = np.clip(g, cmd-slack, cmd+slack)
            target = g+self.load if t >= 8 else g
            for _ in range(8):
                v = np.clip(damp*v+accel*(target-y), -speed, speed)
                y += v/8.
            if t >= 7:
                a[:, t-7] = y
        return p[8:].transpose(1, 0, 3, 2)-origin[:, None], a

    def metrics(self, command, measured):
        err = abs(np.floor(measured[:, 1:]+.5)-self.target[:, 1:]).mean(-1)
        free = (self.load[:, 0] == 0.).all(-1)
        d = dict(mae=err[~free].mean((0, 1)), early=err[~free, :5].mean((0, 1)),
                 neutral=err[free].mean((0, 1)))
        for name, position in (("issued", command), ("measured", measured)):
            values = score.signal(position, np.diff(self.target, axis=1))
            for k in ("speed", "jerk", "rapid", "travel"):
                v = values[k]
                d[name+"_"+k] = v.mean(0) if k != "rapid" else v.sum((0, 2))
        return d

    def evaluate(self, weights):
        d = self.metrics(*self.simulate(weights))
        loss = d["mae"] + .20*d["early"]+.25*d["neutral"]+3.*np.maximum(0., d["neutral"]-.20)
        for name in ("issued", "measured"):
            ratio = {k: d[name+"_"+k]/np.maximum(1.e-8, self.base[name+"_"+k])
                     for k in ("speed", "jerk", "rapid", "travel")}
            loss += (90.*np.maximum(0., abs(ratio["speed"]-1.)-.038)
                     + 16.*np.maximum(0., ratio["jerk"]-.985)
                     + 2.5*np.maximum(0., ratio["rapid"]-.95)
                     + .6*ratio["jerk"])
            if name == "measured":
                loss += 5.*np.maximum(0., ratio["travel"]-1.)
        return {**d, "loss": loss}


def fit():
    p = Practice(training())
    rng = np.random.default_rng(1936002)
    mean = motor.ORIGINAL.copy()
    std = np.array([.24, .24, .18, .12, .09, .16])
    best = None
    trace = []
    for j in range(14):
        proposals = rng.normal(mean, std, (40, 6))
        proposals[0] = mean
        if j == 0:
            proposals[1] = UNIT
        d = p.evaluate(proposals)
        elite = np.argsort(d["loss"])[:8]
        e = proposals[elite]
        entry = dict(weights=e[0], **{k: v[elite[0]] for k, v in d.items()})
        trace.append(entry)
        if best is None or entry["loss"] < best["loss"]:
            best = entry
        if j == 0:
            original = {k: v[0] for k, v in d.items()}
        mean = .2*mean+.8*e.mean(0)
        std = np.maximum(.005, .25*std+.75*e.std(0))
        print(j+1, round(best["mae"], 3), round(best["loss"], 3), round(process_time(), 2),
              flush=True)
    return dict(raw={k: v[0] for k, v in p.base.items()}, original=original, best=best, rounds=trace)


def save(path, data, record):
    raw = old.trial.encode(data, indent=2)
    if record:
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes() != raw:
        raise ValueError(path)


def lock(stamp, files, record):
    paths = [Path(p).resolve().relative_to(Path.cwd()) for p in files]
    lines = "".join(f"{old.digest(p)}  {p}\n" for p in sorted(paths))
    if record:
        with stamp.open("x") as f:
            f.write(lines)
    if lines != stamp.read_text():
        raise ValueError("Locked source changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    old.verify()
    lock(PINS, [motor.__file__, __file__, old.PINS, SOURCE, ROOT/"PROTOCOL.md"], record)
    result = fit()
    save(FIT, result, record)
    print(result["best"], "CPU", process_time())
