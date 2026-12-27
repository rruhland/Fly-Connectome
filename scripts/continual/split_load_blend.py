"""CL1928 follow-up. Express a joint adaptation according to prior forecast error."""
import argparse
import gzip
from hashlib import sha256
from time import process_time
from pathlib import Path

import numpy as np

from . import split_load_trial as study
from . import split_load as model
from . import body_surprise as old
from .body_surprise_action import Compensator

ROLES = ("raw", "full", "equal", "reverse")
ROOT = study.ROOT
RESULT = ROOT/"blend.json.gz"
SUMMARY = ROOT/"blend_summary.json"
PINS = ROOT/"blend.sha256"


class Blend:
    """Combine on a common trajectory. Never assign another actor's prediction errors."""

    def __init__(self, prior, role):
        if role not in ROLES[1:]:
            raise ValueError(role)
        self.role = role
        self.split = model.JointMemory(prior)
        self.original = old.Memory(prior)
        self.cost = np.zeros((2, 3))

    def power(self):
        if self.role == "equal":
            return np.full(3, .5)
        z = np.exp(self.cost.min(axis=0)-self.cost)
        return z[int(self.role == "reverse")]/z.sum(axis=0)

    def begin(self):
        self.split.begin()
        self.original.begin()
        self.history = [self.power()]
        self.age = 0

    def estimate(self):
        a = self.split.estimate()
        b = self.original.estimate()
        mid = old.HISTORY
        out = b.copy()
        t = self.power()
        out[:, :mid] += t[:, None]*(a[:, :mid]-b[:, :mid])
        out[:, mid:] *= 1.-t[:, None]
        out[:, mid] += t*a[:, -1]
        return out

    def predict(self, issued, *, active=True):
        x = self.split.predict(issued, active=active)
        y = self.original.predict(issued, active=active)[0]
        self.age += int(active)
        self.pair = np.stack([x, y])
        return y+self.power()*(x-y)

    def observe(self, increment):
        self.original.observe(increment)
        self.split.observe(increment)
        if 0 < self.age <= 5:
            self.cost += abs(self.pair-increment)
            self.history.append(self.power())

    def finish(self):
        self.original.finish()
        self.split.finish()


def player(prior, role):
    a = Compensator(prior, "raw" if role == "raw" else "full")
    if role != "raw":
        a.model = Blend(prior, role)
    return a


def desk(rows, prior):
    learners = {r: Blend(prior, r) for r in ROLES[1:]}
    result = []
    for row in rows:
        u = np.array(row["u"])
        y = np.diff(row["q"], axis=0)
        prediction, weights = {}, {}
        for name, actor in learners.items():
            actor.begin()
            series = []
            for issued, outcome in zip(u, y, strict=True):
                series.append(actor.predict(issued))
                actor.observe(outcome)
            actor.finish()
            prediction[name] = np.stack(series)
            weights[name] = actor.history
        result.append(dict(id=row["id"], actual=y, predictions=prediction, weights=weights))
    return result


def run():
    earlier = study.read(study.RESULT)
    prior = old.prior(study.read(study.LIB)["models"]["broad"])
    data = dict(pins=study.digest(PINS), roles=ROLES, panels={},
                desk=desk(study.read(study.SOURCE)["desk"], prior))
    for name, group in earlier["panels"].items():
        rows = []
        for r in group:
            if not r["slot"]:
                actors = [player(prior, k) for k in ROLES]
            # Reconstruct the prior plan. Public writes alone supply the requests.
            exp = {k: r[k] for k in ("group", "schedule", "body", "slot", "task", "key")}
            exp.update(u=np.vstack([r["prefix"], np.array(r["u"])[:, 0]]),
                       law={k: np.array(v) for k, v in r["law"].items()},
                       force=np.array(r["load"]))
            out = study.sim.play(exp, "combined", actors)
            for key in ("u", "q", "actual"):
                np.testing.assert_array_equal(out[key][:, 0], np.array(r[key])[:, 0])
            np.testing.assert_array_equal(out["target"], r["target"])
            out["weights"] = [a.model.history for a in actors[1:]]
            rows.append(out)
        data["panels"][name] = rows
        print(name, process_time(), flush=True)
    return data


def report(data):
    with study.patch.object(study, "ROLES", ROLES):
        summary = study.summarize(data)
    for name, group in data["panels"].items():
        for slot, label in enumerate(study.SLOTS):
            selected = [r for r in group if r["slot"] == slot]
            w = np.array([r["weights"][0] for r in selected])
            summary["panels"][name][label]["full"]["mean_weights"] = w.mean(axis=0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    study.verify()
    files = [ROOT/"ARBITRATION.md", study.PINS, study.RESULT, Path(__file__).resolve().relative_to(Path.cwd())]
    lock = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files)
    if record:
        with PINS.open("x") as f:
            f.write(lock)
    if PINS.read_text() != lock:
        raise ValueError("Follow-up inputs changed")
    data = run()
    raw = study.trial.encode(data)
    summary = study.trial.encode(report(data), indent=2)
    if record:
        with RESULT.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=5))
        with SUMMARY.open("xb") as f:
            f.write(summary)
    else:
        assert raw == gzip.decompress(RESULT.read_bytes())
        assert summary == SUMMARY.read_bytes()
    print("CPU", process_time())


if __name__ == "__main__":
    main()
