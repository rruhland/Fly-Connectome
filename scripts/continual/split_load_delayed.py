"""CL1928 post hoc. Separate credit for a forecast from credit for an offset estimate."""
import argparse
import gzip
from pathlib import Path
from time import process_time

import numpy as np

from . import split_load_blend as blend
from . import split_load_trial as study

ROOT = study.ROOT
RESULT = ROOT/"delayed.json.gz"
SUMMARY = ROOT/"delayed_summary.json"
ROLES = ("raw", "full", "reverse")


class Delayed(blend.Blend):
    """One update per movement at the final receipt, after all decisions."""

    def __init__(self, prior, role):
        super().__init__(prior, "full")
        self.invert = role == "reverse"
        self.credit = np.zeros((2, 3))

    def estimate(self):
        # Only the load amplitude is expressed in CL1867's motor.
        a, b = self.split.estimate(), self.original.estimate()
        i = study.old.HISTORY
        z = np.exp(self.credit.min(axis=0)-self.credit)
        t = z[int(self.invert)]/z.sum(axis=0)
        out = b.copy()
        out[:, i:] *= 1.-t[:, None]
        out[:, i] += t*a[:, -1]
        return out

    def observe(self, increment):
        super().observe(increment)
        if self.age == 5:
            self.fifth = np.stack([self.split.estimate()[:, -1],
                                   self.original.estimate()[:, study.old.HISTORY:].sum(axis=1)])

    def finish(self):
        if self.age >= 5:
            endpoint = self.split.q-self.split.x[:, 0]
            self.credit += abs(self.fifth-endpoint)
        super().finish()


def player(prior, role):
    a = blend.Compensator(prior, "raw" if role == "raw" else "full")
    if role != "raw":
        a.model = Delayed(prior, role)
    return a


def run():
    data = study.read(study.RESULT)
    prior = study.old.prior(study.read(study.LIB)["models"]["broad"])
    result, summary = {}, {}

    def windows(group):
        return dict(all=group, later=[r for r in group if r["slot"] > 0],
                    **{label: [r for r in group if r["slot"] == i]
                       for i, label in enumerate(study.SLOTS[:-1])})

    for name, group in data["panels"].items():
        rows = []
        for r in group:
            if r["slot"] == 6:
                continue
            if not r["slot"]:
                actors = [player(prior, role) for role in ROLES]
            exp = {k: r[k] for k in ("group", "schedule", "body", "slot", "task", "key")}
            exp.update(u=np.vstack([r["prefix"], np.array(r["u"])[:, 0]]),
                       law={k: np.array(v) for k, v in r["law"].items()},
                       force=np.array(r["load"]))
            out = study.sim.play(exp, "combined", actors)
            np.testing.assert_array_equal(out["q"][:, 0], np.array(r["q"])[:, 0])
            np.testing.assert_array_equal(out["target"], r["target"])
            out["credit_after"] = np.stack([a.model.credit for a in actors[1:]])
            out["fifth"] = np.stack([a.model.fifth for a in actors[1:]])
            rows.append(out)
        with study.patch.object(study.score, "windows", windows):
            summary[name] = study.score.analyze(rows, ROLES)
        result[name] = rows
        print(name, process_time(), flush=True)
    return dict(roles=ROLES, panels=result), summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    study.verify()
    pin = ROOT/"delayed.sha256"
    files = [study.PINS, blend.PINS, ROOT/"DELAYED.md", ROOT/"audit.json",
             Path(__file__).resolve().relative_to(Path.cwd())]
    lock = "".join(f"{study.digest(p)}  {p}\n" for p in files)
    if record:
        with pin.open("x") as f:
            f.write(lock)
    if pin.read_text() != lock:
        raise ValueError("Inputs changed")
    data, stats = run()
    raw = study.trial.encode(data)
    summary = study.trial.encode(stats, indent=2)
    if record:
        with RESULT.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=5))
        with SUMMARY.open("xb") as f:
            f.write(summary)
    else:
        assert raw == gzip.decompress(RESULT.read_bytes())
        assert summary == SUMMARY.read_bytes()
    print("CPU", process_time())
