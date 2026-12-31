"""CL2011. Lock model, comparisons and complete unsealed development rosters."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import small_wave_trial as trial
from .small_wave_diagnose import ROOT, last, load, save

LOCK = ROOT/"inputs.sha256"
BASE = ("prior", "initial", "once", "frozen")
MODES = {"weak": (*BASE, "learned"), "ordinary": BASE, "change": BASE}


def plain(seed, n, offers, groups):
    spec = last.pilot.settings(seed, n, offers, groups)
    spec.pop("error")
    return spec


def rosters():
    weak = trial.roster(201120, 24, 5, ("weak", "slow_weak"))
    ordinary = plain(201122, 30, 6, last.GROUPS)
    swap = plain(201124, 12, 9, ("weak", "lively", "slow_weak", "lively"))
    rng = np.random.default_rng(201125)
    for name, p in zip(swap["groups"], swap["params"], strict=True):
        p[3:6,109] = rng.uniform(*((.53,.60) if name=="lively" else (.70,.78)))
    return dict(weak=weak, ordinary=ordinary, change=swap)


def pins():
    files = {ROOT/f for f in ("PROTOCOL.md", "PRACTICE.md", "COMPARE.md", "diagnosis.json.gz",
                               "fit.npz", "pilot.json.gz", "roster.json.gz")}
    files.update(Path("scripts/continual")/f"small_wave{s}.py"
                 for s in ("", "_diagnose", "_practice", "_trial", "_panel"))
    files.add(Path("scripts/continual/rebound_motion.py"))
    for name in ("files.sha256", "inputs.sha256"):
        earlier = last.ROOT/name
        files.add(earlier)
        for line in earlier.read_text().splitlines():
            digest, path = line.split("  ", 1)
            if sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError(path)
            files.add(Path(path))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def lock():
    save(ROOT/"roster.json.gz", rosters())
    with LOCK.open("x") as stream:
        stream.write(pins())


def play(name):
    if pins()!=LOCK.read_text():
        raise ValueError("Changed input")
    roster = load(ROOT/"roster.json.gz")[name]
    if last.earlier.encode(roster)!=last.earlier.encode(rosters()[name]):
        raise ValueError("Changed roster")
    result = trial.play(roster, MODES[name])
    save(ROOT/f"{name}.json.gz", dict(name=name, lock=sha256(LOCK.read_bytes()).hexdigest(),
                                       **result))


if __name__=="__main__":
    for key in sys.argv[1:]:
        lock() if key=="lock" else play(key)
