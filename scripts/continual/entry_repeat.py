"""CL1872. Repeat the controller comparison on a new responsive release roster."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import cycle_entry as motor
from .cycle_entry import sessions, old, trial, films, pair, fresh

ROOT = Path("artifacts/cl1872_entry_repeat")
FIRST = 187201
SLOTS = range(28)


def profile(i):
    # Same switch pattern as CL1863. Offset only this setup's RNG, not the simulator.
    rng = np.random.default_rng
    with patch.object(np.random,"default_rng",lambda seed:rng(seed+90000)):
        return fresh.setup(i)


def inputs():
    return [*motor.inputs(),ROOT/"PROTOCOL.md",Path(__file__),motor.ROOT/"results.json.gz"]


def path(i,k):
    return ROOT/k/f"{fresh.mode(i)}-{i}.json.gz"


def eligible(i):
    if i>=24:
        return True
    r, = pair.read(path(i,"landing"))
    return motor.entry(r) is not None


@contextmanager
def config(i,k,law):
    dest = ROOT/k
    updates = dict(JS=motor.JS,policy=lambda:np.array(law,dtype=object))
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=lambda j:fresh.response(j+120),
                         profile=profile,launch=fresh.launch,group=lambda j:(j//4)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),dest),
          (patch.multiple(trial,**updates) if k=="join" else nullcontext())):
        yield


def generate(which):
    law = motor.weights()
    for i in SLOTS:
        if i%2!=which:
            continue
        for k in ("landing","join"):
            if k=="join" and not eligible(i):
                continue
            dest = ROOT/k
            if (dest/f"cost-{fresh.mode(i)}-{i}.json").exists():
                continue
            dest.mkdir(exist_ok=True)
            sources = inputs()+([path(i,"landing")] if k=="join" else [])
            with config(i,k,law):
                trial.generate(i,fresh.mode(i),films.src.pins(sources))


if __name__=="__main__":
    generate(int(sys.argv[1]))
