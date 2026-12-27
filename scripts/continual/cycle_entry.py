"""CL1869. Compose two learned joint responses on the public first flight."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import arc_choice_play as fresh
from .arc_choice_play import original, pair, governor, sessions, trial, old, films

ROOT = Path("artifacts/cl1869_cycle_entry")
JS = Path(__file__).with_suffix(".cjs")
PANELS = dict(original=(8,6), varied=(6,4), change=(6,4))
PLAYER = sessions.base.player
MOTOR = governor.screen.motor.rate


def inputs():
    return [*fresh.inputs(), Path(__file__), ROOT/"PROTOCOL.md", JS, Path(fresh.__file__),
            Path(MOTOR.__file__), Path(governor.screen.__file__), PLAYER.FIT,
            Path(PLAYER.fit.__file__), Path(governor.__file__)]


def donor(name,i):
    if name=="change":
        return fresh.ROOT/"landing"/f"active-{i}.json.gz"
    return sessions.source(name,i,"reset")


def prior(name,i):
    return sessions.base.source(i,"prior")


def cyclic(name,i):
    if name=="change":
        return fresh.ROOT/"governed"/f"active-{i}.json.gz"
    if name=="varied":
        return original.FOLDER/f"active-{i}.json.gz"
    flag = pair.read(original.ROOT/"generation.json.gz")["first"][i]
    if flag is None:
        return prior(name,i)
    return original.ROOT/"camera"/str(i//24)/f"active-{i%24}.json.gz"


def folder(name,i):
    return ROOT/f"{name}-{i//24}"


def mode(name,i):
    return fresh.mode(i) if name=="change" else "active"


def weights():
    fit = governor.screen.weights()
    landing = json.loads(PLAYER.FIT.read_bytes())["w"]
    return dict(landing=landing,w=fit["base"],generic=fit["taps"].tolist())


@contextmanager
def config(name,i,law):
    dest = folder(name,i)
    if name=="change":
        with (patch.object(sessions.study,"slot",lambda j:j),fresh.config(i,"landing",None)):
            with (patch.object(old,"ROOT",dest),
                  patch.multiple(trial, ROOT=dest, JS=JS, policy=lambda:np.array(law,dtype=object))):
                yield
    else:
        with (sessions.config(name,i,"reset",None),patch.object(old,"ROOT",dest),
              patch.multiple(trial, ROOT=dest, JS=JS, policy=lambda:np.array(law,dtype=object))):
            yield


def frames(r):
    return [x for x in r["trace"][16:] if x["started"] and not x["stopped"] and x.get("choice")]


def entry(r):
    timeline = frames(r)
    j, _ = MOTOR.clock(timeline)
    if j is not None:
        return timeline[j]["i"]


def visits():
    for name,(groups,width) in PANELS.items():
        for i in range(groups*width):
            yield name,i
    for i in range(24,28):
        yield "change",i


def generate():
    files = inputs()
    params = weights()
    pins = films.src.pins(files)
    for name,i in visits():
        kind, dest = mode(name,i), folder(name,i)
        if kind=="active":
            r, = pair.read(donor(name,i))
            if entry(r) is None:
                continue
        cost = dest/f"cost-{kind}-{i%24 if kind=='active' else i}.json"
        if cost.exists():
            continue
        dest.mkdir(exist_ok=True)
        with config(name,i,params):
            trial.generate(i%24 if kind=="active" else i,kind,pins)


if __name__=="__main__":
    generate()
