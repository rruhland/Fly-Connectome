"""CL1857. Chronological use of optical lessons on responsive cameras."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import pair_survival as fit, context_reuse_play as sessions
from .context_reuse_play import base, src, study, trial, motor
from .travel_rate_score import pair, SIZE, STEP

ROOT = Path("artifacts/cl1857_travel_rebound")
JS = Path(__file__).with_suffix(".cjs")
MODEL = fit.ROOT/"fit.json.gz"
SCREEN = fit.ROOT/"results.json.gz"


def inputs():
    return [*sessions.inputs(), ROOT/"PROTOCOL.md", Path(__file__), JS, Path(fit.__file__),
            Path(fit.motor.__file__), Path(fit.screen.__file__), MODEL, SCREEN, fit.practice.player.FIT,
            fit.practice.player.JS]


def folder(panel, i):
    return ROOT/f"{panel}-{i//24}"


def path(panel, i):
    return folder(panel, i)/f"{sessions.mode(i)}-{study.slot(i)}.json.gz"


def weights():
    player = json.loads(fit.practice.player.FIT.read_bytes())
    data = pair.read(MODEL)
    assert data["pins"]==src.pins(list(map(Path, data["pins"])))
    return dict(w=player["w"], erase=False, travel=data["models"]["survival"]["w"])


@contextmanager
def config(panel, i, policy):
    with (patch.object(sessions, "root", lambda p,j,k:folder(p,j)),
          sessions.config(panel, i, "reset", None),
          patch.multiple(trial, JS=JS, policy=lambda:np.array(policy, dtype=object))):
        yield


def key(r):
    return r["local_body"], np.asarray(r["prefix"]["origin"][1:4])/STEP


def generate(panel, i, policy, pins):
    dst = folder(panel, i)
    dst.mkdir(exist_ok=True, parents=True)
    mode, slot = sessions.mode(i), study.slot(i)
    if not (dst/f"cost-{mode}-{slot}.json").exists():
        with config(panel, i, policy):
            trial.generate(slot, mode, pins)
    row, = pair.read(path(panel, i))
    return row


def main():
    files = inputs()
    pins = src.pins(files)
    policy = weights()
    decisions = {}
    for panel, (count, width) in SIZE.items():
        decisions[panel] = []
        for i in range(count*width):
            if not i%width:
                bank = motor.Memory([])
            file = sessions.source(panel, i, "reset")
            files.append(file)
            ordinary, = pair.read(file)
            active, source = bank.choose(*key(ordinary), "carry")
            r = generate(panel, i, policy, pins) if active else ordinary
            assert all(r[k]==ordinary[k] for k in ("seed", "warm", "idle", "prefix", "local_body"))
            lesson = motor.observe(r["detections"])
            bank.add(*key(r), lesson)
            decisions[panel].append(dict(active=active, source=source, lesson=lesson))
            print(panel, i, active, source, pair.cpu(), flush=True)
    for i in range(48, 52):
        r = generate("original", i, policy, pins)
        assert r["level"] is None and not any(t["started"] for t in r["trace"])
    base.write(ROOT/"decisions.json.gz", dict(panels=decisions, pins=src.pins(files), cpu=pair.cpu()))


if __name__=="__main__":
    main()
