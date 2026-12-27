"""CL1898. Simulate one manual reorientation per saved group."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import aim_margin as cue, frame_space_score as angle, wider_table as view
from .wider_table import camera, study, prior, films, fresh, pair, trial

ROOT = Path("artifacts/cl1898_aim_margin")
HEIGHTS = (0,80)


def inputs():
    return [*view.inputs(),view.ROOT/"results.json.gz",Path(view.__file__),Path(angle.__file__),
            ROOT/"PROTOCOL.md",Path(cue.__file__),Path(__file__),
            *(prior.path(j,0) for j in range(0,28,4))]


def suggestion(i):
    j = i//4*4
    r, = pair.read(prior.path(j,0))
    d = r["detections"][0]
    assert d["gate"]["read"]<0 and not d["ball"]
    report = cue.estimate(d["face"])
    tilt = report["tilt"] if report else 0.
    error = np.random.default_rng(189800+j).uniform(-.55,.55)
    return dict(report=report,change=tilt+error if tilt else 0.)


def path(i,h):
    return ROOT/str(h)/"online"/f"{fresh.mode(i)}-{i}.json.gz"


@contextmanager
def config(i,h):
    tilt = suggestion(i)["change"]
    assert tilt and h in HEIGHTS
    original = camera.Rig.table
    def move(self):
        return angle.tilt(original(self),tilt)
    with (patch.object(camera.Rig,"table",move),
          patch.multiple(study,ROOT=ROOT/str(h),profile=lambda j:prior.condition(j,h)),
          study.config(i,"online")):
        yield


def generate(h):
    pins = films.src.pins(inputs())
    for i in range(28):
        if not suggestion(i)["change"]:
            continue
        f = path(i,h)
        if f.with_name("cost-"+f.name.removesuffix(".gz")).exists():
            continue
        f.parent.mkdir(parents=True,exist_ok=True)
        with config(i,h):
            trial.generate(i,fresh.mode(i),pins)


if __name__=="__main__":
    generate(int(sys.argv[1]))
