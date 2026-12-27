"""CL1894. One wider-field fixed camera, prospective responsive rendering."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import sys

from . import release_coverage as prior, desk_cameras as camera
from .release_coverage import study, films, trial, fresh, pair

ROOT = Path("artifacts/cl1894_wider_table")
SCALE = .86


def inputs():
    return [*prior.inputs(),Path(prior.__file__),prior.ROOT/"results.json.gz",
            ROOT/"PROTOCOL.md",Path(camera.__file__),Path(__file__)]


def path(i):
    return ROOT/"80"/"online"/f"{fresh.mode(i)}-{i}.json.gz"


@contextmanager
def config(i):
    original = camera.Rig.table
    seen = []
    def wide(self):
        lens = original(self)
        seen.append(lens.focal)
        return replace(lens,focal=SCALE*lens.focal)
    with (patch.object(camera.Rig,"table",wide),patch.object(prior,"ROOT",ROOT),
          prior.config(i,80)):
        yield seen


def generate(stream):
    pins = films.src.pins(inputs())
    for i in range(stream,28,2):
        dest = path(i)
        if dest.with_name("cost-"+dest.name.removesuffix(".gz")).exists():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with config(i) as seen:
            trial.generate(i,fresh.mode(i),pins)
            assert len(seen)>20, len(seen)
            print(i,len(seen),flush=True)


if __name__=="__main__":
    generate(int(sys.argv[1]))
