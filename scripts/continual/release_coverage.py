"""CL1891. Re-render paired offers changing the nominal release height."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import separate_timing as energy, short_flight as study
from .short_flight import films, trial, fresh, pair

ROOT = Path("artifacts/cl1891_release_coverage")
HEIGHTS = (40,80)
profile = study.profile


def path(i,extra):
    return (study.ROOT if not extra else ROOT/str(extra))/"online"/f"{fresh.mode(i)}-{i}.json.gz"


def condition(i,extra):
    a,b,c,d,e = profile(i)
    return a,b+extra,c,d,e


@contextmanager
def config(i,extra):
    assert extra in HEIGHTS
    with patch.multiple(study,ROOT=ROOT/str(extra),profile=lambda j:condition(j,extra)),study.config(i,"online"):
        yield


def inputs():
    return [*study.inputs(),Path(study.__file__),Path(__file__),ROOT/"PROTOCOL.md",energy.RESULT,
            energy.prior.RESULT,Path(energy.__file__)]


def generate(extra):
    pins = films.src.pins(inputs())
    dest = ROOT/str(extra)/"online"
    dest.mkdir(parents=True,exist_ok=True)
    for i in range(28):
        if (dest/f"cost-{fresh.mode(i)}-{i}.json").exists():
            continue
        with config(i,extra):
            trial.generate(i,fresh.mode(i),pins)


if __name__=="__main__":
    generate(int(sys.argv[1]))
