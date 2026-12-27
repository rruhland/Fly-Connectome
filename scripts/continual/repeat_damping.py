"""CL1902. Render independently responding histories at matched initial losses."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import short_flight as study, flight_switch as physics
from .short_flight import trial, fresh, sessions, films, pair

ROOT = Path("artifacts/cl1902_repeat_damping")
FIRST = 190201
LAWS = ("constant","speed")


def profile(i):
    g = i//6
    u = np.random.default_rng(1902000+g).uniform
    h = np.random.default_rng(1902200+i).integers(200,253)
    return ((-1)**g*u(.9,3.6),int(h),(u(-.008,.008),u(-.008,.008),u(-2.55,2.55)),
            u(.002,.024),.62 if i<24 else None)


def curves(i):
    return study.old.curves(4*(i//6)+820)


def path(i,law):
    return ROOT/law/f"{fresh.mode(i)}-{i}.json.gz"


def inputs():
    return [*study.inputs(),*(Path(m.__file__) for m in (study,physics,physics.material,
             physics.law,physics.sliding_drop,physics.sliding_drop.physics)),ROOT/"PROTOCOL.md",Path(__file__)]


@contextmanager
def config(i,law):
    assert law in LAWS
    hits = []
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=curves,profile=profile,
                         launch=fresh.launch,group=lambda j:(j//6)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),ROOT/law),
          patch.multiple(trial,JS=study.old.JS,policy=lambda:np.array(study.law("online"),dtype=object)),
          physics.physics(law,hits)):
        yield hits


def generate(law):
    pins = films.src.pins(inputs())
    for i in range(26):
        f = path(i,law)
        cost = f.with_name("cost-"+f.name.removesuffix(".gz"))
        proof = f.with_name(f"impulse-{i}.json.gz")
        if cost.exists() and proof.exists():
            continue
        f.parent.mkdir(parents=True,exist_ok=True)
        with config(i,law) as hits:
            trial.generate(i,fresh.mode(i),pins)
        r, = pair.read(f)
        assert len(hits)==len(r["contacts"])
        sessions.base.write(proof,dict(impulses=hits))
        print(i,law,len(hits),flush=True)


if __name__=="__main__":
    generate(sys.argv[1])
