"""CL1916. Branch at fresh Ready with independent, responsive pixels thereafter."""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
import sys
from unittest.mock import patch
import numpy as np
from . import motion_return as old, repeat_damping as prior, third_cycle_distill as distill
from .motion_return import study, trial, films, fresh, pair, sessions

ROOT = Path("artifacts/cl1916_recognize_motion")
FIRST = 191601
JS = Path(__file__).with_suffix(".cjs")
MODEL = ROOT.parent/"cl1911_third_cycle/distill.json.gz"
ROLES = ("rehearsal","mixed")
LAWS = ("constant","speed")
RESULT = ROOT/"results.json.gz"


def inputs():
    return [*old.inputs(),Path(__file__),MODEL,JS,ROOT/"PROTOCOL.md",Path(old.__file__),Path(distill.__file__)]


def profile(i):
    g = i//6
    u = np.random.default_rng(1916010+g).uniform
    h = np.random.default_rng(1916100+i).integers(200,253)
    return ((-1)**g*u(.9,3.6),int(h),(u(-.008,.008),u(-.008,.008),u(-2.55,2.55)),
            u(.002,.024),.62 if i<24 else None)


def curves(i):
    return study.old.curves(4*(i//6)+1280)


def where(k,law):
    return ROOT/k/law


def path(i,k,law):
    return where(k,law)/f"{fresh.mode(i)}-{i}.json.gz"


def weights():
    assert sha256(MODEL.read_bytes()).hexdigest()=="8b00f7ef638cb89894d85ab3182553be3f0f8412c1c8311223fbde93c9f4d7e0"
    return pair.read(MODEL)["picks"]["mixed"]


@contextmanager
def config(i,k,law):
    assert k in ROLES and law in LAWS
    cell = dict(old.policy("rehearsal"),shared=weights() if k=="mixed" else None)
    hits = []
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=curves,profile=profile,
                         launch=fresh.launch,group=lambda j:(j//6)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),where(k,law)),
          patch.multiple(trial,JS=JS,policy=lambda:np.array(cell,dtype=object)),
          prior.physics.physics(law,hits)):
        yield hits


def generate(parity):
    pins = films.src.pins(inputs())
    for i in range(parity,26,2):
        for law in LAWS if i<24 else LAWS[:1]:
            for k in ROLES:
                f = path(i,k,law)
                proof = f.with_name(f"impulse-{i}.json.gz")
                if proof.exists():
                    continue
                f.parent.mkdir(exist_ok=True,parents=True)
                with config(i,k,law) as hits:
                    trial.generate(i,fresh.mode(i),pins)
                r, = pair.read(f)
                assert len(hits)==len(r["contacts"])
                sessions.base.write(proof,dict(impulses=hits))


if __name__=="__main__":
    generate(int(sys.argv[1]))
