"""CL1921. New responsive rehearsal histories with unannounced changes of blade."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
import scipy.special  # Resolve the historical simulator import chain.
from unittest.mock import patch

from . import recognize_motion as test, drop_start
from .recognize_motion import LAWS, ROLES, sessions, trial, films, pair, fresh

ROOT = Path("artifacts/cl1921_contact_response")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "f75f634c91db28e3bce9e46387fe09edc0e52cb8c0acd274b24453d5aa611240"
TOOL = (
    ((13.,2.,0.),(35.,5.,0.)),
    ((9.,1.9,.62),(24.,4.1,.11)),
    ((23.,6.5,.57),(41.,7.7,.09)),
    ((17.,3.2,.31),(39.,4.,.39)),
)
PANEL = ROOT/"stress"
RESULT = ROOT/"stress.json.gz"


def profile(i):
    return TOOL[(i//6 + int(i%6 in (3,4)))%4]


def inputs():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    return [PLAN,Path(__file__),Path(drop_start.__file__),Path(drop_start.prior.__file__),*test.inputs()]


@contextmanager
def config(i):
    with (patch.object(drop_start,"TOOLS",dict.fromkeys(drop_start.TOOLS,profile(i))),
          patch.object(test,"ROOT",ROOT),patch.object(test,"where",lambda *_:PANEL),
          test.config(i,ROLES[0],LAWS[0]) as hits):
        yield hits


def path(i):
    return PANEL/f"{fresh.mode(i)}-{i}.json.gz"


def generate(end):
    pins = films.src.pins(inputs())
    PANEL.mkdir(exist_ok=True)
    for i in range(end):
        proof = PANEL/f"impulse-{i}.json.gz"
        if proof.exists():
            continue
        with config(i) as hits:
            trial.generate(i,fresh.mode(i),pins)
        r, = pair.read(path(i))
        assert len(hits)==len(r["contacts"])
        sessions.base.write(proof,dict(impulses=hits))


if __name__=="__main__":
    generate(int(sys.argv[1]))
