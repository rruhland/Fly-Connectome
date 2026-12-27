"""CL1927. Counterpart of CL1925 rehearsal with a changed blade before Ready."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import scipy.special  # Import before the historical simulator chain.

from . import switch_evidence as panel
from .switch_evidence import test, audit
from .recognize_motion import pair, films, sessions, trial, LAWS

ROOT = Path("artifacts/cl1927_blade_warning")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "13cdc7979fbfa3748aeb083e0546e534201ebf36b3fdeff7098bb17d147803b5"
RESULT = ROOT/"stress.json.gz"
ROLE = "rehearsal"
SLOTS = tuple(i for i in range(24) if i%6 in (2,3))
TOOLS = panel.TOOLS[1:]+panel.TOOLS[:1]


@contextmanager
def active():
    with patch.multiple(panel,ROOT=ROOT,TOOLS=TOOLS),panel.active():
        yield


def inputs():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    return [PLAN,Path(__file__),*panel.inputs()]


def generate():
    pins = films.src.pins(inputs())
    with active():
        for i in SLOTS:
            for law in LAWS:
                f = test.path(i,ROLE,law)
                proof = f.with_name(f"impulse-{i}.json.gz")
                if proof.exists():
                    continue
                assert ROOT in f.parents
                f.parent.mkdir(parents=True,exist_ok=True)
                with test.config(i,ROLE,law) as hits:
                    trial.generate(i,"active",pins)
                film, = pair.read(f)
                assert len(hits)==len(film["contacts"])
                sessions.base.write(proof,dict(impulses=hits))


if __name__=="__main__":
    generate()
