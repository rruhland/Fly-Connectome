"""Build the diagnostic compiler variants before the TT1433 scorer is patched."""
from pathlib import Path
import sys
from . import tt1433_actuator_response as A
from .tt4_transfer_trial import _hash,_read,_write


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(A.PLAN)['pins'].items())
    for latch in (False,True):
        A.instrumented(latch)
    A.run(slot)
    output = A.ROOT/'summary.json'
    _write(A.ROOT/'runner.json',dict(checker=_hash(Path(__file__)),summary=_hash(output)))


if __name__=='__main__':
    run(sys.argv[1])
