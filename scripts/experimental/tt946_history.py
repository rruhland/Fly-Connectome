"""Run TT946 with all 21 prior encoder frames available at +7."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt946_shared_drive as Q
from .tt4_transfer_trial import _read,_write,_hash

PLAN = Q.ROOT/'history.json'


def design():
    assert not PLAN.exists()
    files = [Path(__file__),Q.PLAN,Path(Q.U.E.D.T.fast.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        repair='TT639 required 24 preceding public records by default. '
        'The first run stopped before any scores. Use 21 available '
        'records at +7, without padding or future sight. No change to '
        'training or thresholds.'))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with patch.object(Q.U.E.D.T.fast,'WARMUP',21):
        Q.run()
    f = Q.ROOT/'summary.json'
    _write(f,dict(_read(f),history=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
