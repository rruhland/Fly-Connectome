"""Keep the native motor readout's memory type aligned with each arm."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt943_wrist_steering as Q
from .tt4_transfer_trial import _read,_write,_hash

PLAN = Q.ROOT/'memory-type.json'
original = Q.branch


def design():
    assert not PLAN.exists()
    files = [Path(__file__),Q.PLAN,Path(Q.R.T.X.M.D.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        repair='TT943 factual assertion failed on +10. The enclosing '
        'TT919 context changed the memory class tested in TT806 for '
        'the TT894 comparison. Scope the class to the memory instance '
        'of each branch. Keep two early files and repeat all cases '
        'under the same protocol, using new file names.'))


def branch(*args):
    memory = args[-2]
    with patch.object(Q.R.T.X.M.D.C,'Memory',type(memory)):
        return original(*args)


def path(i):
    return Q.ROOT/f'checked-{i:02}.json.gz'


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
        with patch.multiple(Q,branch=branch,path=path):
            if sys.argv[1]=='report':
                Q.report()
                f = Q.ROOT/'summary.json'
                _write(f,dict(_read(f),repair=_hash(PLAN)))
            else:
                Q.run(int(sys.argv[2]))
