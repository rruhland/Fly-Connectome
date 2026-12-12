"""Use the array-shaped public limits for both live and reconstructed servo actions."""
from pathlib import Path
from shutil import copyfile
import sys
from unittest.mock import patch
import numpy as np
from . import tt1505_live_servo as G
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1506_servo_limits')
program = G.S.program


def array_limits(x,limits,*args):
    return program(x,np.asarray(limits),*args)


def design():
    ROOT.mkdir(exist_ok=True)
    for mode in G.MODES:
        src = G.ROOT/mode
        dest = ROOT/mode
        dest.mkdir()
        p = _read(src/'protocol.json')
        copyfile(src/'policy.npz',dest/'policy.npz')
        for f in (Path(__file__),src/'protocol.json',dest/'policy.npz',*src.glob('fixed-*.json.gz')):
            p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
        p['repair'] = ('TT1505 stopped at the first intervention on slot three. Live '
                       'limits are a tuple while TT1515 uses array slicing. Convert the '
                       'three vectors to one array. Restart both roles from zero without '
                       'changing commands, play, assignments or advance criteria.')
        _write(dest/'protocol.json',p)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with patch.object(G,'ROOT',ROOT),patch.object(G.S,'program',array_limits):
            getattr(G,sys.argv[1])(*sys.argv[2:])
