"""Use the original public players against a revised physical bounce distribution."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2070_guard_games as R, tt2080_varied_depth as partner
from .tt4_transfer_trial import _hash,_read,_write

F = R.F
ROOT = Path('artifacts/tt2081_depth_games')
MODES = R.MODES


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (partner,partner.spin,partner.S,partner.B,partner.B.search)]
    for role in MODES:
        src = R.ROOT/role/'protocol.json'
        p = _read(src)
        p['pins'].update(F.W.T.G.B.A.pins(files+[Path(__file__),src,R.ROOT/role/'fixed.json']))
        d = ROOT/role
        d.mkdir()
        _write(d/'protocol.json',dict(p,source=str(src),
            method='TT2070 historical panel, each player resuming from its original '
            'initial memory. Keep original openings and rapid reaction law. Add '
            'probabilistic high arcs and targeted deep bounces under existing timed '
            'certificates, contact and reach checks. Report actual bounce coordinates, '
            'changes, rare shots and faults. Full public and native replay. No tuning.',
            gate='Require three or more deep bounces on the online path, twice '
            'as many rise switches as TT2070 online, at least half multi-change '
            'receipts and at least 99 percent actual replies in that role. Report '
            'all other roles and conditional frequencies separately.'))


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',partner):
        yield


def play(mode,slot):
    with study():
        F.play(mode,slot)


def witness(mode):
    with study():
        F.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
