"""Verify wide defense with a live player, including subsequent actions and memory."""
from pathlib import Path
import sys
from contextlib import contextmanager
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2057_wide_guard as Z, tt2055_policy_audit as A
from .tt4_transfer_trial import _hash,_read,_write

F = Z.F
ROOT = Path('artifacts/tt2070_guard_games')
MODES = ('online','frozen','prior','direct','initial')


def design():
    ROOT.mkdir()
    for role in MODES:
        folder = ROOT/role
        folder.mkdir()
        src = F.ROOT/role/'protocol.json'
        files = [Path(m.__file__) for m in (Z,Z.partner,Z.G,Z.N,F,A,F.L.G.L)]
        files += [Path(__file__),src,Z.ROOT/'summary.json',A.ROOT/'summary.json']
        p = _read(src)
        p['pins'].update(F.W.T.G.B.A.pins(files))
        assert all(_hash(Path(k))==h for k,h in p['pins'].items())
        p.update(source=str(src),method='Historical TT2054 scores under TT2057. '
            'Start with the same assigned roster, player, optics and initial '
            'memory, using only public observations. Replace partner with '
            'TT2057 wide defense after TT1850. Allow each changed trajectory '
            'to continue through actual arm failure and carry through all 12 '
            'starts in order. Reissue every command. No fresh qualification.',
            gate='Require verified recoveries on 7267 and 4537 and separate '
            'accounting for 14180 and later points displaced by a player loss. '
            'Check >=99 percent actual replies and all first changes.')
        _write(folder/'protocol.json',p)


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',Z):
        yield


def play(role,slot):
    with study():
        F.play(role,slot)


def witness(role):
    with study():
        F.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
