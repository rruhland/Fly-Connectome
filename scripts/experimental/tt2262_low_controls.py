"""Run selector and motor controls against the same high-to-low rival."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2260_low_after_high as Z
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2262_low_controls')
ROLES = ('frozen','prior','direct')
F = Z.F


def design():
    ROOT.mkdir()
    src = Z.ROOT/'online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),Path(Z.__file__),src]))
    for role in ROLES:
        folder = ROOT/role
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,mode=role,source=str(src),
            method='After seeing early TT2260 substitutions, run the same 12 historical '
            'games in order for each TT2054 control. Freeze the action selector, use '
            'ordinary TT994 alone, or always use the learned stroke on earned replies. '
            'All roles use ordinary openings and retain ordinary updates for ordinary '
            'actions. Carry independently to actual arm faults. No tuning.',
            gate='Require two net matched saves vs ordinary, positive matched net '
            'vs frozen and more total than all three for online credit.'))


def run(slot):
    role = ROLES[int(slot)-1]
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',Z):
        F.play(role,slot)
        F.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
