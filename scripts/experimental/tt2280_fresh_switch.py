"""Prospective TT2260 exposure and feedback controls on new measured openings."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2263_control_audit as earlier
from .tt4_transfer_trial import _read,_write,_hash

J,F = earlier.J,earlier.J.F
ROOT = Path('artifacts/tt2280_fresh_switch')
ROLES = ('online','frozen','prior','cold')
SEED = 22801213


class Credit(F.Credit):
    def feedback(self,q,k,win):
        if self.mode=='cold':
            # No paired selector examples. Retain both motors and allow the same
            # chosen-action feedback as in the online role.
            F.R.Credit.feedback(self,q,k,win)
        else:
            super().feedback(q,k,win)


def design():
    ROOT.mkdir()
    assert _read(J.ROOT/'summary.json')['passed']
    src = J.Z.ROOT/'online/protocol.json'
    p = _read(src)
    with patch.multiple(F.U,ROOT=ROOT,SEED=SEED,N=12):
        deck,count,sources = F.U.allocate()
    _write(ROOT/'sources.json.gz',sources)
    ids = deck['fingerprints']
    assert len(ids)==28 and len(set(ids.values()))==28
    for ref in (p['deck'],_read(ROOT.parent/'tt2251_wrist_streaks/protocol.json')['deck']):
        assert set(ids).isdisjoint(ref['fingerprints'])
        assert set(ids.values()).isdisjoint(ref['fingerprints'].values())
    old = F.Q.G.load()[0]
    assert set(map(int,ids)).isdisjoint(r['launch'] for r in old)
    files = [Path(__file__),Path(F.U.__file__),Path(F.R.__file__),Path(earlier.__file__),
             src,J.ROOT/'summary.json',earlier.ROOT/'summary.json',ROOT/'sources.json.gz']
    p['pins'].update(F.W.T.G.B.A.pins(files))
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    for role in ROLES:
        folder = ROOT/role
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,deck=deck,seed=SEED,allocator_files=count,mode=role,
            source=str(src),method='Fresh development, TT2260 rival unchanged. All twelve '
            'measured TT1126 starts per role. No limit on returns. TT462 scoring, opponent '
            'faults preserve count. TT2054 public player and initial memory. Carry over '
            'all starts, retain ordinary updates in all roles. Online and frozen have '
            '71 paired selector examples, frozen omits selector updates. Cold omits '
            'only those examples and updates on actual outcomes. Prior uses TT994. '
            'Reissue every command and compare first matched changes. No TT2270 '
            'changes, tuning or new starts. Record actual bounce changes including '
            'falls without substitution. No broad qualification from this size.',
            gate='For the rival repeat TT2260 online gate. For learning require >=2 net '
            'first matched saves vs ordinary and positive net vs frozen and cold, '
            'more total than all controls and no median or zero regression vs ordinary.'))
    print(count,list(ids)[:12],flush=True)


def play(role,slot):
    assert role in ROLES
    with J.study(ROOT),patch.multiple(F,MODES=ROLES,Credit=Credit):
        F.play(role,slot)


def witness(role):
    with J.study(ROOT),patch.multiple(F,MODES=ROLES,Credit=Credit):
        F.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
