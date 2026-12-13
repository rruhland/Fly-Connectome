"""Fresh paired trial of comparative choice and signed online feedback."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2283_relative_choice as T
from .tt4_transfer_trial import _read,_write,_hash

A,J,F = T.A,T.A.J,T.F
ROOT = Path('artifacts/tt2290_live_relative')
SEED = 22901213
ROLES = ('online','frozen','cold','original')


class Credit(T.Relative):
    def feedback(self,q,k,win):
        if self.mode=='cold':
            F.R.Credit.feedback(self,q,k,win)
        else:
            super().feedback(q,k,win)


def role_info(role):
    assert role in ROLES
    if role=='original':
        return ROOT/'absolute','online',F.Credit
    return ROOT/'relative',role,Credit


def design():
    ROOT.mkdir()
    assert _read(T.ROOT/'summary.json')['passed']
    src = A.ROOT/'online/protocol.json'
    old = _read(src)
    with patch.multiple(F.U,ROOT=ROOT,SEED=SEED,N=12):
        deck,count,sources = F.U.allocate()
    _write(ROOT/'sources.json.gz',sources)
    ids = deck['fingerprints']
    assert len(ids)==28 and len(set(ids.values()))==28
    assert set(ids).isdisjoint(old['deck']['fingerprints'])
    assert set(ids.values()).isdisjoint(old['deck']['fingerprints'].values())
    assert set(map(int,ids)).isdisjoint(r['launch'] for r in F.Q.G.load()[0])
    paths = [Path(__file__),Path(T.__file__),Path(T.history.__file__),Path(A.__file__),
             T.ROOT/'summary.json',T.PLAN,src,A.ROOT/'summary.json',ROOT/'sources.json.gz']
    old['pins'].update(F.W.T.G.B.A.pins(paths))
    assert all(_hash(Path(k))==v for k,v in old['pins'].items())
    for role in ROLES:
        root,mode,_ = role_info(role)
        folder = root/mode
        folder.mkdir(parents=True)
        _write(folder/'protocol.json',dict(old,mode=mode,arm=role,seed=SEED,deck=deck,
            allocator_files=count,source=str(src),method='Fresh TT2260 pilot after TT2283. '
            'Same twelve TT1126 starts per role. Compare TT2054 online with absolute '
            '0.35 floor to relative online, frozen and cold without that floor. All '
            'keep 0.05 margin and ordinary updates on ordinary strokes. Cold lacks '
            '71 paired practice cases, frozen withholds new selector feedback. Carry '
            'independent memory chains. Continue after partner miss with unpaid serves '
            'to actual arm failure. Reissue all games. No starts added or discarded.',
            gate='Credit removal only with >=2 net first matched saves and more total '
            'than original without median or zero regression. Separately credit online '
            'or prior knowledge only with positive net and higher total than frozen '
            'or cold respectively. Require 99% physical replies. Development only.'))
    print(count,list(ids)[:12],flush=True)


def play(role,slot):
    root,mode,actor = role_info(role)
    with J.study(root),patch.multiple(F,MODES=ROLES,Credit=actor):
        F.play(mode,slot)


def witness(role):
    root,mode,actor = role_info(role)
    with J.study(root),patch.multiple(F,MODES=ROLES,Credit=actor):
        F.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
