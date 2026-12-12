"""Measure the rally consequences of the larger library on fresh rapid play."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1952_live_lessons as L, tt2042_more_examples as A
from .tt4_transfer_trial import _hash,_read,_write

W,U,H,E = A.W,L.A,A.H,A.E
ROOT = Path('artifacts/tt2044_live_lift')
BANK = ROOT/'bank.npz'
SEED = 20441212


def design():
    ROOT.mkdir(exist_ok=True)
    assert not BANK.exists()
    rows,x,y,_ = A.load()
    coef,z,fit,bank = E.bank()
    assert len(z)==26 and len(bank)==35 and W.N==133
    with patch.multiple(U,ROOT=ROOT,SEED=SEED,N=12):
        deck,n,sources = U.allocate()
    prior = rows+_read(W.L.ROOT/'summary.json')['sources']
    releases = {r.get('release') for r in prior}
    for r in _read(H.C.H.ROOT/'prior/summary.json')['rows']:
        pt = E.D.read(Path(r['f']))['points'][r['point']]
        releases.add(W.L.H.A.A.finger(pt['shot']))
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in prior)
    assert set(deck['fingerprints'].values()).isdisjoint(releases)
    _write(ROOT/'sources.json.gz',sources)
    np.savez_compressed(BANK,x=x[:W.N],y=y[:W.N],coef=coef,z=z,fitcoef=fit['coef'],
        keys=fit['keys'],center=fit['center'],learned=[r['kind']=='learned' for r in bank],
        rise=[r['z'] for r in bank])
    src = L.ROOT/'online/protocol.json'
    p = _read(src)
    paths = [Path(m.__file__) for m in (L,H,H.B.K,H.T,H.C,A,E)]
    paths += [Path(__file__),BANK,src,H.PLAN,H.C.PLAN,H.B.K.DATA,
        H.ROOT/'summary.json',A.ROOT/'summary.json',ROOT/'sources.json.gz']
    p['pins'].update(W.T.G.B.A.pins(paths))
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    assert not p['start']['credit_updates']
    for mode in L.MODES:
        folder = ROOT/mode
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,mode=mode,deck=deck,allocator_files=n,seed=SEED,
            method='Fresh diagnostic of TT2042 old all. Twelve complete TT1366 starts per role. '
            'Keep all 133 practice approaches including common failures. Choose between '
            'TT994, 26 whole gestures and 35 rising strokes on earned replies at onset. '
            'Public cues alone. Generate only the chosen joint sequence. Carry actual '
            'chosen outcomes through every start. Frozen withholds new selector feedback, '
            'cold lacks prior paired practice, prior always uses ordinary motion. Ordinary '
            'learning continues on ordinary movements. Opponent misses preserve count, '
            'replacement serves unpaid. No tuning. Reissue every command.'))


def gesture(t,limits,bank,k):
    assert 1<=k<=61
    if k<=26:
        return W.T.motion(t['x'],t['ref'],np.asarray(limits),bank['coef'],bank['z'][k-1],0)[0]
    fit = dict(coef=bank['fitcoef'],keys=bank['keys'],center=bank['center'])
    lesson = dict(kind='learned' if bank['learned'][k-27] else 'prior',z=bank['rise'][k-27])
    return H.command(t,np.asarray(limits),fit,lesson)


class Credit(L.S.Credit):
    def __init__(self,x,y,mode):
        super().__init__(x,y,'cold' if mode=='cold' else 'all')
        self.mode = mode


@contextmanager
def study():
    with patch.multiple(L,ROOT=ROOT,BANK=BANK,gesture=gesture),patch.object(L.S,'Credit',Credit):
        yield


def play(mode,slot):
    with study():
        L.play(mode,slot)


def witness(mode):
    with study():
        L.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
