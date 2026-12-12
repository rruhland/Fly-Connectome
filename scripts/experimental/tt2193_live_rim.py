"""Fresh physical drill for a single rim correction selected from earlier practice."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2192_rim_window as Z, tt2102_deep_drill as partner, tt2054_live_policy as F
from .tt4_transfer_trial import _read,_write,_hash

I,C,R,L,U,W = Z.I,Z.C,Z.R,F.L,F.U,F.W
D = R.B.Z.J.D
ROOT = Path('artifacts/tt2193_live_rim')
BANK = ROOT/'bank.npz'
MODES = ('direct','initial','prior')
SEED = 21931212


def design():
    ROOT.mkdir(exist_ok=True)
    assert not BANK.exists()
    with patch.multiple(U,ROOT=ROOT,SEED=SEED,N=12):
        deck,n,sources = U.allocate()
    _write(ROOT/'sources.json.gz',sources)
    src = F.ROOT/'prior/protocol.json'
    decks = [partner.ROOT/str(i)/'prior/protocol.json' for i in range(4)]+[src,partner.H.Z.P.ROOT/'prior/protocol.json']
    for path in decks:
        ids = _read(path)['deck']['fingerprints']
        assert set(ids).isdisjoint(deck['fingerprints'])
        assert set(ids.values()).isdisjoint(deck['fingerprints'].values())
    location,adjust = I.models(C.load())[0]
    idx = int(np.argmax(Z.load()['legal'][:I.N].sum(0)))
    optics = R.B.Z.E.bank()[2]
    with np.load(F.BANK) as f:
        for k,v in optics.items():
            np.testing.assert_array_equal(v,f[k])
        np.savez_compressed(BANK,**optics,x=f['x'],y=f['y'],location=location,adjust=adjust,
                            shift=Z.grid()[idx],option=idx)
    p = _read(src)
    files = [Path(m.__file__) for m in (Z,I,C,D,F,L,U,partner,partner.Q)]
    files += [Path(__file__),BANK,Z.PLAN,Z.ROOT/'summary.json',ROOT/'sources.json.gz']+decks
    p['pins'].update(W.T.G.B.A.pins(files))
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,mode=mode,deck=deck,seed=SEED,allocator_files=n,
            method='12 new complete physical TT2102 drill starts per role. Ordinary '
            'TT994 for prior and for every serve and non-alert. After public prior '
            'success in this point and optical onset estimate >=1.10, initial uses '
            'the TT2163 inverse. Direct adds first maximum on the earlier 31 TT2192 '
            'practice rows. Tie rule chosen after seeing historical results. '
            'Carry ordinary memory independently. No online adjustment to the new '
            'stroke. Reissue public commands and verify native replay. No qualification.',
            gate='Require >=3 first matched saves vs prior and >=2 vs initial, no '
            'matched losses, more total, no median decline and >=99% replies.'))


def gesture(t,limits,bank,k):
    assert k in (1,2)
    q,eta = C.K.predict(t['x'],bank)
    z = I.predict(I.key(t,q,eta),(bank['location'],bank['adjust']))
    d = bank['shift'] if k==1 else np.zeros(2)
    return Z.move(t,np.asarray(limits),q,eta,z,*d[:,None])[0]


class Select(L.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            self.mem.valuation.alert = (D.Depth().estimate(x) or 0.)>=D.DEEP
        return super().step(j,x,q,prev,ref,limits)


class Credit(F.Credit):
    def choose(self,q):
        return ({'direct':1,'initial':2}.get(self.mode,0) if self.alert else 0),1


@contextmanager
def study():
    with (patch.multiple(F,ROOT=ROOT,BANK=BANK,MODES=MODES,gesture=gesture,Credit=Credit),
          patch.object(L,'Select',Select),patch.object(L.G.L.O,'S',partner)):
        yield


def play(mode,slot):
    with study():
        F.play(mode,slot)


def witness(mode):
    with study():
        F.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
