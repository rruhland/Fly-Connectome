"""Test the early supported selector and its online updates on fresh rapid games."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1951_supported_credit as S, tt1605_new_learning as F
from .tt4_transfer_trial import _hash,_read,_write

W,G,A = S.W,F.G,F.A
ROOT = Path('artifacts/tt1952_live_lessons')
BANK = ROOT/'bank.npz'
MODES = F.MODES


def design():
    summary = _read(S.ROOT/'summary.json')
    assert summary['results']['onset']['passed'] and not summary['results']['moving']['passed']
    ROOT.mkdir()
    rows,d = W.load()
    with np.load(W.L.DATA) as data:
        np.savez_compressed(BANK,x=d['onset'][:W.N],y=d['legal'][:W.N,0].astype(bool),
                    z=data['z'],coef=W.V.R.Arm().coef)
    with patch.multiple(A,ROOT=ROOT,SEED=19521212,N=12):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    prior = rows+_read(W.L.ROOT/'summary.json')['sources']
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in prior)
    assert set(deck['fingerprints'].values()).isdisjoint(r['release'] for r in prior)
    p = _read(F.ROOT/'online/protocol.json')
    paths = [Path(m.__file__) for m in (S,W,W.M,W.T,W.L,A,G,F,G.L,G.W,G.H)]
    paths += [Path(__file__),BANK,F.ROOT/'online/protocol.json',W.PLAN,W.L.DATA,
              W.M.PLAN,S.PLAN,S.ROOT/'summary.json',ROOT/'sources.json.gz',W.V.R.MODEL]
    p['pins'].update(W.T.G.B.A.pins(paths))
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    assert not p['start']['credit_updates']
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,mode=mode,deck=deck,allocator_files=n,
            fixed=_read(W.M.PLAN)['center'],
            method='Twelve complete fresh TT1366 development streaks per role. '
            'After public prior arm credit within this point, choose at onset '
            'between TT994 and 13 whole strokes. Use TT1951 supported credit '
            'with 96 earlier paired cases, updating on selected actual outcomes '
            'across starts. Cold retains strokes but lacks paired cases, frozen '
            'omits new selector updates, prior always uses ordinary motor. All '
            'carry separate ordinary memory, ordinary credit on ordinary actions. '
            'No planning or privileged inputs. Opponent misses preserve count, '
            'replacement serves unpaid. Reissue every command. No tuning.',
            gate='Require two net first matched saves vs prior, positive matched '
            'gain vs frozen, more returns than each control, no median or zero '
            'regression vs prior and >=99% legal physical replies. Else no promotion.'))


def gesture(t,limits,bank,k):
    assert 1<=k<=13
    return W.T.motion(t['x'],t['ref'],np.asarray(limits),bank['coef'],bank['z'][k-1],0)[0]


class Select(G.H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.program,self.estimate = 0,None
            if active and x is not None:
                t = dict(x=x,q=q,ref=ref)
                self.estimate = W.M.key(t,self.fixed)
                self.program,_ = self.mem.valuation.choose(self.estimate)
                if self.program:
                    self.motion = gesture(t,limits,self.bank,self.program)
                    if self.m.recheck is not None:
                        next(self.m.recheck)
        if self.program:
            u = np.r_[self.motion[j],0.] if j<len(self.motion) else np.zeros(6)
            self.choice = dict(history_action=self.program,clock=None,slow=False)
        else:
            u = super().step(j,x,q,prev,ref,limits)
        if self.estimate is not None:
            self.choice = dict(self.choice or dict(clock=None,slow=False),estimate=self.estimate.tolist(),
                               program=self.program)
        return u


@contextmanager
def study():
    with patch.multiple(G,ROOT=ROOT,BANK=BANK,MODES=MODES,Select=Select),patch.object(G.V,'Values',S.Credit):
        yield


def play(mode,slot):
    with study():
        G.run(mode,slot)


def witness(mode):
    with study():
        G.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
