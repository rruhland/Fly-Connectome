"""Test a camera-timed elbow release on new rapidly changing returns."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import tt1702_elbow_timing as T, tt1503_spinning_audit as W
from .tt4_transfer_trial import _hash,_read,_write

L = W.L
H,A = L.H,L.F.A
ROOT = Path('artifacts/tt1703_live_elbow')
PLAN = ROOT/'protocol.json'
N = 12


def design():
    ROOT.mkdir()
    p = _read(L.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert s['passed'] and s['stats']['all']['legal'][4]==33
    with patch.multiple(A,ROOT=ROOT,SEED=17031212,N=N):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    history = _read(T.T.ROOT/'summary.json')['rows']
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in history)
    assert set(deck['fingerprints'].values()).isdisjoint(r['release'] for r in history)
    files = [Path(m.__file__) for m in (T,T.D.B,L,W,A,H)]
    files += [Path(__file__),T.ROOT/'summary.json',T.PLAN,T.T.ROOT/'summary.json',
              L.PLAN,ROOT/'sources.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.update(deck=deck,allocator_files=n,fixed=4,roles=['prior','fixed'],indices=list(range(N)),
        method='Twelve fresh development starts each. Independent TT994 prior learning '
        'through all arm faults, TT1366, no paid serves or count reset on opponent loss. '
        'Only after a public award within this point, for TT1405 fast wings add TT1702 '
        'elbow release from control six indexed by first public optical packet. Keep '
        'native vision and encoder feedback and ordinary credit for the same base '
        'stroke in each arm. Fixed pulse chosen by prior tape awards, tied shoulder '
        'variant, prefer the simpler elbow-only change. No adjustments after enrollment. '
        'Full native verification and first matched differences. No qualification.',
        gate='Two net first matched gains over prior, higher total and no reduction '
        'in median or additional zeros and >=99 percent partner replies.')
    _write(PLAN,p)


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            continuing = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.edit = None
            if continuing and x is not None and T.D.B.family(x)!='other':
                self.edit = T.pulses(x)[self.fixed]
        u = super().step(j,x,q,prev,ref,limits)
        if self.edit is not None and 6<=j<38:
            u = u.copy()
            u[2] = np.clip(u[2]+self.edit[j-6,2],-.8,.8)
        return u


@contextmanager
def study():
    info = SimpleNamespace(ROOT=ROOT,PLAN=PLAN)
    with (patch.multiple(L,ROOT=ROOT,PLAN=PLAN,Select=Select,N=N),
          patch.multiple(W,ROOT=ROOT/'replay',ROLES={'prior':info,'fixed':info})):
        yield


def run(role,slot):
    with study():
        L.run(role,slot)


def verify(role):
    with study():
        W.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
