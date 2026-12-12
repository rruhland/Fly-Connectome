"""Compare a distilled impulse to reward-only practice on the rapid partner."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1882_shared_impact as D, tt1745_live_impulses as K
from .tt4_transfer_trial import _hash,_read,_write

U,L,A = D.U,K.L,K.A
ROOT = Path('artifacts/tt1940_live_impact')
ROLES = ('prior','mean','reward')


def fit():
    rows,d = U.load()
    mean = D.lesson(rows,d)
    best = int(d['legal'][:54].sum(0).argmax())
    assert best==27
    check = _read(D.ROOT/'summary.json')
    np.testing.assert_allclose(mean,_read(D.PLAN)['edits'])
    assert check['stats']['scored']==[26,29,26]
    fixed = dict(prior=np.zeros(10),mean=mean,reward=U.params()[best])
    for r in rows:
        assert U.eligible(r['x'])
        for role,index in [('mean',mean),('reward',U.params()[best])]:
            np.testing.assert_allclose(program(r['x'],fixed[role])[6:],
                                       np.einsum('i,ijk->jk',index,U.basis(r['x'])))
    return fixed


def design():
    fixed = fit()
    ROOT.mkdir()
    p = _read(L.PLAN)
    with patch.multiple(A,ROOT=ROOT,SEED=19401212,N=12):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    assert len(set(deck['fingerprints'].values()))==28
    assert set(map(int,deck['fingerprints'])).isdisjoint(
        r['launch'] for r in _read(U.A.ROOT/'summary.json')['rows'])
    files = [Path(m.__file__) for m in (L,A,K,U,U.A.V,D,D.I,L.L,L.W)]
    files += [Path(__file__),L.PLAN,ROOT/'sources.json.gz',U.PLAN,D.PLAN,D.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for role in ROLES:
        path = ROOT/role
        path.mkdir()
        _write(path/'protocol.json',dict(p,deck=deck,allocator_files=n,fixed=fixed[role].tolist(),
            roles=[name(role)],variant=role,
            method='12 preassigned development starts each against TT1366 with live '
            'vision and independent TT994 carry. After prior public legal credit '
            'in this point, onset projected height [.95,1.12) m and <=17.5 controls. '
            'At +6 add the mean of 14 TT1881 joint solutions, or the best of 37 '
            'earlier reward counts (#27). Keep ordinary online skill credit and '
            'independent updates. Fixed adjustments. No payment for serves, '
            'opponent faults preserve streak until actual arm loss. Replay all.',
            gate='For each vs prior require two net first matched saves, total up, '
            'median at least prior, no additional immediate failures and >=99% '
            'physical replies. Otherwise stop unconditional use. No qualification.'))


def program(x,coeff):
    edits = np.zeros((38,5))
    if U.eligible(x):
        edits[6:] = np.einsum('i,ijk->jk',coeff,U.basis(x))
    return edits


def adjust(u,edit):
    if not edit.any():
        return u
    v = u.copy()
    v[:5] = np.clip(v[:5]+edit,-.8,.8)
    return v


class Select(L.H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.edit = program(x,self.fixed) if active else None
        u = super().step(j,x,q,prev,ref,limits)
        if self.edit is not None and j<len(self.edit):
            return adjust(u,self.edit[j])
        return u


def name(role):
    assert role in ROLES
    return 'prior' if role=='prior' else 'fixed'


@contextmanager
def study(role):
    path = ROOT/role
    with patch.multiple(L,ROOT=path,PLAN=path/'protocol.json',Select=Select),L.study():
        yield


def run(role,slot):
    with study(role):
        L.L.run(name(role),slot)


def verify(role):
    with study(role):
        L.W.witness(name(role))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
