"""Compare two isolated winners on identical new games and refreshed vision."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1744_first_impulse as E
from .tt4_transfer_trial import _read,_write,_hash
R,L = E.R,E.R.Z.L
A = L.A
ROOT = Path('artifacts/tt1745_live_impulses')
ROLES = ('prior','tuck','bend')


def design():
    ROOT.mkdir()
    p = _read(L.PLAN)
    with patch.multiple(A,ROOT=ROOT,SEED=17451212,N=12):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    rows = _read(E.S.ROOT/'summary.json')['rows']
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in rows)
    assert set(deck['fingerprints'].values()).isdisjoint(r['release'] for r in rows)
    files = [Path(__file__),Path(E.__file__),E.PLAN,E.DATA,E.ROOT/'summary.json',
             E.S.ROOT/'summary.json',L.PLAN,ROOT/'sources.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for role,k in zip(ROLES,[0,9,15]):
        path = ROOT/role
        path.mkdir()
        _write(path/'protocol.json',dict(p,deck=deck,allocator_files=n,fixed=k,
            roles=['prior' if k==0 else 'fixed'],variant=role,
            method='Twelve preassigned fresh TT1366 development starts per role. '
            'Independent TT994 learning, no altered openings. On TT1405 fast '
            'wings following a public return, apply the TT1744 strongest '
            'non-displacing action from each phase separately. Elbow -.32 on '
            'controls 0 to 3 or wrist bend +.32 on controls 6 to 9. Clip as usual. '
            'Fixed after screening all 60 historical trials. Arm faults end each '
            'streak, serves unpaid, partner losses preserve. All verification required.',
            gate='Judge each separately vs same prior. At least two net first matched '
            'saves, higher total, median no lower, no additional immediate losses '
            'and >=99% physical replies. No claim of qualification.'))


class Select(L.H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.edit = None
            if active and x is not None and R.D.B.family(x)!='other':
                self.edit = E.edits(x)[self.fixed]
        u = super().step(j,x,q,prev,ref,limits)
        if self.edit is not None and j<10:
            u = u.copy()
            u[:5] = np.clip(u[:5]+self.edit[j],-.8,.8)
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
