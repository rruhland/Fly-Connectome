"""New paired complete games after practicing a full low and wide stroke."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1822_low_swing as S, tt1850_net_fallback as partner
from .tt4_transfer_trial import _hash,_read,_write

J = S.L.C.Z.L
A,L,H = J.A,J.L,J.H
ROOT = Path('artifacts/tt1823_low_games')
PLAN = ROOT/'protocol.json'


def eligible(x):
    if x is None:
        return False
    pos,z = S.L.V.flight(x)[:2]
    return bool(abs(pos)>=.30 and z<1.)


def fit():
    samples = [S.load(i) for i in (0,1)]
    rows = [r for a,b in samples for r in a]
    use = [eligible(r['x']) for r in rows]
    y = np.concatenate([d['legal'] for a,d in samples])[use,:1+S.N]
    reward = y.sum(0)-((~y)&y[:,:1]).sum(0)
    best = int(reward.argmax())
    assert best==4 and y.shape==(23,33)
    return rows,dict(selected=best,prior=int(y[:,0].sum()),earned=int(y[:,best].sum()),
        lost=int(sum(y[:,0]&~y[:,best])),count=len(y),params=S.programs()[best-1].tolist())


def design():
    ROOT.mkdir()
    p = _read(J.PLAN)
    rows,record = fit()
    with patch.multiple(A,ROOT=ROOT,SEED=18231212,N=12):
        deck,n,sources = A.allocate()
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in rows)
    _write(ROOT/'sources.json.gz',sources)
    files = [Path(m.__file__) for m in (S,S.L,S.L.V,J,L,A,partner,partner.D)]
    files += [Path(__file__),ROOT/'sources.json.gz',S.PLAN,S.ROOT/'summary.json',J.PLAN,S.B.H.C.S.R.MODEL]
    for j in (0,1):
        files.extend([S.ROOT/f'cases-{j}.json',S.ROOT/f'trials-{j}.npz'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.update(deck=deck,allocator_files=n,fixed=record['selected'],training=record,
        method='12 preassigned fresh development starts with TT1850 in both roles. '
        'Carry separate TT994 memory from same endpoint. After prior legal arm credit '
        'within the point, when onset public projection has height <1 m and absolute '
        'width >=.30 m, substitute one two-stage joint stroke for the entire approach '
        'in fixed. Chosen after examining the entire TT1822 bank, later shots included. '
        'Only ordinary strokes receive ordinary skill credit. No retraining the '
        'alternative. Opponent faults preserve count, replacement serves unpaid. '
        'Verify public command regeneration, all native replays and first changes.',
        gate='At least two net matched gains, higher total with no lower median, no '
        'additional immediate faults and >=99% verified replies to advance.')
    _write(PLAN,p)


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.low = None
            if active and eligible(x):
                self.low, = S.swing(x,ref,np.array(limits),self.coef,self.params)
                if self.m.recheck is not None:
                    next(self.m.recheck)
        if self.low is None:
            return super().step(j,x,q,prev,ref,limits)
        self.choice = dict(history_action=self.fixed,clock=None,slow=False)
        return np.r_[self.low[j],0.] if j<len(self.low) else np.zeros(6)


@contextmanager
def study():
    Select.coef = S.B.H.C.S.R.Arm().coef
    Select.params = np.array(_read(PLAN)['training']['params'])
    with (patch.multiple(J,ROOT=ROOT,PLAN=PLAN,Select=Select),J.study(),patch.object(L.O,'S',partner)):
        yield


def run(role,slot):
    with study():
        L.run(role,slot)


def verify(role):
    with study():
        J.W.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
