"""Continual adaptation of the pair of approach coefficients at point openings."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

from . import tt730_following_reflex as H
from .tt4_transfer_trial import _read,_write,_hash

N,B = H.N,H.B
M,P,L = N.M,N.P,N.J.L
T = M.T
ROOT = Path('artifacts/tt731_opening_course')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','reset','frozen','drive')


def stock(mode,i,role):
    return L.destination('live',L.PRACTICE+i,'stock')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    N.check()
    deck = L.check()['decks']['closing']
    assert _read(N.ROOT/'summary.json')['stats']['advance']
    assert not _read(H.ROOT/'summary.json')['summary']['extend']
    assigned = set(deck['continuation_ids'])|{v['id'] for v in deck['assessment']}
    used = {v[k] for g in B.T.PANELS for v in B.T.material(g) for k in ('id','parent')}
    used.update(v['id'] for v in N.check()['cases'])
    assert not assigned & used
    sources = [stock(None,i,None) for i in range(24)]
    for i,f in enumerate(sources):
        v = _read(f)
        assert v['complete'] and M.A.S.match.verify_stream(v,deck,i)==v['returns']
    files = [Path(__file__),Path(T.__file__),Path(M.__file__),Path(P.__file__),Path(B.__file__),
             Path(T.game.__file__),Path(M.P.audit.__file__),B.MODEL,M.F.MODEL,M.BANK,M.C.S.MODEL,
             N.PLAN,N.ROOT/'summary.json',H.PLAN,H.ROOT/'summary.json',L.PLAN,*sources]
    _write(PLAN,dict(deck=deck,roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT595 historical closing 24 in order. TT708 drive on all returns. Only for the '
        'first receipt of each point add TT729 preparation beginning at +5 or +6 with TT723 '
        'reference and real joint feedback. Skip absent or departing sight. For carry and reset '
        'adapt the two continuous signed preferences by recursive least squares using only '
        'the public award on that receipt. Target the current preference plus .2 times '
        '(award minus .8) times the selected coefficients. A success consolidates the pulse '
        'and reduces future plasticity there. A miss weakens the pulse without identifying '
        'the counterfactual. Ridge 4 around the initial predictor. Reset learns within a streak '
        'only, frozen retains the prior, drive omits the correction. Compare archived TT553. '
        'No strengthening on later shots where there was no intervention. No privileged input, '
        'planner or practice oracle during play. Only arm faults end streaks. Historical pilot.',
        gate='Advance carried learning only for higher median and total than drive, frozen, reset '
        'and TT553, with <=2 immediate failures and fewer than drive. Retain frozen as a motor '
        'candidate only if better median, total and fewer immediate failures than drive. Check '
        'replies, first receipts, replay all learning and reissue the longest carried game.'))


def key(x,q,ref,p):
    a = B.crossing(x)
    f = np.r_[a,abs(a[1]),abs(x[3]),ref[:5]-q[:5]]
    return np.r_[1.,np.tanh((f-p['mean'])/p['scale'])]


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.prior = _read(B.MODEL)['bounce']
        self.w = np.array(self.prior['w'])
        self.inv = np.eye(len(self.w))*.25
        self.n = 0
        if state:
            self.w[:] = state['w']
            self.inv[:] = state['inv']
            self.n = state['n']

    def state(self):
        return dict(w=self.w.tolist(),inv=self.inv.tolist(),n=self.n)

    def pulse(self,x,q,ref):
        k = key(x,q,ref,self.prior)
        z = np.tanh((k@self.w)/.2)
        z /= max(1.,np.abs(z).sum())
        return dict(k=k.tolist(),z=z.tolist())

    def select(self,k,practice):
        return dict(action=1)

    def update(self,e,legal):
        if not e or 'pulse' not in e or self.role not in ('carry','reset'):
            return
        a = e['pulse']
        gain = self.inv@a['k']
        step = gain/(1.+gain@a['k'])
        self.w += np.outer(step,.2*(float(legal)-.8)*np.array(a['z']))
        self.inv -= np.outer(step,gain)
        self.n += 1


class Player(P.Player):
    def __init__(self,model,memory):
        super().__init__(model,memory,np.zeros((10,5)))

    def award(self,legal):
        if self.active and 'pulse' in self.active:
            self.active.setdefault('choice',{})['pulse'] = self.active['pulse']
        super().award(legal)

    def command(self,x,q,ref,stride,lo,hi):
        if self.updates or self.memory.role=='drive':
            return M.Player.command(self,x,q,ref,stride,lo,hi)
        a = self.active
        j = self.tick-a['start'] if a else -1
        if j==5:
            a['fire'] = 5 if x is not None and x[5]>0 else 6
        if j in (5,6) and j==a['fire'] and not a['expired'] and x is not None and x[4]<-.85:
            pulse = self.memory.pulse(x,q,ref)
            a['pulse'] = pulse
            self.shift[j:] = pulse['z']@B.T.U.probes()[2:4,5,:]
            self.windows[-1]['preparation'] = dict(j=j,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),ticks=[])
        if a and 'pulse' in a and j<10:
            original = self.base.command
            def record(*args):
                u = original(*args)
                self.windows[-1]['preparation']['ticks'].append(u.tolist())
                return u
            with patch.object(self.base,'command',record):
                return super().command(x,q,ref,stride,lo,hi)
        return super().command(x,q,ref,stride,lo,hi)


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,Player=Player,ROLES=ROLES,
                          old=SimpleNamespace(path=stock))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        assert cmd in ROLES
        with M.context(),context():
            T.run(cmd)
