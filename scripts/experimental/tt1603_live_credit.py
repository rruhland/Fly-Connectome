"""Check whether a real preceding mistake changes the next live return."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import tt1602_transfer_values as V
from .tt4_transfer_trial import _read,_write,_hash

U,F = V.U,V.U.C.F
H,L,W = F.H,F.L,F.W
ROOT = Path('artifacts/tt1603_live_credit')
BANK = ROOT/'values.npz'
MODES = ('online','frozen')


def design():
    ROOT.mkdir()
    src = U.ROOT/'summary.json'
    train = [r for r in _read(src)['rows'] if r['panel']!='1543']
    test = [r for r in _read(src)['rows'] if r['panel']=='1543']
    assert all({r[k] for r in train}.isdisjoint(r[k] for r in test) for k in ('launch','release'))
    with np.load(U.BANK) as f:
        np.savez_compressed(BANK,params=f['params'],coef=f['coef'],
            x=[r['early'] for r in train],y=[r['legal'] for r in train])
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        p = _read(F.PLAN)
        files = [Path(m.__file__) for m in (V,U,U.A,U.T,H,L,W)]
        files.extend([Path(__file__),BANK,V.PLAN,V.ROOT/'summary.json',src,U.BANK,U.A.PLAN,
                      F.PLAN,F.ROOT/'prior.json',F.ROOT/'summary.json'])
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
        p['start']['credit_updates'] = []
        p.update(fixed=_read(U.A.PLAN)['center'],mode=mode,roles=['fixed'],
          method='Causal check of the single TT1602 online save on launch 11157 after an '
          'ordinary loss on 9198. All twelve TT1543 historical starts and full live '
          'continuations. Original TT994 memory updates in each arm except displaced '
          'movements. At +6 on earned replies only, read one direct gesture with '
          'the TT1602 value function from 97 historical training approaches. Online '
          'incorporates just the chosen action and actual public outcome. Frozen '
          'withholds those updates from the new value function only. Verify complete '
          'memory chains, public command reproduction and separate native witness. '
          'Isolated gate already failed. No qualification or promotion.',
          gate='Verify a difference on 11157 under identical incoming history. Measure '
          'on all games and record any lost earlier wins. No tuning.')
        _write(folder/'protocol.json',p)


class Memory(H.T.Memory):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.valuation = V.Values(self.bank['x'],self.bank['y'],self.mode)
        self.valuation.memory = [(np.array(q),k,d) for q,k,d in state['credit_updates']]

    def state(self):
        return dict(super().state(),credit_updates=[[q.tolist(),k,d] for q,k,d in self.valuation.memory])

    def update(self,e,legal):
        super().update(e,legal)
        if e and 'estimate' in e:
            self.valuation.feedback(np.array(e['estimate']),e['program'],legal)


def gesture(ticks,limits,bank,k):
    assert 1<=k<=3*U.N
    t = ticks[6]
    z = bank['params'][k-1:k]
    if k<=2*U.N:
        return U.T.motion(t['x'],t['ref'],np.asarray(limits),bank['coef'],z)[0]
    return U.current(ticks,np.asarray(limits),z)[0]


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            self.continuing = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.ticks,self.program,self.estimate = [],0,None
        if self.continuing and j<=6:
            self.ticks.append(dict(x=x,q=q,ref=ref))
            if j==6 and x is not None and x[4]<-.85:
                self.estimate = U.A.key(self.ticks,self.fixed)[1]
                self.program = self.mem.valuation.choose(self.estimate)
                if self.program:
                    self.motion = gesture(self.ticks,limits,self.bank,self.program)
        if self.program:
            u = np.r_[self.motion[j-6],0.] if j<38 else np.zeros(6)
            self.choice = dict(clock=None,slow=False)
        else:
            u = super().step(j,x,q,prev,ref,limits)
        if self.estimate is not None:
            self.choice = dict(self.choice or dict(clock=None,slow=False),estimate=self.estimate.tolist(),
                               program=self.program)
        return u


@contextmanager
def study(mode):
    folder = ROOT/mode
    plan = folder/'protocol.json'
    info = SimpleNamespace(ROOT=folder,PLAN=plan)
    with (patch.multiple(L,ROOT=folder,PLAN=plan,BANK=BANK,Select=Select),
          patch.multiple(W,ROOT=folder/'replay',ROLES={'fixed':info}),patch.object(H.T,'Memory',Memory)):
        yield


def run(mode,slot):
    assert mode in MODES
    with np.load(BANK) as f:
        Memory.bank,Memory.mode = dict(f),mode
    with study(mode):
        L.run('fixed',slot)


def witness(mode):
    with study(mode):
        W.witness('fixed')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
