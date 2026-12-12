"""Paired complete games for the cross-arrival reward rule on new TT1366 starts."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1501_paired_policy as V, tt1451_sweep_games as F
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1502_spinning_transfer')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'policy.npz'
H,T,O = F.H,V.T,F.O
Y = H.T.Y
N = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(V.ROOT/'summary.json')['passed']
    p = _read(O.PLAN)
    rows = _read(T.R.B.ROOT/'summary.json')['rows']
    with np.load(T.LIB) as f:
        np.savez_compressed(BANK,paths=f['paths'],x=[r['feature'] for r in rows],
            y=np.c_[[r['paid'] for r in rows],_read(T.ROOT/'summary.json')['legal']],
            stable=[d['retained']>=10 for d in _read(T.PLAN)['demos']])
    with patch.multiple(F.A,ROOT=ROOT,SEED=15021212,N=N):
        deck,count,sources = F.A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    excluded = {r['launch'] for r in rows} | set(_read(T.A.PLAN)['launches'])
    assert not set(map(int,deck['fingerprints']))&excluded
    for part in ['keys','values']:
        assert not set(getattr(_read(F.PLAN)['deck']['fingerprints'],part)()).intersection(
            getattr(deck['fingerprints'],part)())
    files = [Path(m.__file__) for m in (H,T,T.A,F,V,O,O.S,H.T,Y)]
    files.extend([Path(__file__),BANK,ROOT/'sources.json.gz',T.PLAN,T.LIB,T.ROOT/'summary.json',
                  T.A.PLAN,T.R.B.ROOT/'summary.json',V.PLAN,V.ROOT/'summary.json',O.PLAN])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.pop('spin_gate',None)
    p.update(deck=deck,allocator_files=count,indices=list(range(N)),roles=['prior','fixed'],
        fixed=_read(T.A.PLAN)['center'],
        method='Twelve preassigned new TT1366 reactive spin practice starts. Same TT994 '
        'starting player. Carry ordinary online memory through arm losses independently. '
        'After a public award in this point only, on a TT1405 fast wing, use TT1501 '
        'primary paired rule with all TT1500 practice outcomes. Rank once at onset, '
        'then use the single selected reference trajectory. Prior and unchanged shots '
        'receive ordinary credit. Fixed intervention receives no further training. '
        'Compare all complete scores to prior. Verify public command regeneration, '
        'reissue every command natively, count first matched changes, answer rate and '
        'actual successive variation. No tuning or qualification claim.',
        gate='Require two net first matched gains, higher total, no lower median, no '
        'additional immediate losses and >=99% physical replies for the changed player.')
    _write(PLAN,p)
    print(count,_hash(PLAN),flush=True)


class Player(Y.Player):
    def command(self,*args,**kwargs):
        self.model.has_return = bool(self.updates)
        return super().command(*args,**kwargs)


original_verify = Y.verify


def verify(g,m,mem,live):
    # Rebuild the same public award flag at each onset from earlier public credit.
    m.prior_returns = iter(any(c['legal'] for c in pt['credit'][:k])
                           for pt in g['points'] for k in range(len(pt['windows'])))
    try:
        result = original_verify(g,m,mem,live)
        assert next(m.prior_returns,None) is None
        return result
    finally:
        m.prior_returns = None


def pick(bank,center,x,q):
    key = T.A.key(dict(x=x,q=q),center)
    # The primary award comparison in TT1501, with only public inputs.
    w = np.linalg.norm(key-bank['x'],axis=1)
    sigma = max(1.,np.sort(w)[7]/2.)
    w = np.exp(-.5*(w/sigma)**2)
    d = bank['y'][:,1:].astype(float)-bank['y'][:,:1]
    score = w@d-np.sqrt(.25+(w**2)@(d**2))
    return int(np.r_[0.,np.where((d>0).sum(0)>=2,score,-np.inf)].argmax())


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.lesson = 0
            if active and x is not None and T.D.B.family(x)!='other':
                self.lesson = pick(self.bank,self.fixed,x,q)
            if self.lesson:
                self.history_path = T.A.fold(self.bank['paths'][self.lesson-1],T.A.side(x),self.fixed)
                if self.m.recheck is not None:
                    next(self.m.recheck)
        if not self.lesson:
            return super().step(j,x,q,prev,ref,limits)
        self.choice = dict(history_action=self.lesson,clock=None,slow=False)
        if j>=20:
            return np.zeros(6)
        stride,lo,hi = [v[:5] for v in limits]
        return np.r_[np.clip((np.clip(self.history_path[j],lo,hi)-ref[:5])/stride,-.8,.8),0.]


def run(role,slot):
    with np.load(BANK) as data:
        Select.bank = dict(data)
    with (patch.object(H.H,'S',O.S),patch.multiple(H,ROOT=ROOT,PLAN=PLAN,INDICES=list(range(N)),Select=Select),
          patch.multiple(Y,Player=Player,verify=verify) if role=='fixed' else nullcontext()):
        H.run(role,slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
