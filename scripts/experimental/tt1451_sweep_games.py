"""Prospective paired practice of the shared TT1460 movement."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import tt1436_high_games as G, tt1460_swept_face as S, tt1186_rapid_control as L
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1451_sweep_games')
PLAN = ROOT/'protocol.json'
H,W,A,O = G.H,G.W,L.A,S.D.Spin


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(O.PLAN)
    source = S.ROOT/'summary.json'
    d = _read(source)
    assert d['protocol']==_hash(S.PLAN) and d['passed']
    scores = np.sum([r['legal'] for r in d['rows']],axis=0)
    action = int(scores.argmax())
    assert action
    with patch.multiple(A,ROOT=ROOT,SEED=14511212,N=8):
        deck,count,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    for part in ['keys','values']:
        assert not set(getattr(p['deck']['fingerprints'],part)()).intersection(
            getattr(deck['fingerprints'],part)())
    files = [Path(m.__file__) for m in (S,H,W,L,A,O,O.S,S.D.B,H.T)]
    files.extend([Path(__file__),ROOT/'sources.json.gz',S.PLAN,source,S.R.MODEL,O.PLAN])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.pop('spin_gate',None)
    p.update(deck=deck,allocator_files=count,indices=list(range(8)),roles=['prior','fixed'],
        action=action,fixed=_read(S.PLAN)['params'][action-1],
        method='Eight new practice starts, TT1366 reactive spin partner. Start each arm '
        'at the TT994 endpoint, carry ordinary online updates separately. When onset '
        'is TT1405 fast wing and valid inbound at +8, replace the remainder with '
        'the highest legal award movement across all 31 TT1460 approaches. Ties by '
        'index. Freeze this movement and withhold credit for the displaced finish. '
        'All other shots unchanged. No use of shot ID, partner cues or expert '
        'calls. Compare to ordinary prior. Check public command regeneration, '
        'full native witness, partner response, actual changes and continued '
        'awards including every start. No tuning or fresh qualification claim.',
        gate='Require at least two net gains on first matched interventions, '
        'higher total, no lower median, no new zeros and >=99% replies to advance.')
    _write(PLAN,p)
    print(action,count,_hash(PLAN),flush=True)


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            self.sweep_wing = S.D.B.family(x)
            self.sweep_cmd = None
        if j==8 and self.sweep_wing!='other' and x is not None and x[4]<-1.:
            self.sweep_cmd = S.finish(x,ref,limits,self.coef,self.fixed)[0]
        if self.sweep_cmd is None:
            return super().step(j,x,q,prev,ref,limits)
        self.choice = dict(sweep=self.sweep_wing,clock=None,slow=False)
        return np.r_[self.sweep_cmd[j-8],0.] if j<20 else np.zeros(6)


def run(role,slot):
    p = _read(PLAN)
    with (patch.object(H.H,'S',O.S),patch.multiple(H,ROOT=ROOT,PLAN=PLAN,INDICES=p['indices'],Select=Select)):
        H.run(role,slot)
        with patch.multiple(W,ROOT=ROOT/'replay',ROLES={role:SimpleNamespace(ROOT=ROOT,PLAN=PLAN)}):
            W.witness(role)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
