"""Complete practice games against deep, fast left shots after seven earlier lessons."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1301_left_practice as H, tt1388_block_direction as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1395_block_games')
PLAN = ROOT/'protocol.json'
T,G,M = H.base.T,H.base.G,A.M
INDICES = list(range(12,20))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__),Path(A.__file__),Path(M.__file__),Path(H.__file__),
             H.PLAN,A.PLAN,A.ROOT/'summary.json',A.D.ROOT/'summary.json',M.R.rotary.MODEL]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    prior = {r['launch'] for r in _read(A.D.ROOT/'summary.json')['rows']}
    assert not {p['deck']['assessment'][i]['id'] for i in INDICES}&prior
    model = _read(A.PLAN)['model']
    fixed = A.policies(model,[0.]*6)[2]
    p.update(indices=INDICES,roles=['prior','fixed'],fixed=fixed.tolist(),
        method='TT957 development deck following the TT1301 practice starts. '
        'Same TT994 endpoint with separate continual memory. Identical fast '
        'left partner. Replace the stroke only for TT1385 eligible public '
        'onsets. TT1388 fixed roll tied directional in historical awards. '
        'Frozen specialized block, no credit to displaced stroke. Other '
        'skills keep learning as in prior. No filtering openings. Compare '
        'complete scores, first matched changes and specialized stroke '
        'returns. This is a narrow stress test on historical starts.',
        gate='Seek two net saves on matched first changes, higher total, '
        'no extra zeros and >=99% partner. No broad qualification.')
    _write(PLAN,p)


class Select(T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.low = M.Block(self.coef,self.fixed) if M.D.left(x) else None
        if self.low is None:
            return super().step(j,x,q,prev,ref,limits)
        if j==0 and self.m.recheck is not None:
            next(self.m.recheck)
        self.choice = None
        if j>=20:
            return np.zeros(6)
        return np.r_[self.low.step(j,x,ref[None],limits)[0],0.]


def run(role,slot):
    assert role in ('prior','fixed')
    Select.coef = M.R.rotary.Arm().coef
    Select.fixed = _read(PLAN)['fixed']
    summarize = G.P.summarize
    def actual(points,grid):
        c = summarize(points,grid)
        del c['by_request']
        return c
    with (patch.multiple(H.base,ROOT=ROOT,PLAN=PLAN,S=H.S),
          patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=(role,),INDICES=INDICES,
                         motor=lambda _:T.motor('prior'),Memory=T.Memory,context=H.base.course,
                         check_families=H.S.check_game),
          patch.object(G.P,'summarize',actual),
          patch.object(T,'Select',Select) if role=='fixed' else nullcontext()):
        G.run(role,int(slot))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
