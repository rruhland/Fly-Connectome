"""Test whether signed feedback accumulates useful information across archived blocks."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2283_relative_choice as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2292_memory_span')
PLAN = ROOT/'protocol.json'
F = T.F
ROLES = ['carry','short','wins','losses','frozen','cold']
SPAN = 18


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(T.__file__),Path(F.__file__),T.PLAN,T.ROOT/'summary.json',
             F.Q.S.DATA,F.BANK,T.A.ROOT/'summary.json']
    _write(PLAN,dict(pins=F.W.T.G.B.A.pins(files),span=SPAN,roles=ROLES,
        method='After TT2283 and inspecting its early cumulative scores. Same 142 fixed '
        'approaches. Use relative choice, sequential chosen feedback only. Compare '
        'with selector reset to the same paired prior every 18 earned approaches, '
        'equal to the TT2280 online count. Also restrict updates by actual reward '
        'sign, freeze, or start from no paired evidence with full learning. '
        'Use earlier practice for both motor options in every case. Only a test '
        'of decisions on archived inputs. No inference about subsequent trajectories.',
        gate='Credit span if full beats periodic resets and frozen by >=3 each. '
        'Credit complementary signs if full exceeds either alone. No promotion.'))


def trial(role,x,pay,bank):
    mode = 'cold' if role=='cold' else 'online'
    actions,earned,size = [],[],[]
    for j,(q,r) in enumerate(zip(x,pay,strict=True)):
        if j==0 or (role=='short' and j%SPAN==0):
            actor = T.Relative(bank['x'],bank['y'],mode)
        k,_ = actor.choose(q)
        win = bool(r[k])
        size.append(len(actor.memory))
        if role not in ('frozen','losses' if win else 'wins'):
            F.R.Credit.feedback(actor,q,k,win)
        earned.append(win)
        actions.append(k)
    sums = [sum(earned[i:i+SPAN]) for i in range(0,len(earned),SPAN)]
    return dict(actions=actions,earned=earned,blocks=sums,updates=size,total=sum(sums))


def report():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    _,x,y,n = F.Q.G.load()
    with np.load(F.BANK) as b,np.load(F.Q.S.DATA) as f:
        pay = np.column_stack([y[n:,0],f['legal'][:,3]]).astype(bool)
        scores = {k:trial(k,x[n:],pay,b) for k in ROLES}
    old = _read(T.ROOT/'summary.json')['transfer']
    for a,b in [('carry','relative'),('frozen','relative_frozen')]:
        assert scores[a]['actions']==old[b]['actions'] and scores[a]['earned']==old[b]['rewards']
    wins = {k:v['total'] for k,v in scores.items()}
    return dict(plan=_hash(PLAN),results=scores,totals=wins,
                span=wins['carry']>=3+max(wins['short'],wins['frozen']),
                complementary=wins['carry']>max(wins['wins'],wins['losses']))


if __name__=='__main__':
    if not PLAN.exists():
        design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['totals'],s['span'],s['complementary'])
