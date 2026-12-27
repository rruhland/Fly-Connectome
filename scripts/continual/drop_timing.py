"""CL1671. Mechanical timing tolerance of the commands actually issued."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import gentle_return as play, flight_exchange as ref
from .flight_exchange import fork, sim

ROOT = Path("artifacts/cl1671_drop_timing")
MODES = ('carrier','flex')
TICKS = np.arange(-18,19)


def desynchronize(p,k):
    """Advance only free flight. CL1294 applies gravity before position."""
    if not isinstance(k,(int,np.integer)) or abs(k)>18:
        raise ValueError("Invalid time step")
    p = np.array(p,dtype=float)
    assert p[107]==1
    p[115:118] += (k/600.)*p[118:121]
    p[117] -= (9.81/600**2)*(k*(k+1)/2)
    p[120] -= k*9.81/600
    return p


def reason(contact,deadline):
    speed,rise,_,time,_ = contact
    if not time:
        return 'absent'
    if time>=deadline:
        return 'late'
    if speed<=.05:
        return 'speed'
    if rise<.045:
        return 'rise'
    return 'pass'


def grade(c,deadline):
    score = 0
    for y in c[1:]:
        why = reason(y,deadline)
        if why!='pass':
            return score,why
        score += 1
    raise AssertionError("Increase physical horizon")


def capture(g,mode):
    with patch.object(ref.active,'path',lambda *_:play.path(g,mode)), \
            patch.object(ref.active,'condition',lambda *_:play.condition(g,mode,[])):
        return ref.capture(g,'constant',mode)


def sensitivity(impact,r):
    p = r['params']
    us = np.array(r['tape'])[None]
    deadline = (r['stop']+p[107])/30
    n,why,detail = [],[],[]
    for k in TICKS:
        q = desynchronize(p,k)
        np.testing.assert_allclose(desynchronize(q,-k),p,atol=1.e-12,rtol=0)
        y = impact(q,us)[0]
        if k==0:
            actual = y[y[:,3]>0]
            target = np.array(r['expected']).reshape(-1,5)
            np.testing.assert_allclose(actual,target,atol=1.e-7,rtol=0)
            error = float(abs(actual-target).max(initial=0))
        score,failure = grade(y,deadline)
        n.append(score)
        why.append(failure)
        detail.append(y[:4].tolist())
    floor = [min(n[18-j:19+j]) for j in range(19)]
    return dict(seed=r['seed'],group=r['group'],offer=r['offer'],mode=r['player'],
           level=p[109],deadline=deadline,error=error,measured=r['measured'],n=n,why=why,
           floor=floor,detail=detail)


def compute():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(play.__file__),Path(ref.__file__),
         Path(fork.__file__),Path(sim.__file__),sim.FIT,sim.CPP,fork.CONTACT,
         sim.CPP.with_suffix('.cjs')]
    cases = []
    with fork.runtime() as impact:
        for g in range(4):
            for mode in MODES:
                files.extend([play.path(g,mode),play.ROOT/f'cost-{mode}-{g}.json'])
                cases.extend(sensitivity(impact,r) for r in capture(g,mode))
                print(g,mode,play.gap.job.base.cpu(),flush=True)
    assert len(cases)==48
    stats = {}
    for mode in MODES:
        values = [r for r in cases if r['mode']==mode]
        n,floor = [np.array([r[key] for r in values]) for key in ('n','floor')]
        stats[mode] = dict(totals=n.sum(0).tolist(),minimum=floor.sum(0).tolist(),
                   first=(floor>=1).sum(0).tolist(),pairs=(floor>=2).sum(0).tolist(),
                   triples=(floor>=3).sum(0).tolist(),best=n.max(1).tolist())
        print(mode,n.sum(0)[::6].tolist(),floor.sum(0)[::6].tolist())
    result = dict(stats=stats,rows=cases,cpu=play.gap.job.base.cpu(),pins=play.src.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    compute()
