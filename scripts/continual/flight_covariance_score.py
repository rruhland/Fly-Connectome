"""CL1034. Independent dense covariance reconstruction, motion and active outcomes."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import flight_covariance as study,lift_reserve_score as previous,rate_debt as debt
from .flight_covariance import ROOT,ROLES,SCRIPT,sim
from .lift_reserve_score import replay,paired,score

OPTICS = Path('artifacts/cl666_motion_frame/results.json')


def reconstruct(r,prior,period):
    x = debt.columns(r['weights'],r['h'])
    n = len(x)
    matrix = np.zeros((3*(n+1),8))
    matrix[:3,:3] = np.eye(3)
    matrix[3:,3:] = x.reshape(-1,5)
    lag = np.subtract.outer(np.arange(n+1),np.arange(n+1))
    kernel = .5*(np.eye(n+1)+np.cos(2*np.pi*lag/period))
    cov = np.kron(kernel,np.eye(3))
    ridge = np.diag([0.]*3+[.35**2]+[.016**2*4]*4)
    target = np.r_[prior,np.r_[r['aim'],np.repeat(r['demand'],4)]-r['pending']]
    pred = cov@matrix@np.linalg.solve(matrix.T@cov@matrix+ridge,target)
    return pred[3:6]


def check(row,ref):
    n = 0
    g = -json.loads(OPTICS.read_text())['symmetric'][0][3]
    trace = row['trace']
    for i,t in enumerate(trace):
        r = t.get('readout')
        if not r:
            continue
        e = t['effect']
        if e['n']:
            v = e['cue']['rise'] if e['cue'] else -e['request']['incoming']
        else:
            v = t['opening']['rise']
        if row['role']=='target' or v<=.25:
            v = np.sqrt(2*g*.16)
        period = 60*v/g
        assert abs(period-r['period'])<1.e-9 and i>1
        prev = np.subtract(trace[i-1]['issued'][1:4],trace[i-2]['issued'][1:4])
        np.testing.assert_allclose(prev,r['prev'],atol=1.e-10)
        np.testing.assert_allclose(reconstruct(r,prev,period),r['change'],atol=1.e-8,rtol=0)
        n += 1
    return n


def verify(g):
    with sim.experiment(ROOT,SCRIPT,ROLES):
        return score.verify(g)


def main():
    files = {Path(__file__),OPTICS,debt.FILTERS,Path(debt.__file__),Path(previous.__file__),Path(paired.__file__),
             *[Path('scripts/continual')/(k+'.cjs') for k in ('second_deadline','common_lift','rebound_power','motion_prior')]}
    result = replay.paired(study,verify,check,files)
    with patch.multiple(previous,ROOT=ROOT,ROLES=ROLES):
        result['matched'] = previous.movement()
    checks = previous.decide(dict(result,scores=dict(result['scores'],prior=result['scores']['target'])))
    result['full_motion'] = checks.pop('motion')
    result.update(checks=checks,advance=all(checks.values()))
    replay.save(ROOT,result)
    print([(k,d['fast'],d['turns'],d['jerk']) for k,d in result['matched'].items()])


if __name__=='__main__':
    main()
