"""CL962. Reconstruct every rate, covariance, posterior and conditioned increment."""
from pathlib import Path
import json
import numpy as np

from . import repeat_transfer as study, low_rebound_score as replay, motion_prior_score as inverse
from .repeat_transfer import ROOT, SCRIPT, ROLES, sim, PRIOR
from .flight_error import G, SCALE
from .body_recheck import score


def stretch(lags, factor, n):
    t = np.arange(n+1)*factor
    return np.array([np.interp(t,np.arange(len(lags)),x,right=0.)
                     for x in lags.reshape(len(lags),-1).T]).T.reshape(-1,3,3)


def check(row,ref):
    state = json.loads(PRIOR.read_text())
    role = row['role']
    lags = study.prior.prior(np.array(state['lags']), 'temporal' if role=='temporal' else 'full')
    tape = row['prefix']['prep']+row['trace']
    n = 0
    for i,t in enumerate(tape):
        r = t.get('readout')
        if not r:
            continue
        e = t['effect']
        cue = e['cue'] if e['n'] else t['opening']
        v = cue['rise'] if cue else -e['request']['incoming']
        factor = 1 if role=='unscaled' else state['scale']/max(4,60*v/G)
        assert abs(r['factor']-factor)<1e-12
        prev = np.subtract(tape[i-1]['issued'][1:4],tape[i-2]['issued'][1:4])
        np.testing.assert_allclose(r['prev'],prev,atol=1e-10,rtol=0)
        warped = stretch(lags,factor,int(np.ceil(r['h'])))
        np.testing.assert_allclose(inverse.solve(r,warped),r['change'],rtol=0,atol=1e-8)
        n += 1
    return n


def verify(g):
    with sim.experiment(ROOT,SCRIPT,ROLES):
        return score.verify(g)


def decide(result):
    s = result['scores']
    t,b = s['broad'],s['base']
    return dict(fourth=t['triple']>=b['triple']+2, pairs=t['pair']>=b['pair'],
                total=result['effects']['base']['active']['drop_best']>0,
                edges=t['ends'].get('edge',0)<=b['ends'].get('edge',0),
                release=result['tests']['base']['permission'], motion=result['tests']['base']['moving'],
                specific=all(t[k]>s[v][k] for v in ROLES[1:] for k in ('all_active','triple')))


def main():
    assert study.train()==json.loads(PRIOR.read_text())
    files = {Path(__file__), PRIOR, SCALE, Path(study.prior.__file__), Path(inverse.__file__),
             *[Path(f'scripts/continual/{s}.cjs') for s in ('second_deadline','motion_prior','rebound_power')],
             *[sim.trial.ROOT/f'part-{g}.json.gz' for g in range(4)]}
    result = replay.paired(study,verify,check,files)
    assert min(result['audited'].values())>0
    result['checks'] = decide(result)
    result['advance'] = all(result['checks'].values())
    replay.save(ROOT,result)


if __name__=='__main__':
    main()
