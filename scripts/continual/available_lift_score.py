"""CL1019. Rebuild the instantaneous ceiling and the issued inverse independently."""
from pathlib import Path
import numpy as np
from . import available_lift as study, rate_debt as debt, low_rebound_score as replay
from .available_lift import ROOT,ROLES,SCRIPT,sim
from .body_recheck import score


def ceiling(a,delta,both):
    # Solve the primal fractional knapsack. Flip coordinates so every pitch
    # contribution is positive and allocate remaining pitch in marginal order.
    p = a[:,0]
    gain = a[:,1:].mean(axis=1)
    if not both:
        return debt.LIMIT*abs(gain).sum()
    use = np.flatnonzero(p)
    slope = gain[use]/p[use]
    cap = abs(p[use])*debt.LIMIT
    remaining = np.clip(delta+cap.sum(),0.,2*cap.sum())
    v = debt.LIMIT*abs(gain[p==0]).sum()-slope@cap
    for i in np.argsort(-slope):
        allocation = min(2*cap[i],remaining)
        v += slope[i]*allocation
        remaining -= allocation
    return v


def check(row,ref):
    n = 0
    for t in row['trace']:
        r = t.get('readout')
        if not r:
            continue
        e = t['effect']
        assert ('cap' in r)==bool(e['n']>=2 or e['cue'])
        if 'cap' not in r:
            continue
        a = debt.columns(r['weights'],r['h']).reshape(-1,len(debt.TAPS)+1)
        cap = np.mean(r['pending'][1:])+ceiling(a,r['aim']-r['pending'][0],row['role']=='broad')
        target = min(r['demand'],max(0.,cap))
        np.testing.assert_allclose([cap,target],[r['cap'],r['requested']],atol=1e-9,rtol=0)
        delta = np.r_[r['aim'],np.repeat(target,len(debt.TAPS))]-r['pending']
        ridge = np.diag([.35**2]+[.016**2*len(debt.TAPS)]*len(debt.TAPS))
        expected = a[:3]@np.linalg.solve(a.T@a+ridge,delta)
        np.testing.assert_allclose(expected,r['change'],atol=1e-8,rtol=0.)
        n += 1
    return n


def verify(g):
    with sim.experiment(ROOT,SCRIPT,ROLES):
        return score.verify(g)


def decide(result):
    s = result['scores']
    t,b = s['broad'],s['base']
    return dict(fourth=t['triple']>=b['triple']+2,pairs=t['pair']>=b['pair'],
                total=result['effects']['base']['active']['drop_best']>0,
                edges=t['ends'].get('edge',0)<=b['ends'].get('edge',0),
                release=result['tests']['base']['permission'] and t['misses']<=b['misses'],
                motion=result['tests']['base']['moving'],
                specific=all(t[k]>s['speed'][k] for k in ('all_active','triple')))


def main():
    files = {Path(__file__),debt.FILTERS,Path(debt.__file__),Path('scripts/continual/second_deadline.cjs'),
             Path('scripts/continual/common_lift.cjs'),debt.ROOT/'results.json'}
    result = replay.paired(study,verify,check,files)
    assert min(result['audited'].values())>0
    result['checks'] = decide(result)
    result['advance'] = all(result['checks'].values())
    replay.save(ROOT,result)


if __name__=='__main__':
    main()
