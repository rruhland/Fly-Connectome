"""CL1066. Separate adaptation on repeated and switched mechanisms."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import numpy as np

from . import response_persistence as run,intercept_body_score as review
from .response_persistence import ROOT,ROLES,ALLOCATION,ORDER,source,strength


def matched(data,limits):
    """Recompute persistence credit in batch on one sequence of actual movements."""
    grid = run.live.GRID
    pitch = run.PITCH
    step,lo,hi = limits[:,pitch]
    base = np.tile(run.live.base.prior()[:,None],(1,3))
    last,counts,rows = None,np.ones(2),[]
    for i,(g,traces) in enumerate(zip(data['games'],data['traces'],strict=True)):
        choices = np.stack([base] if last is None else [base,.9*last+.1*base])
        factor = dict(current=0.,recent=.5,learned=float(counts[1]/counts.sum()))
        error = {k:[] for k in factor}
        likelihood = np.ones_like(base)
        for p,trace in zip(g['points'],traces,strict=True):
            refs = np.tile(p['obs'][0][3][pitch],(len(grid),1))
            before = None
            for o,(sent,est,_,_) in zip(p['obs'],trace,strict=True):
                z = run.live.base.encoder(o[2][pitch])
                if before is not None:
                    d = (z-before-np.clip(refs-before,-.045,.045))/.006
                    likelihood /= 1.+d**2
                    likelihood /= likelihood.max(axis=0)
                before = z
                u = np.array(sent[pitch])
                if len(error['current'])<4 and max(abs(u))>1.e-6:
                    evidence = choices*likelihood
                    mass = evidence.sum(axis=1)
                    gains = (evidence.transpose(0,2,1)@grid)/mass
                    for k,w in factor.items():
                        weights = mass.prod(axis=1)*np.array([1.-w,w])[:len(choices)]
                        guess = np.average(gains,axis=0,weights=weights)
                        if k==data['role']:
                            np.testing.assert_allclose(guess,est,rtol=0.,atol=1.e-12)
                        error[k].append(float(np.mean(abs(guess-strength(ORDER[i])[pitch]))))
                refs = np.clip(refs+step*np.clip(grid[:,None]*u,-.8,.8),lo,hi)
        assert len(error['current'])==4
        credit = None
        if last is not None:
            support = (choices*likelihood).sum(axis=1).prod(axis=1)*counts
            share = support/support.sum()
            counts += share
            credit = float(share[1])
        rows.append(dict(i=i,prior=factor['learned'],credit=credit,mae={k:mean(v) for k,v in error.items()}))
        last = likelihood/likelihood.sum(axis=0)
    return rows


def partition(stats,records):
    def group(indices):
        return dict(scores=[stats['scores'][i] for i in indices],
                    total=sum(stats['scores'][i] for i in indices),
                    initial=mean(records[i]['initial'] for i in indices),
                    active=mean(records[i]['active'] for i in indices))
    return dict(first=group([0]),switch=group([i for i in range(1,len(ORDER)) if ORDER[i]!=ORDER[i-1]]),
                repeat=group([i for i in range(1,len(ORDER)) if ORDER[i]==ORDER[i-1]]),
                restore=group([6,7,8]))


def contrasts(stats,games,records):
    for k in ROLES:
        stats[k]['phases'] = partition(stats[k],records[k])
        data = run.worker._read(ROOT/k/f'live-{ROLES.index(k)}.json.gz')
        stats[k]['matched'] = matched(data,source.engine.motor.Motor(False).limits)
    result = {a+'_'+b:review.contrast(stats[a],stats[b],games[a],games[b])
              for a,b in [('current','nominal'),('recent','current'),('learned','recent'),('learned','current')]}
    for k in ('recent','current'):
        d = result['learned_'+k]
        d['score_pass'] = d['passed']
        d['better_repeat'] = stats['learned']['phases']['repeat']['initial']<stats[k]['phases']['repeat']['initial']
        d['passed'] = d['score_pass'] and d['better_repeat']
    return result


if __name__=='__main__':
    with patch.object(review.prior,'ORDER',ORDER),patch.object(source,'strength',strength):
        review.score(ROOT,ROLES,ALLOCATION,contrasts,{Path(__file__),Path(run.__file__),
                     Path(source.engine.motor.__file__),Path(run.live.base.__file__)})
