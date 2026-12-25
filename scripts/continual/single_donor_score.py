"""CL1099. Recompute prior and response from public records before grading play."""
from pathlib import Path
import numpy as np

from . import single_donor as run,intercept_body_score as review
from .single_donor import ROOT,ROLES,ALLOCATION,source,live,worker,ORDER,PITCH


def rebuild(limits):
    lessons = []
    for i,pair in enumerate(run.evidence(set())):
        raw = worker._read(source.ROOT/f'case-{i}.json.gz')['evidence']
        for j,profile in zip((0,2),pair,strict=True):
            z = source.learn(limits,np.array(raw['ref']),np.array(raw['q'][j]),np.array(raw['commands'][j]))
            np.testing.assert_allclose(z[:,PITCH],profile,atol=1.e-12,rtol=0.)
        lessons.append(pair)
    return lessons


def check_game(g,log,prior,limits,frozen):
    prob = prior.copy()
    grid = live.GRID
    stride,lo,hi = limits[:,PITCH]
    for p,segment in zip(g['points'],log,strict=True):
        last = None
        refs = np.tile(p['obs'][0][3][PITCH],(len(grid),1))
        expected,recorded = [],[]
        for o,(sent,estimate,center,_) in zip(p['obs'],segment,strict=True):
            z = live.base.encoder(np.array(o[2])[PITCH])
            if last is not None and not frozen:
                error = z-last-np.clip(refs-last,-.045,.045)
                prob /= 1.+(error/.006)**2
                prob /= prob.sum(axis=0)
            expected.append([prob.T@grid,(prob*refs).sum(axis=0)])
            recorded.append([estimate,center])
            last = z
            refs = np.clip(refs+stride*np.clip(grid[:,None]*sent[PITCH],-.8,.8),lo,hi)
        np.testing.assert_allclose(expected,recorded,atol=1.e-11,rtol=0.)
        first_hit = next((e['step'] for e in p['events'] if e['kind']=='contact' and e['side']==1),np.inf)
        paid = [e['time'] for e in p['events']
                if e['kind']=='legal_return' and e['side']==1 and e['step']>=first_hit]
        assert paid==p['counted_times']
    first = next(p for p in g['points'] if p['offers'])
    legal = bool(first['counted_times'])
    assert legal==(g['returns']>0)
    return legal


def opening(g,segments):
    j = g['requests'][0]['tick']
    for p,log in zip(g['points'],segments,strict=True):
        if not p['offers']:
            j -= len(log)
            continue
        assert j>=0 and not g['requests'][0]['revision']['changed']
        reference = np.array([o[3][PITCH] for o in p['obs'][j:j+20]])
        estimate = np.array([row[2] for row in log[j:j+20]])
        assert reference.shape==(20,3)
        return log[j:],float(np.rad2deg(abs(reference-estimate)).mean())
    raise AssertionError('Missing first playable feed')


def difference(a,b):
    for tick,(left,right) in enumerate(zip(a,b)):
        if np.max(abs(np.subtract(left[0],right[0])))>1.e-10:
            return tick
    return None


def contrasts(stats,games,records):
    limits = source.engine.motor.Motor(False).limits[:,:5]
    bank = rebuild(limits)
    logs = {}
    broad = np.tile(live.base.prior()[:,None],(1,3))
    for j,k in enumerate(ROLES):
        logs[k] = worker._read(ROOT/k/f'live-{j}.json.gz')['traces']
        legal = []
        for i,g,log in zip(ORDER,games[k],logs[k],strict=True):
            prior = broad if k=='current' else .9*bank[i][int(k=='opposite')]+.1*broad
            legal.append(check_game(g,log,prior,limits,k=='locked'))
        stats[k]['first_legal'] = legal
        traces,errors = zip(*(opening(g,x) for g,x in zip(games[k],logs[k],strict=True)))
        logs[k] = traces
        stats[k]['opening_center_deg'] = list(errors)
    result = {}
    for a,b in [('same','opposite'),('same','current'),('same','locked'),('locked','current')]:
        d = review.contrast(stats[a],stats[b],games[a],games[b])
        d['score_pass'] = d['passed']
        d['motion'] = stats[a]['play']['speed_jerk_ratio'][1]<=1.1*stats[b]['play']['speed_jerk_ratio'][1]
        d['passed'] = d['score_pass'] and d['motion']
        d['first_change'] = [difference(l,r) for l,r in zip(logs[a],logs[b],strict=True)]
        result[a+'_'+b] = d
    return result


if __name__=='__main__':
    review.score(ROOT,ROLES,ALLOCATION,contrasts,{Path(__file__),Path(run.__file__),
                 Path(source.engine.motor.__file__),Path(live.base.__file__)})
