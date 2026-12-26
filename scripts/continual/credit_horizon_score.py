"""CL1572. Compare two-drop returns against a matched persistent base history."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import credit_horizon as study, settle_credit_score as prior
from .credit_horizon import ROOT, read, job, motor, run
from .settle_credit_score import old, view, grade, audit


def verify(rows, g, j, receipts, model, weights):
    events = []
    memory = [0.,0]
    for index,(r,frames) in enumerate(zip(rows,receipts,strict=True)):
        grade.timing.verify(r,frames,run.CLOCK)
        marks, start = view.frames(r)
        cue = view.feature(marks,'rise')
        choice = None
        if cue:
            role = 'always' if index==j else 'base'
            choice = run.selector(marks[:cue[0]+1],model,memory,role)
        assert choice==r['estimate_rise'] and memory==r['earlier']
        assert r['duration']==run.update(marks,memory,choice)
        for i,t in enumerate(r['trace']):
            if t['choice']:
                use = index==j and (t['obs']['now']-start)*1000+1.e-7>=marks[cue[0]].read
                assert use == t['braking']['used']
                v = np.subtract(r['trace'][i-1]['issued'][1:4],r['trace'][i-2]['issued'][1:4])/motor.ref.STEP
                events.append((t,choice if use else None,v))
    queue = iter(events)
    braking = old.law.safe

    def actual(d,u,o):
        t,event,v = next(queue)
        c = t['choice']
        bias = np.zeros(3)
        if event:
            inputs = motor.basis(c['originalH'], event['gap'], c['body'], o, [event['location']])
            bias = motor.policy(weights,inputs)[0]
            k = 7 if c['period'] is None else 4
            d = np.clip(np.floor(d+bias+.5), np.maximum(-8,v-k), np.minimum(8,v+k))
        np.testing.assert_allclose(bias,t['braking']['bias'],rtol=0,atol=1.e-8)
        return braking(d,u,o)

    offers = run.OFFERS[:len(rows)]
    with (patch.multiple(job,FIRST=run.FIRST,HEIGHTS=run.HEIGHTS,OFFERS=offers,launch=run.launch,
                        level=run.level,style=lambda g,i:'mixed'),
          patch.object(old,'OFFERS',offers), patch.object(old.law,'safe',actual)):
        proof = old.verify(rows,g,run.CLOCK,'instant')
    assert len(events)==proof[0] and next(queue,None) is None
    return proof


def same(a,b):
    assert a['seed']==b['seed'] and a['level']==b['level']
    altered = next((u['i'] for t,u in zip(a['trace'],b['trace'],strict=True)
                    if t['issued']!=u['issued']),None)
    common = audit.interval(a) & audit.interval(b)
    arms = {key:grade.summarize(r,common) for key,r in [('base',a),('one',b)]}
    return dict(seed=a['seed'],level=a['level'],altered=altered,delta=arms['one']['hits']-arms['base']['hits'],
                prep=a['prefix']['origin']!=b['prefix']['origin'],
                response=a['local_body']!=b['local_body'],**arms)


def pair(g,j,original,branch,model):
    a,b = original[j],branch[j]
    assert original[:j]==branch[:j]
    assert all(a[k]==b[k] for k in ('prefix','warm','idle','local_body','x','cue','earlier'))
    for x,y in zip(a['trace'],b['trace'],strict=True):
        assert x['obs']==y['obs'] and x['encoder']==y['encoder']
        if x['issued']!=y['issued']:
            assert y['braking']['used']
            break
    choices = {}
    marks,_ = view.frames(a)
    cue = view.feature(marks,'rise')
    for mode in run.MODES:
        action = run.selector(marks[:cue[0]+1],model,a['earlier'],mode) if cue else None
        choices[mode] = bool(action and action['use'])
    return dict(g=g,j=j,choices=choices,now=same(a,b),
                following=same(original[j+1],branch[j+1]) if j+1<len(branch) else None)


def contrast(rows, mode):
    selected = [v for v in rows if v['choices'][mode]]
    def effect(at):
        trials = [r[at] for r in selected if r[at]]
        motion = [v for v in trials if v['base']['motion']]
        return dict(gained=[v['seed'] for v in trials if v['delta']>0],
            lost=[v['seed'] for v in trials if v['delta']<0],n=len(trials),
            changes=sum(v['altered'] is not None for v in trials),
            delta=sum(v['delta'] for v in trials),
            lost_pair=[v['seed'] for v in trials if v['base']['hits']>=2>v['one']['hits']],
            measured={m:sum(v[m]['motion']['measured']['fast'] for v in motion) for m in ('base','one')})
    now, later = effect('now'), effect('following')
    return dict(now=now,following=later,sum=now['delta']+later['delta'])


def main():
    files = [Path(__file__),Path(prior.__file__),Path(grade.__file__),Path(old.__file__)]
    cost, packets = grade.load_costs(ROOT,files)
    model = json.loads(run.MODEL.read_bytes())
    weights = np.asarray(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])[None]
    rows = []
    for g,data in enumerate(packets):
        original = read(run.path(g,'base'))[:-1]
        for j,x in enumerate(original):
            proof = None
            branch = original[:study.length(j)]
            if x['estimate_rise'] is not None:
                branch = read(study.path(g,j))
                assert len(branch)==study.length(j)
                proof = verify(branch,g,j,data[str(j)],model,weights)
            row = pair(g,j,original,branch,model)
            rows.append(dict(row,proof=proof))
            print(g,j,row['now']['delta'],(row['following'] or {}).get('delta'),flush=True)
    stats = {m:contrast(rows,m) for m in run.MODES[1:]}
    for m,s in stats.items():
        print(m,s)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(pins=motor.src.pins(files),rows=rows,stats=stats,generation=cost,
                       audit=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
