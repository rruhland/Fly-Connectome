"""CL998. Reconstruct each continuous session, including prior motion at every boundary."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import session_play as run, continuous_ready_score as prior, visual_updates_score as visual
from .session_play import ROOT,ROLES,SCRIPT,sim,job,trial,PRIOR
from .continuous_ready_score import audit,paired,score,load,full
from .mount_play_score import check


def predict(history,r,model):
    if r['role']=='level':
        return dict(estimate=0.)
    if r['role']=='last':
        for a in reversed(history):
            if a['lesson']['adjusted'] is not None:
                return dict(estimate=a['lesson']['adjusted']-sum(a['prefix']['prep'][-1]['issued']))
        return dict(estimate=0.)

    def energy(x,k):
        p = np.asarray(model[k]['precision'])
        return np.einsum('i,ij,j',x,p,x)-np.linalg.slogdet(p)[1]
    edges = []
    for old in history:
        w = None
        if old['x'] and r['x']:
            d = np.subtract(r['x'],old['x'])
            if energy(d,'local')<=energy(d,'other'):
                w = float(d@model['slope'])
        edges.append(dict(wrist=w,side=None))
    return visual.predict(history,edges,r['role'],0.)


def verify(g,roles=ROLES,forecast=predict,return_check=prior.check_return):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    model = json.loads(run.pivot.SOURCE.read_text())['model']
    rows = iter(sim.play.read(run.path(g)))
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records,blocks = [],{}
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(run.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for k in roles:
            learner = run.Calibration(k)
            history,commands,last = [],[],None
            for item in run.offers(g):
                key,level,angle,j = item[0]
                r = next(rows)
                assert all(r[a]==v for a,v in key.items())
                assert (r['role'],r['offer'],r['level'],r['angle'])==(k,j,level,angle)
                expected = forecast(history,r,model)
                assert expected.keys()==r['cue'].keys() and r['estimate']==r['cue']['estimate']
                for a,b in expected.items():
                    assert r['cue'][a]==b or isinstance(b,float) and abs(b-r['cue'][a])<1e-12
                score.timing.timing(r,cost)
                with run.episode(engine,g,item,last,learner) as (initial,act,worlds):
                    assert all(r[a]==v for a,v in initial.items())
                    old = commands[-1] if commands else r['warm'][-1]
                    assert all(t['issued']==old['issued'] for t in r['idle'])
                    origin = r['prefix']['origin']
                    recovery = return_check(r,dict(trace=r['idle']))
                    view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                    def tick(header,sample):
                        return audit.relative(act(None,sample),origin)
                    audit.audit.verify(view,tick)
                    last, = worlds
                    assert last.times[-1]==2.
                    recovery['blade'] = prior.blade(last)
                commands.extend(r['warm']+r['idle']+r['prefix']['prep'])
                virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
                label = check.check_lesson(virtual,slope)
                history.append(r)
                learner.update(r['x'],r['cue'],label,origin)
                info = dict(seed=r['seed'],estimate=r['estimate'],recovery=recovery,cue=r['cue'],
                            visible=r['x'] is not None,feedback=label['adjusted'] is not None)
                if level is None:
                    m = dict(info,allowed=any(t['started'] or t['obs']['allowed'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']))
                    h = None
                else:
                    m = score.audit.full.measure(view,info,g)
                    m['windows'] = {}
                    blocks[k,j] = paired.extract(r),m
                    h = score.audit.hold.audit(dict(r,prefix=dict(prep=commands)),actuator)
                records.append((k,m,h))
                commands.extend(dict(issued=t['issued'],measured=t['measured']) for t in r['trace'])
            if k==roles[0]:
                first = history[0]
            else:
                assert all(history[0][f]==first[f] for f in ('warm','idle','prefix','trace','contacts','detections'))
    assert actuator.returncode==0 and next(rows,None) is None
    for j in range(1,6):
        for u in roles[1:]:
            keys = [(roles[0],j),(u,j)]
            n = min(len(blocks[key][0]) for key in keys)
            if n:
                for key in keys:
                    v,r = blocks[key]
                    r['windows'][u] = {m:paired.measure(v[:n],m) for m in ('measured','issued')}
    return records,process_time()-start


def grade(groups,waits,holds):
    scores = {}
    for name,ix in dict(all=range(6),cold=[0],later=range(1,6),repeats=[1,3,5],change=[2],back=[4]).items():
        scores[name] = {}
        for k,v in groups.items():
            sub = [r for r in v if r['offer'] in ix]
            scores[name][k] = dict(full.summary(sub),tilt=mean(abs(r['recovery']['blade']['tilt']) for r in sub),
                                    seen=sum(r['visible'] for r in sub),lessons=sum(r['feedback'] for r in sub))
    prep = {}
    for k,v in groups.items():
        m = [r['recovery'] for r in v+waits[k]]
        prep[k] = dict(flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']],
                       peak=max(r['arrival'] for r in m),path=max(r['blade']['path'] for r in m),
                       speed=max(r['blade']['speed'] for r in m),
                       measured=paired.totals([r['measured'] for r in m if r['measured']['speed'] is not None]),
                       issued=paired.totals([r['issued'] for r in m if r['issued']['speed'] is not None]))
    changes,checks = {},{}
    for u in ROLES[1:]:
        a,b = ([r for r in groups[k] if r['offer']>0] for k in ('filter',u))
        d = full.compare(a,b,full.strongest(a+b))
        motion = {m:{k:paired.totals([r['windows'][u][m] for r in groups[k] if u in r['windows']])
                     for k in ('filter',u)} for m in ('measured','issued')}
        x,y = motion['measured'].values()
        assert x['seconds']==y['seconds']
        misses = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
        changes[u] = dict(diff=d,motion=motion,new_misses=misses)
        checks[u] = dict(pairs=d['pair']['net']>=dict(relay=2,last=1,level=3)[u],
                         omit=d['pair']['drop_best_group']>0,fourth=d['triple']['net']>=0,
                         hits=d['active']['drop_best']>0,
                         permission=not misses and not any(r['write'] is not None and r['write']<0
                                                           for r in groups['filter']+groups[u])
                         and not any(r['allowed'] or r['wrote'] for r in waits['filter']+waits[u]),
                         motion=all(x[m]<=1.1*y[m] for m in ('jerk','turns')))
    return dict(scores=scores,prep=prep,changes=changes,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.pair.host.CAL,trial.prior.STATE,PRIOR,run.pivot.SOURCE,
             *[run.path(g) for g in range(4)],*[run.table_tool.source(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,run.table_tool,prior,visual,check,paired,score,full,audit,trial)],
             *[Path(f'scripts/continual/{s}.cjs') for s in (SCRIPT,run.previous.SCRIPT,'return_motion')]}
    load(run.previous.ROOT/'results.json',files)
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    with ProcessPoolExecutor(4) as pool:
        for records,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['cpu'])
    for name,v in result['scores'].items():
        print(name,[(k,r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2)) for k,r in v.items()])


if __name__=='__main__':
    main()
