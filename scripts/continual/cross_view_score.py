"""CL987. Independently recover the source of each public calibration estimate."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import cross_view as run, roll_gap_score as roll, paired_turns as paired
from .cross_view import ROOT,ROLES,job,sim,trial,PRIOR,motor,vision
from .mount_play_score import check
from .failure_transfer_score import full,score


def rebuild_edges(current,previous,model):
    def energy(delta,name):
        p = np.asarray(model[name]['precision'])
        return np.einsum('i,ij,j',delta,p,delta)-np.linalg.slogdet(p)[1]
    result = []
    for old in previous:
        wrist,side = None,None
        if old['x'] and current['x']:
            d = np.subtract(current['x'],old['x'])
            if energy(d,'local')<=energy(d,'other'):
                wrist = float(d@model['slope'])
        match = vision.register(old['image'],current['image'])
        if match and old['visual'] is not None and current['visual'] is not None:
            side = current['visual']-old['visual']-match['rotation']
        result.append(dict(wrist=wrist,side=side))
    return result


def reconstruct(history,edges,k,fallback):
    """Resolve two-step paths from their original signed measurement."""
    choices = [(4,0,'fixed',fallback,None)]
    for i,(row,diff) in enumerate(zip(history,edges,strict=True)):
        if k=='fixed':
            continue
        measured = row['lesson']['adjusted']
        if measured is not None:
            label = measured-sum(row['prefix']['prep'][-1]['issued'])
            if k in ('chain','direct') and diff['side'] is not None:
                choices.append((0,-i,'side',label+diff['side'],i))
            if diff['wrist'] is not None:
                choices.append((2,i if k=='first' else -i,'wrist',label+diff['wrist'],i))
        elif k=='chain' and row['cue']['method'] in ('side','wrist'):
            prev = row['cue']['method']
            first = row['cue']['source']
            root = history[first]
            anchor = root['lesson']['adjusted']-sum(root['prefix']['prep'][-1]['issued'])
            label = anchor+row['edges'][first][prev]
            other = 'wrist' if prev=='side' else 'side'
            if diff[other] is not None:
                choices.append((1 if other=='side' else 3,-i,'bridge_'+other,label+diff[other],i))
    _,_,name,value,index = min(choices)
    return dict(estimate=value,method=name,source=index)


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    prior = json.loads(trial.prior.STATE.read_text())
    fallback = json.loads(run.learn.MODEL.read_text())['fallback']
    model = json.loads(run.pivot.SOURCE.read_text())['model']
    slope = json.loads(PRIOR.read_text())['slope']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    data = []
    previous = []
    history = {k:[] for k in ROLES}
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:motor.policy(engine,g,'retain')),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist,offset in run.offers(g):
            batch = {k:next(rows) for k in ROLES}
            seen = {}
            with run.view(g,key,place,wrist,offset):
                obs = run.observe(key,level,angle)
                default = fallback[0]+fallback[1]*obs['x'][0]+fallback[2]*obs['x'][1] if obs['x'] else 0.
                edges = rebuild_edges(obs,previous,model)
                previous.append(obs)
                blocks = {k:paired.extract(batch[k]) for k in ('chain','direct')}
                n = min(map(len,blocks.values()))
                for k,r in batch.items():
                    assert k==r['role'] and r['seed']==key['seed'] and edges==r['edges']
                    cue = reconstruct(history[k],edges,k,default)
                    assert cue==r['cue'] and cue['estimate']==r['estimate'],(key['seed'],cue,r['cue'])
                    tag = min(11,max(-11,math.floor(-r['estimate']*4096/1080+.5)))
                    assert r['prefix']['origin']==[0.,*([tag*360/4096]*3),0.]
                    ref = seen.setdefault(tag,r)
                    assert r['source']==ref['role']
                    assert all(r[f]==ref[f] for f in ('prefix','trace','contacts','detections'))
                    virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
                    lesson = check.check_lesson(virtual,slope)
                    assert lesson['drift']==r['drift']
                    if level is None:
                        assert lesson['adjusted'] is None
                    history[k].append(r)
                    score.timing.timing(r,cost)
                    case = key,level,angle,j,cue['estimate']
                    metric,hold = score.evaluate(r,case,k,engine,actuator,g)
                    metric.update(cue=cue,drift=r['drift'],prediction=score.posterior(r,'broad',prior,True),
                                  roll=roll.verify_roll(dict(r,role='retain')),seen_wrist=bool(obs['x']),
                                  seen_side=obs['visual'] is not None)
                    if n and k in blocks:
                        metric['windows'] = dict(matched=paired.measure(blocks[k][:n],'measured'),
                                                 full=paired.measure(blocks[k],'measured'))
                    data.append((k,metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return data,process_time()-start


def grade(groups,waits,holds):
    def subset(test):
        rows = {k:list(filter(test,v)) for k,v in groups.items()}
        common = full.strongest([r for v in rows.values() for r in v])
        summaries = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                            methods=dict(Counter(r['cue']['method'] for r in v)),
                            missing=sum(r['drift'] is None for r in v)) for k,v in rows.items()}
        changes = {k:full.compare(rows['chain'],v,common) for k,v in rows.items() if k!='chain'}
        return dict(scores=summaries,changes=changes)
    parts = {k:subset(lambda r:r['offer'] in indices) for k,indices in
             dict(all=range(11),cold=[0],bridge=[2,7],update=[3,4,8,10],restore=[5,9]).items()}
    parts.update(weak=subset(lambda r:r['level']==.74),strong=subset(lambda r:r['level']==.83))
    windows = {m:{k:paired.totals([r['windows'][m] for r in groups[k] if 'windows' in r])
                  for k in ('chain','direct')} for m in ('matched','full')}
    a,b = windows['matched'].values()
    assert a['seconds']==b['seconds']
    new = [r['seed'] for r,s in zip(groups['chain'],groups['direct'],strict=True)
           if r['gate'] is None and s['gate'] is not None]
    early = [r['seed'] for v in groups.values() for r in v if r['write'] is not None and r['write']<0]
    def gained(part,k,threshold=2):
        d = parts[part]['changes'][k]
        return d['pair']['net']>=threshold and d['active']['drop_best']>0
    bridges = parts['bridge']
    checks = dict(bridge=gained('bridge','direct') and bridges['changes']['direct']['triple']['net']>=0
                  and bridges['scores']['chain']['tilt']<bridges['scores']['direct']['tilt'],
                  overall=gained('all','direct',0),updates=gained('update','first'),restore=gained('restore','recent'),
                  release=not new and not early and not any(r['allowed'] or r['wrote'] for v in waits.values() for r in v),
                  motion=a['turns']<=1.1*b['turns'] and a['jerk']<=1.1*b['jerk'])
    return dict(parts=parts,windows=windows,checks=checks,passed=all(checks.values()),early=early,
                new_misses=new,settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    prior = json.loads(run.pivot.SOURCE.read_text())
    assert all(score.base.digest(k)==v for k,v in prior['pins'].items())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==36 for v in groups.values()) and all(len(v)==8 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {Path(__file__),ROOT/'PROTOCOL.md',run.pivot.SOURCE,run.learn.MODEL,PRIOR,job.pair.host.CAL,
             trial.prior.STATE,score.audit.PLANT,Path('scripts/continual/roll_gap.cjs'),
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
             (run,motor,roll,run.unseen_mount,run.pivot.fit,vision,check,paired,run.learn,run.throw,trial,
              score,job,job.room,full)]}
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for k,v in result['parts'].items():
        print(k,[(r['pair'],r['triple'],r['all_active'],round(r['tilt'],2)) for r in v['scores'].values()])


if __name__=='__main__':
    main()
