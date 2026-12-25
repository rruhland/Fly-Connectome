"""CL1007. Directly separate wrist coverage from the numerical flight lesson."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import floor
from pathlib import Path
from statistics import mean
from time import process_time

from . import view_control as run, camera_carry_score as base
from .view_control import ROOT,ROLES,play
from .camera_carry_score import load,score,full,sim,replay,prior,SCHEDULE

STEP = 360/4096


def forecast(history,r,model):
    def remove(t):
        label = t['lesson']['adjusted']
        if label is not None:
            label = t['estimate']+sum(t['prefix']['prep'][-1]['issued'])
        return dict(t,lesson=dict(adjusted=label))
    return base.forecast(list(map(remove,history)),dict(r,role='nearest'),model)


def tag(value):
    return min(11,max(-11,floor(-value/(3*STEP)+.5)))


def diagnose(rows,metrics):
    alternative = run.Visual('shadow')
    labels = []
    for j,r in enumerate(rows):
        cue = alternative.read(r['x'])
        assert (cue['method'],cue['source'])==(r['cue']['method'],r['cue']['source'])
        chosen,pred = tag(r['estimate']),tag(cue['estimate'])
        assert r['prefix']['origin']==[0.,chosen*STEP,chosen*STEP,chosen*STEP,0.]
        alternative.update(r['x'],cue,r['lesson'],r['prefix']['origin'])
        if not j or r['level'] is None:
            continue
        src = cue['source']
        flag = lambda i:bool(full.counts(metrics[rows[i]['seed']])['pair'])
        labels.append(dict(seed=r['seed'],event=base.event(SCHEDULE[metrics[r['seed']]['group']],j),
                           back=j>=8,after_failure=not flag(j-1),from_failure=src is not None and not flag(src),
                           source=src,changed=chosen!=pred,estimate=cue['estimate'],
                           measured=r['angle']+3*chosen*STEP,shadow=r['angle']+3*pred*STEP))
    return labels


def summary(data):
    def describe(rows):
        values = {k:[r[k] for r in rows] for k in ('measured','shadow')}
        return dict(n=len(rows),changed=sum(r['changed'] for r in rows),
                    mae={k:mean(map(abs,v)) for k,v in values.items()},
                    signed={k:mean(v) for k,v in values.items()})
    subsets = {k:[r for r in data if r['event']==k] for k in ('grip','wrist','repeat')}
    subsets.update({k:[r for r in data if r[k]] for k in ('after_failure','from_failure','back')})
    return {k:describe(v) for k,v in dict(subsets,all=data).items() if v}


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    for (_,m,h),r in zip(records,sim.play.read(ROOT/f'part-{g}.json.gz'),strict=True):
        assert m['seed']==r['seed']
        m['visible'] = r['x']['wrist'] is not None
        if h is not None:
            m['event'] = base.event(SCHEDULE[g],m['offer'])
            m['category'] = prior.category(SCHEDULE[g],m['offer'])
    return records,process_time()-begin


def compare(groups,waits,holds,traces):
    roles = tuple(groups)
    base.match(groups,traces,roles)
    result = base.contrast(groups,waits,holds,roles)
    result['events'] = {k:base.by_event(v) for k,v in groups.items()}
    return result


def divergence(factual,other):
    for r,s in zip(factual,other,strict=True):
        assert r['seed']==s['seed']
        assert all(r[f]==s[f] for f in ('warm','idle','x'))
        if r['prefix']['origin']!=s['prefix']['origin']:
            assert r['prefix']['prep'][0]['measured']==s['prefix']['prep'][0]['measured']
            return r['seed']
        assert all(r[f]==s[f] for f in ('prefix','trace','contacts','detections','lesson'))
    return None


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(base.__file__),
             *[ROOT/f'part-{g}.json.gz' for g in range(4)]}
    old = load(base.ROOT/'results.json',files)
    groups,waits = (dict(nearest=old[k]['nearest'],shadow=[]) for k in ('groups','waits'))
    metrics = {r['seed']:r for r in groups['nearest']}
    holds = [h for h in old['holds'] if h['role']=='nearest']
    cpu = 0.
    traces,data,first = {},[],[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
            factual = [r for r in sim.play.read(base.run.path(g)) if r['role']=='nearest']
            control = sim.play.read(ROOT/f'part-{g}.json.gz')
            traces.update({(r['role'],r['seed']):r for r in factual+control})
            first.append(divergence(factual,control))
            data.append(diagnose(factual,metrics))
    result = compare(groups,waits,holds,traces)
    diagnostic = summary(sum(data,[]))
    errors = diagnostic['all']['mae']
    result.update(diagnostic=diagnostic,data=data,first=first,
                  replay=errors['measured']<errors['shadow'] and all(any(r['changed'] for r in v) for v in data))
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'],result['cpu'],first,diagnostic['all'])
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
