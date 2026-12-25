"""CL988. Reconstruct a frozen observed correction and a recursive visual relay."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import one_lesson as run, cross_view_score as base
from .one_lesson import ROOT,ROLES,play,motor,sim,trial,target,PRIOR,job
from .flight_lessons_score import load
from .cross_view_score import score,full,roll,check,paired

OLD = play.ROOT/'results.json'


def predict(rows,edges,fallback,k):
    usable = [i for i,r in enumerate(rows) if r['label'] is not None]
    default = dict(source=None,method='fixed',estimate=fallback)
    if not usable:
        return default
    start = usable[-1] if k=='replace' else usable[0]
    label = rows[start]['label']
    if k=='relay':
        for eye in ('side','wrist'):
            for i in range(len(rows)-1,start-1,-1):
                prev = rows[i]['cue']
                if i!=start and prev['method']=='fixed':
                    continue
                if edges[i][eye] is not None:
                    value = label if i==start else prev['estimate']
                    return dict(source=i,method=eye,estimate=value+edges[i][eye])
    for eye,other in (('side','wrist'),('wrist','side')):
        if edges[start][eye] is not None:
            return dict(source=start,method=eye,estimate=label+edges[start][eye])
        for i in range(len(rows)-1,start,-1):
            prev = rows[i]['cue']
            if prev['method']==other and edges[i][eye] is not None:
                assert prev['source']==start
                return dict(source=i,method='bridge_'+eye,estimate=prev['estimate']+edges[i][eye])
    return default


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    old = json.loads(OLD.read_text())
    metrics = {(r['seed'],k):r for src in ('groups','waits') for k,v in old[src].items() for r in v}
    rows = iter(sim.play.read(run.path(g)))
    refs = iter(sim.play.read(play.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    prior = json.loads(trial.prior.STATE.read_text())
    slope = json.loads(PRIOR.read_text())['slope']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    data = []
    history = {k:[] for k in ROLES}
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:motor.policy(engine,g,'retain')),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist,offset in play.offers(g):
            cache = {}
            for u in play.ROLES:
                r = next(refs)
                assert r['role']==u and r['seed']==key['seed']
                cache.setdefault(target(r['estimate']),(u,r,metrics[r['seed'],u]))
                if u=='fixed':
                    edges,fallback = r['edges'],r['estimate']
                if u=='chain':
                    ref = r
            with play.view(g,key,place,wrist,offset):
                for k in ROLES:
                    entry = next(rows)
                    assert entry['role']==k and entry['seed']==key['seed']
                    cue = predict(history[k],edges,fallback,k)
                    assert cue==entry['cue']
                    tag = target(cue['estimate'])
                    if tag not in cache:
                        r = entry['new']
                        assert r['seed']==key['seed'] and r['role']==k
                        case = key,level,angle,j,cue['estimate']
                        score.timing.timing(r,cost)
                        metric,_ = score.evaluate(r,case,k,engine,actuator,g)
                        score.posterior(r,'broad',prior,True)
                        roll.verify_roll(dict(r,role='retain'))
                        cache[tag] = (k,r,metric)
                    else:
                        assert entry['new'] is None
                    source,r,metric = cache[tag]
                    assert entry['source']==source
                    assert r['prefix']['origin']==[0.,*([tag*360/4096]*3),0.]
                    virtual = dict(r,estimate=None,lesson=entry['lesson'],prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
                    lesson = check.check_lesson(virtual,slope)
                    value = lesson['adjusted']
                    if value is not None:
                        value -= sum(r['prefix']['prep'][-1]['issued'])
                    history[k].append(dict(label=value,cue=cue))
                    # Preserve only fields needed for comparison. The parent role and
                    # its movement windows need not match the current comparator.
                    fields = ('seed','allowed','wrote') if level is None else (
                        'seed','offer','group','level','sign','flex','angle','realized','active','gate','write',
                        'triple','longest','contacts','end')
                    m = {f:metric[f] for f in fields}
                    m.update(cue=cue,source=source,changed=tag!=target(ref['estimate']),label=value)
                    a,b = paired.extract(ref),paired.extract(r)
                    n = min(len(a),len(b))
                    if n:
                        m['windows'] = {z:paired.measure(v[:n],'measured') for z,v in [('chain',a),('control',b)]}
                    data.append((k,m,None if level is None else {}))
    assert next(rows,None) is None and next(refs,None) is None and actuator.returncode==0
    return data,process_time()-start


def grade(groups,waits):
    def subset(indices):
        rows = {k:[r for r in v if r['offer'] in indices] for k,v in groups.items()}
        common = full.strongest([r for v in rows.values() for r in v])
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                         changed=sum(r.get('changed',False) for r in v)) for k,v in rows.items()}
        return dict(scores=scores,changes={k:full.compare(rows['chain'],rows[k],common) for k in ROLES})
    parts = {k:subset(ii) for k,ii in dict(all=range(11),update=[3,4,8,10],restore=[5,9],bridge=[2,7]).items()}
    windows = {k:{p:paired.totals([r['windows'][p] for r in groups[k] if 'windows' in r])
                  for p in ('chain','control')} for k in ROLES}
    misses = {k:[r['seed'] for r,s in zip(groups['chain'],groups[k],strict=True)
                 if r['gate'] is None and s['gate'] is not None] for k in ROLES}
    def beats(part,k):
        effect = parts[part]['changes'][k]
        return effect['pair']['net']>=2 and effect['active']['drop_best']>0
    checks = dict(once=beats('update','once'),relay=beats('update','relay'),retention=beats('restore','replace'),
                  release=not any(misses.values()) and not any(r['allowed'] or r['wrote'] for v in waits.values() for r in v)
                  and not any(r['write'] is not None and r['write']<0 for v in groups.values() for r in v))
    sources = {k:dict(Counter(r['source'] for r in groups[k]+waits[k])) for k in ROLES}
    return dict(parts=parts,checks=checks,windows=windows,new_misses=misses,sources=sources)


def main():
    start = process_time()
    files = {Path(__file__),Path(run.__file__),Path(base.__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)]}
    old = load(OLD,files)
    groups,waits,_,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==36 for v in groups.values()) and all(len(v)==8 for v in waits.values())
    groups['chain'] = old['groups']['chain']
    waits['chain'] = old['waits']['chain']
    result = grade(groups,waits)
    result.update(groups=groups,waits=waits,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'],result['sources'])
    for k,v in result['parts'].items():
        print(k,[(r['pair'],r['triple'],r['all_active'],round(r['tilt'],2)) for r in v['scores'].values()])


if __name__=='__main__':
    main()
