"""CL1016. Reissue each branch, verify memory and compare by parent observation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import after_wait as run, quiet_flight_score as prior
from .after_wait import ROOT, ROLES, play, job, trial, sim, branch
from .recalled_lesson_score import base, score, full, paired, replay, audit, load


def forecast(history,r,lesson,model):
    items = history.copy()
    last = items[-1]
    if r['role']=='measured':
        items[-1] = dict(last,lesson=lesson)
    if r['role']=='predicted':
        items[-1] = dict(last,lesson=dict(adjusted=last['estimate']+sum(last['prefix']['origin'])))
    return base.forecast(items,dict(role='nearest',x=dict(wrist=r['x'])),model)


def verify(slot):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    model = json.loads(play.pivot.SOURCE.read_text())['model']
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    archive = json.loads((prior.ROOT/'results.json').read_text())
    labels = {a['seed']:a['lesson'] for v in archive['data'].values() for s in v for a in s['labels']}
    records = []
    rows = iter(sim.play.read(run.path(slot)))
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(play.SCRIPT) as engine, ExitStack() as stack):
        plants = {mech:stack.enter_context(subprocess.Popen(['node',str(score.audit.PLANT),mech],
                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)) for mech in ('alternate','original')}
        for g,history,item,k in run.offers(slot):
            key,level,angle,j = item[0]
            parent = history[-1]['seed']
            actuator = plants['alternate' if job.run.alternate(g) else 'original']
            past = [dict(issued=t['issued'],measured=t['measured']) for v in history for t in branch.chain(v)]
            previous = {}
            for role in ROLES:
                r = next(rows)
                assert (r['level'],r['angle'],r['offer'],r['role'],r['parent'],r['scenario'])==(level,angle,j,role,parent,k)
                assert all(r[a]==b for a,b in key.items())
                cue = forecast(history,r,labels[parent],model)
                assert r['cue']==dict(cue,estimate=r['estimate']) and abs(cue['estimate']-r['estimate'])<1e-10
                score.timing.timing(r,cost)
                with run.resume(engine,g,item,history,run.memory(history,role)) as (initial,act,worlds):
                    assert all(r[a]==b for a,b in initial.items())
                    assert not r['warm'] and all(t['issued']==past[-1]['issued'] for t in r['idle'])
                    if previous:
                        assert r['x']==ref['x'] and r['idle']==ref['idle']
                    else:
                        ref = r
                    origin = r['prefix']['origin']
                    if tuple(origin) in previous:
                        other = previous[tuple(origin)]
                        assert all(r[f]==other[f] for f in ('prefix','trace','contacts','detections'))
                    previous[tuple(origin)] = r
                    recovery = replay.prior.check_return(r,dict(trace=r['idle']))
                    view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                    def tick(header,sample):
                        return audit.relative(act(None,sample),origin)
                    audit.audit.verify(view,tick)
                    w, = worlds
                    assert w.times[-1]==2.
                    recovery['blade'] = replay.prior.blade(w)
                commands = past+r['idle']+r['prefix']['prep']
                hold = score.audit.hold.audit(dict(r,prefix=dict(prep=commands)),actuator)
                info = dict(seed=r['seed'],cue=r['cue'],estimate=r['estimate'],parent=parent,scenario=k,
                            recovery=recovery,role=role)
                if level is None:
                    m = dict(info,offer=j,allowed=any(t['obs']['allowed'] or t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']))
                else:
                    m = score.audit.full.measure(view,info,g)
                records.append((m,hold))
    assert all(p.returncode==0 for p in plants.values()) and next(rows,None) is None
    return records,process_time()-begin


def compare(a,b,wa,wb,traces):
    gains,losses,credit = [],[],Counter()
    windows = [[],[]]
    for r,s in zip(a,b,strict=True):
        assert r['seed']==s['seed'] and r['parent']==s['parent']
        delta = full.counts(r)['pair']-full.counts(s)['pair']
        if delta:
            (gains if delta>0 else losses).append(r['seed'])
        credit[r['parent']] += delta
        blocks = [paired.extract(traces[t['role'],t['seed']]) for t in (r,s)]
        n = min(map(len,blocks))
        if n:
            assert n>=5
            for dst,block in zip(windows,blocks,strict=True):
                dst.append(paired.measure(block[:n],'measured'))
    x,y = map(paired.totals,windows)
    assert x['seconds']==y['seconds']
    misses = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
    hits = [full.counts(r)['active']-full.counts(s)['active'] for r,s in zip(a,b,strict=True)]
    checks = dict(pairs=sum(credit.values())>=2,omit=sum(credit.values())>max(credit.values()),
                  fourth=full.summary(a)['triple']>=full.summary(b)['triple'],hits=sum(hits)>max(hits),
                  motion=all(x[f]<=1.1*y[f] for f in ('turns','fast','jerk')),
                  permission=not misses and all(r['write'] is None or r['write']>=0 for r in a+b)
                  and not any(t['allowed'] or t['wrote'] for t in wa+wb))
    return dict(checks=checks,gains=gains,losses=losses,net=sum(credit.values()),omit=sum(credit.values())-max(credit.values()),
                hits=sum(hits),omit_hit=sum(hits)-max(hits),motion=[x,y],new_misses=misses)


def choose(groups):
    def select(a,b):
        assert a['seed']==b['seed']
        return a if b['cue']['method']!='flight' else b
    return dict(groups,novel=[select(a,b) for a,b in zip(groups['measured'],groups['skip'],strict=True)])


def grade(groups,waits,traces):
    groups,waits = choose(groups),choose(waits)
    scores = {}
    for k,v in groups.items():
        scores[k] = dict(all=full.summary(v),same=full.summary(v[::2]),changed=full.summary(v[1::2]),
                         tilt=mean(abs(r['recovery']['blade']['tilt']) for r in v),
                         uses=sum(r['cue']['source']==r['offer']-1 for r in v),
                         flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']],
                         held=[r['seed'] for r in waits[k] if r['allowed'] or r['wrote']])
    changes = {k:{u:compare(groups[k],groups[u],waits[k],waits[u],traces) for u in ('skip','predicted')}
               for k in ('measured','novel')}
    return dict(scores=scores,changes=changes)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(s) for s in range(4)],
             *[Path(m.__file__) for m in (run,branch,prior,base,replay,audit)]}
    for parent in (branch,prior):
        old = load(parent.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    with ProcessPoolExecutor(4) as pool:
        for records,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            for m,h in records:
                (waits if m['scenario']==2 else groups)[m['role']].append(m)
                holds.append(h)
    traces = {(r['role'],r['seed']):r for s in range(4) for r in sim.play.read(run.path(s))}
    assert len(traces)==117 and len({r['parent'] for r in waits['skip']})==13
    result = grade(groups,waits,traces)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    for k,v in result['scores'].items():
        print(k,v['uses'],v['flags'],v['held'],[(v[s]['pair'],v[s]['triple'],v[s]['all_active'],v[s]['misses'])
                                                for s in ('all','same','changed')])
    for k,v in result['changes'].items():
        print(k,[(u,t['checks'],t['gains'],t['losses']) for u,t in v.items()])
    print(result['cpu'])


if __name__=='__main__':
    main()
