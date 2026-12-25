"""CL1011. Verify one-label interventions and group by the source attempt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
from time import process_time
from unittest.mock import patch

from . import recalled_lesson as run, camera_carry_score as base
from .recalled_lesson import ROOT,source,job,trial,sim,play
from .camera_carry_score import score,full,paired,load,replay
from .session_play_score import audit

ROLES = ('nearest','removed')


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(play.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (history,factual,item),r in zip(run.queries(g),sim.play.read(run.path(g)),strict=True):
            key,level,angle,j = item[0]
            assert (r['level'],r['angle'],r['offer'],r['role'])==(level,angle,j,'removed')
            assert all(r[k]==v for k,v in key.items())
            i = factual['cue']['source']
            a = history[i]
            delta = a['estimate']-a['lesson']['adjusted']+sum(a['prefix']['origin'])
            estimate = r['estimate']
            assert abs(estimate-factual['estimate']-delta)<1e-10
            score.timing.timing(r,cost)
            with run.branch(engine,g,item,history,factual,estimate) as (initial,act,worlds):
                assert all(r[k]==v for k,v in initial.items())
                origin = r['prefix']['origin']
                recovery = replay.prior.check_return(r,dict(trace=r['idle']))
                changed = origin!=factual['prefix']['origin']
                if not changed:
                    assert all(r[f]==factual[f] for f in ('prefix','trace','contacts','detections'))
                view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                def tick(header,sample):
                    return audit.relative(act(None,sample),origin)
                audit.audit.verify(view,tick)
                w, = worlds
                assert w.times[-1]==2.
                recovery['blade'] = replay.prior.blade(w)
            info = dict(seed=key['seed'],estimate=estimate,recovery=recovery,source=a['seed'],changed=changed)
            m = score.audit.full.measure(view,info,g)
            # Old stop flags refer to earlier trials. Replay their commands and encoders only.
            commands = [dict(issued=t['issued'],measured=t['measured']) for v in history for t in run.chain(v)]
            commands.extend(r['idle']+r['prefix']['prep'])
            h = score.audit.hold.audit(dict(r,prefix=dict(prep=commands)),actuator)
            records.append((m,h))
    assert actuator.returncode==0
    return records,process_time()-begin


def evaluate(a,b):
    changes = full.compare(a,b,full.strongest(a+b))
    credit = Counter()
    for u,v in zip(a,b,strict=True):
        credit[v['source']] += full.counts(u)['pair']-full.counts(v)['pair']
    scores = {k:full.summary(v) for k,v in zip(ROLES,(a,b),strict=True)}
    motion = {k:paired.totals([r['windows']['removed']['measured'] for r in v if 'removed' in r['windows']])
              for k,v in zip(ROLES,(a,b),strict=True)}
    x,y = motion.values()
    assert x['seconds']==y['seconds']
    misses = [u['seed'] for u,v in zip(a,b,strict=True) if u['gate'] is None and v['gate'] is not None]
    omit = sum(credit.values())-max(credit.values())
    checks = dict(pairs=changes['pair']['net']>=2,omit=changes['pair']['drop_best_group']>0 and omit>0,
                  fourth=changes['triple']['net']>=0,hits=changes['active']['drop_best']>0,
                  motion=all(x[f]<=1.1*y[f] for f in ('turns','fast','jerk')),
                  permission=not misses and all(r['write'] is None or r['write']>=0 for r in a+b))
    return dict(scores=scores,changes=changes,checks=checks,reused=len(a)-len(credit),omit=omit,
                credit={str(k):v for k,v in credit.items()},motion=motion,new_misses=misses,
                changed=sum(r['changed'] for r in b))


def grade(groups,holds):
    out = {}
    for name,select in [('all',lambda r:True),('failure',lambda r:r['failed']),('success',lambda r:not r['failed'])]:
        rows = [i for i,r in enumerate(groups['removed']) if select(r)]
        out[name] = evaluate(*[[groups[k][i] for i in rows] for k in ROLES])
    out['flags'] = {k:[r['seed'] for r in v if r['recovery']['blade']['flag']] for k,v in groups.items()}
    out['settle'] = score.audit.comparison.paired_holds(holds,groups)
    return out


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(base.__file__),
             *[run.path(g) for g in range(4)],*[source.path(g) for g in range(4)]}
    old = load(source.ROOT/'results.json',files)
    factual = {r['seed']:r for r in old['groups']['nearest']}
    groups = {k:[] for k in ROLES}
    holds,traces,cpu = [],{},0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for m,h in records:
                m['failed'] = not full.counts(factual[m['source']])['pair']
                groups['nearest'].append(factual[m['seed']])
                groups['removed'].append(m)
                holds.append(h)
            for p in (source.path(g),run.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ROLES})
    assert len(groups['nearest'])==32 and sum(r['failed'] for r in groups['removed'])==10
    selected = {r['seed'] for r in groups['nearest']}
    holds.extend(h for h in old['holds'] if h['role']=='nearest' and h['seed'] in selected)
    base.match(groups,traces,ROLES)
    result = grade(groups,holds)
    base.save(ROOT,files,result,groups,{},holds,cpu+process_time()-begin)
    print(result['flags'],result['cpu'])
    for key in ('all','failure','success'):
        v = result[key]
        print(key,v['checks'],v['changed'],v['reused'],v['omit'],v['changes']['pair'])
        print([(k,r['pair'],r['triple'],r['all_active'],r['misses']) for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
