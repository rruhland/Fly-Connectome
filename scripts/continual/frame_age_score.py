"""CL1178. Matched camera latency sensitivity, separate from contact learning."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import frame_age as run,opening_drive_score as opening
from .frame_age import ROOT,ROLES
from .soft_mount_score import panel,STEP,sim,old,audit,base


def verify(g):
    start = process_time()
    def check(r,parent):
        with patch.object(old,'reference',lambda a,b,p:panel.reference(a+b,p,18)):
            return old.check_return(r,parent)
    raw = sim.play.read
    rows = raw(run.path(g))
    records,writes,signals,checks = [],{},{},{}
    for k,module in [('drive',opening.run),('wide',run.panel)]:
        before = [r for r in raw(module.path(g)) if r['role']==k]
        selected = [r for r in rows if r['role']==k]
        def subset(path):
            return selected if path==run.path(g) else raw(path)
        with patch.object(panel,'check_return',check),patch.object(sim.play,'read',subset):
            a,b,c,d,_ = panel.verify(g,run,(k,))
        records.extend(a)
        writes.update(b)
        signals.update(c)
        checks.update(d)
        for r,s in zip(selected,before,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','warm','angle','level','mode','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
            if k=='drive':
                opening.verify_commands(r)
            else:
                assert not any((t['readout'] or {}).get('falling') for t in r['trace'])
            for x,y in zip(r['detections'],s['detections']):
                assert all(x['gate'][f]==y['gate'][f] for f in ('stamp','read'))
        assert selected[0]['prefix']==rows[0]['prefix']
    return records,writes,signals,checks,process_time()-start


def timing(rows):
    results = []
    for r in rows:
        first = next((t for t in r['trace'] if t['readout']),None)
        if first and r['contacts']:
            at = first['obs']['now']
            t = first['effect']['request']['time']-.5
            hit = r['contacts'][0]
            results.append(dict(seed=r['seed'],lead=1000*(hit['time']-at),expected=1000*(t-at),
                                error=1000*(t-hit['time']),speed=1000*hit['speed']))
    return dict(n=len(results),rows=results,bias=median(v['error'] for v in results),
                lead=median(v['lead'] for v in results),over70=sum(v['lead']>=70 for v in results))


def main():
    start = process_time()
    source = opening.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {ROOT/'PROTOCOL.md',Path(__file__),source,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for k,module in [('drive',opening.run),('wide',run.panel)]:
        name = 'original_'+k
        for items,key in [(groups,'groups'),(waits,'waits')]:
            items[name] = [dict(r,role=name) for r in archive[key][k]]
        holds.extend(dict(h,role=name) for h in archive['holds'] if h['role']==k)
        for g in range(4):
            for r in sim.play.read(module.path(g)):
                if r['role']==k:
                    traces[name,r['seed']] = r
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        a,b = opening.impacts(rows),timing(rows)
        assert abs(a['median_lead']-b['lead'])<1e-8
        scores[k].update(opening=a,timing=b)
    contrasts = {}
    for k in ROLES:
        b = 'original_'+k
        c = audit.compare(k,b,groups,traces,waits,scores)
        c['checks']['lead'] = scores[k]['timing']['lead']>scores[b]['timing']['lead']
        if k=='drive':
            c['checks']['opening'] = scores[k]['opening']['first']>scores[b]['opening']['first']
        contrasts[k] = c
    d.update(statistics=scores,contrasts=contrasts,passed={k:all(v['checks'].values()) for k,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['timing']['lead'],s['opening']['first'],s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
