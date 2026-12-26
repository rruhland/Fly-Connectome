"""CL1177. Check deadlines before each command and score both contacts separately."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import opening_drive as run,soft_mount_score as previous,short_energy as energy
from .opening_drive import ROOT,ROLES
from .soft_mount_score import panel,STEP,sim,old,audit,base


def verify_commands(r):
    count = 0
    for t in r['trace']:
        if not (v:=t['readout']):
            continue
        req = t['effect']['request']
        remaining = (req['time']-round(60*(t['obs']['now']+.5))/60)*30 if req else 0.
        first = bool(t['opening'] and t['effect']['n']==0 and remaining>0)
        assert v.get('falling',False)==first
        if first:
            assert abs(v['h']-remaining)<1e-9 and abs(v['speed']-req['effort'])<1e-9
            count += 1
    return count


def verify(g):
    def check(r,parent):
        def reference(a,b,p):
            return panel.reference(a+b,p,18)
        with patch.object(old,'reference',reference):
            return old.check_return(r,parent)
    with patch.object(panel,'check_return',check):
        result = panel.verify(g,run,ROLES)
    rows = sim.play.read(run.path(g))
    ref = sim.play.read(run.panel.path(g))
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        before = [r for r in ref if r['role']==('wide' if k=='drive' else 'startup')]
        assert history[0]['prefix']==before[0]['prefix']
        for r,s in zip(history,before,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','warm','angle','level','mode','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
            verify_commands(r)
        a,b = history[0]['trace'],before[0]['trace']
        i = next((i for i,(x,y) in enumerate(zip(a,b)) if x['issued']!=y['issued']),None)
        if i is not None:
            assert all(x['obs']==y['obs'] and x['encoder']==y['encoder'] for x,y in zip(a[:i+1],b[:i+1]))
            assert a[i]['readout']['falling']
    return result


def impacts(rows):
    records = []
    for r in rows:
        opening = r['contacts'][0] if r['contacts'] else None
        first = next((t for t in r['trace'] if t['readout']),None)
        lead = 1000*(opening['time']-first['i']/30) if opening and first else None
        active = bool(opening and opening['speed']>.05 and opening['rise']>=.045)
        records.append(dict(energy.evaluate(r),first=active,lead=lead,
                  fall=sum(bool((t['readout'] or {}).get('falling')) for t in r['trace'])))
    valid = [r for r in records if r['lead'] is not None]
    levels = {}
    for level in run.panel.LEVEL:
        v = [r for r in records if r['level']==level and 'minimum' in r]
        levels[str(level)] = dict(n=len(v),active=sum(r['active'] for r in v),
            speed=median(r['actual'] for r in v) if v else None,
            need=median(r['minimum'] for r in v) if v else None)
    return dict(previous.opening(rows),first=sum(r['first'] for r in records),records=records,
                both=sum(r['first'] and r.get('active',False) for r in records),levels=levels,
                early=sum(r['lead']>0 for r in valid),median_lead=median(r['lead'] for r in valid))


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {ROOT/'PROTOCOL.md',Path(__file__),source,Path(run.__file__),Path(energy.__file__),
             Path(run.__file__).with_suffix('.cjs'),*map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    groups['wide'],waits['wide'] = archive['groups']['wide'],archive['waits']['wide']
    holds.extend(r for r in archive['holds'] if r['role']=='wide')
    traces = {(r['role'],r['seed']):r for module in (run,run.panel) for g in range(4)
              for r in sim.play.read(module.path(g))
              if (r['role']=='wide' if module is run.panel else r['role'] in ROLES)}
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        scores[k]['opening'] = impacts([traces[k,r['seed']] for r in v])
        assert scores[k]['opening']['first']==sum(any(r['active'][:1]) for r in v)
    contrasts = {b:audit.compare('drive',b,groups,traces,waits,scores) for b in ('wide','startup')}
    contrasts['wide']['checks']['opening'] = scores['drive']['opening']['first']>scores['wide']['opening']['first']
    d.update(statistics=scores,contrasts=contrasts,passed=all(contrasts['wide']['checks'].values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['opening']['first'],s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
