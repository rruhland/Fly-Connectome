"""CL1211. Check each early revision as of the actual receipt."""
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import rising_play as run,early_energy_score as optical,lift_lead_score as panel
from .rising_play import ROOT,ROLES
from .lift_lead_score import original,sim,base,study


def audit(r):
    detector = optical.model.Rising(optical.G,r['delay_ms']*.001)
    first = confirmed = None
    changes = 0
    for t in r['trace']:
        n,e,o = t['readout'],t['effect'],t['opening']
        now = (t['i']+15)/30
        if e['n'] and confirmed is None:
            confirmed = now
        deadline = e['request']['time'] if o and not e['n'] else None
        for p in t['obs']['samples']:
            detector.observe(now,p,deadline)
        revised = (n or {}).get('rising')
        best = detector.best
        eligible = bool(deadline and best and o['time']>now and now<best['time']<now+14/30
                        and t['started'] and not t['stopped'])
        assert bool(revised)==eligible,(r['seed'],t['i'],revised,eligible)
        if not revised:
            continue
        first = now if first is None else first
        changes += 1
        for name in ('rise','time','at'):
            assert abs(revised[name]-best[name])<1.e-10
        ratio = max(.4,min(1.05,best['rise']/max(.25,-e['request']['incoming'])))
        effort = max(-.45,min(.45,(sqrt(.32*optical.G)-ratio*best['rise'])/(1+ratio)))
        assert revised['useRate']==(r['role']!='clock')
        assert abs(revised['ratio']-ratio)<1.e-10 and abs(revised['effort']-effort)<1.e-10
        assert abs(n['h']/30+now-best['time'])<1.e-10
        assert abs(n['speed']-(effort if revised['useRate'] else o['effort']))<1.e-10
    return dict(seed=r['seed'],changes=changes,at=first,confirmed=confirmed,
                gain=None if first is None or confirmed is None else 1000*(confirmed-first))


def verify(g):
    start = process_time()
    with patch.multiple(original,run=run,ROLES=ROLES):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    archive = sim.play.read(run.prior.path(g))
    for k in ROLES:
        ref = [r for r in archive if r['role']==('startup' if k=='startup' else 'guided')]
        new = [r for r in rows if r['role']==k]
        seen = False
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
            if not seen:
                for x,y in zip(r['trace'],s['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                    if x['issued']!=y['issued']:
                        assert x['readout']['rising']
                        seen = True
                        break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = run.prior.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(panel.__file__),Path(panel.energy.__file__),Path(optical.__file__),Path(optical.model.__file__),
             optical.ROOT/'results.json',ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = original.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for k,b in [('guided','guided'),('previous_freeze','startup')]:
        groups[k],waits[k] = archive['groups'][b],archive['waits'][b]
        holds.extend(dict(r,role=k) for r in archive['holds'] if r['role']==b)
        traces.update({(k,r['seed']):dict(r,role=k) for g in range(4)
                       for r in sim.play.read(run.prior.path(g)) if r['role']==b})
    scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = panel.contacts(rows)
        if k in ROLES:
            revised = [audit(r) for (role,_),r in traces.items() if role==k]
            available = [x['gain'] for x in revised if x['gain'] is not None]
            s['timing'] = dict(records=revised,n=sum(x['changes']>0 for x in revised),
                               compared=len(available),median=median(available) if available else None)
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    contrasts = {}
    for a in ROLES:
        v = study.compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['common'] = {j:panel.common(scores[a]['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                           for j in (2,3,4)}
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
