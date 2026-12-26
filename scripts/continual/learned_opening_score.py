"""CL1217. Recover every movement lesson from earlier optical evidence."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import learned_opening as run,first_balance_score as paired
from .learned_opening import ROOT,ROLES
from .first_balance_score import original,linear,sim,panel,base,study,contacts,common,matched_compare


def replay(rows):
    ratio = None
    reports = []
    for r in rows:
        updates = []
        for t in r['trace']:
            n = t['readout']
            if not n:
                continue
            e,o = t['effect'],t['opening']
            req = e['request']
            early = n.get('early')
            if e['n'] or not o or not req or ratio is None:
                assert not early
                continue
            at = (req['time']-(t['i']+15)/30)*30
            gap = (o['ratio']-ratio)*(-1 if r['role']=='opposite' else 1)
            rate = min(req['effort'],-req['incoming']*gap/(1+ratio))
            assert bool(early)==(at>0 and rate>0),(r['seed'],ratio,t['i'],early)
            if early:
                assert abs(early['at']-at)<1.e-9 and early['prior']==ratio and abs(rate-early['rate'])<1.e-10
                updates.append(dict(i=t['i'],rate=rate))
        lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
        reports.append(dict(seed=r['seed'],prior=ratio,lesson=lesson,updates=updates))
        if lesson is not None:
            ratio = lesson
    return reports


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    archive = sim.play.read(run.prior.path(g))
    for k in ROLES:
        ref = [r for r in archive if r['role']==('startup' if k=='startup' else 'guided')]
        new = [r for r in rows if r['role']==k]
        replay(new)
        diverged = False
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
            if not diverged:
                seen = False
                for x,y in zip(r['trace'],s['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                    seen |= 'early' in (x['readout'] or {})
                    if x['issued']!=y['issued']:
                        assert seen and r['offer']>0
                        diverged = True
                        break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = run.prior.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             paired.ROOT/'results.json',*map(Path,json.loads((paired.ROOT/'results.json').read_text())['pins']),ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for k,b in [('guided','guided'),('previous_freeze','startup')]:
        groups[k],waits[k] = archive['groups'][b],archive['waits'][b]
        holds.extend(dict(r,role=k) for r in archive['holds'] if r['role']==b)
        traces.update({(k,r['seed']):dict(r,role=k) for g in range(4)
                       for r in sim.play.read(run.prior.path(g)) if r['role']==b})
    scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = contacts(rows)
        s['paired_reads'] = sum('early' in (t['readout'] or {}) for r in rows for t in r['trace'])
        if k in ROLES:
            s['memory'] = [v for g in range(4) for v in replay(rows[g*8:g*8+8])]
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    contrasts = {}
    for a in ROLES:
        v = matched_compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['common'] = {j:common(scores[a]['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                           for j in (2,3,4)}
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
