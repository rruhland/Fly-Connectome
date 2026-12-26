"""Recompute the public velocity correction and score the complete histories."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import launch_play as run,launch_update as diagnostic,opening_drive_score as opening
from .launch_play import ROOT,ROLES
from .soft_mount_score import panel,STEP,sim,old,audit,base


def revisions(r):
    opening.verify_commands(r)
    cue = diagnostic.observe(r['trace'])
    updated = 0
    for t in r['trace']:
        v = t['readout']
        if not v:
            continue
        req = t['effect']['request']
        now = t['obs']['now']+.5
        changed = cue and t['i']>=cue['i'] and not t['effect']['n'] and req['time']<=now+1.e-9
        assert bool(changed)==bool(v.get('revision'))
        if changed:
            a = v['revision']
            assert a['include']==(r['role']!='clock')
            assert abs(a['at']-.5-cue['i']/30)<1.e-9
            assert abs(a['v']-cue['v']['tool'])<1.e-9
            key = 'tool' if a['include'] else 'updated'
            assert abs(a['time']-.5-cue['forecast'][key])<1.e-9
            h = 30*(a['time']-now)
            if not 0<h<14:
                h = 30*(t['opening']['time']-now)
            assert abs(v['h']-h)<1.e-8
            updated += 1
    return updated


def replay(g,study,roles,check):
    # Controls can diverge on the very first drop, including at identical setup.
    raw = sim.play.read
    rows = raw(study.path(g))
    records,writes,signals,checks = [],{},{},{}
    for k in roles:
        selected = [r for r in rows if r['role']==k]
        assert len(selected)==9
        def subset(path):
            return selected if path==study.path(g) else raw(path)
        with patch.object(panel,'check_return',check),patch.object(sim.play,'read',subset):
            a,b,c,d,_ = panel.verify(g,study,(k,))
        records.extend(a)
        writes.update(b)
        signals.update(c)
        checks.update(d)
    return records,writes,signals,checks


def verify(g):
    start = process_time()
    def check(r,parent):
        with patch.object(old,'reference',lambda a,b,p:panel.reference(a+b,p,18)):
            return old.check_return(r,parent)
    result = replay(g,run,ROLES,check)
    raw = sim.play.read(run.path(g))
    before = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='drive']
    for k in ROLES:
        history = [r for r in raw if r['role']==k]
        assert history[0]['prefix']==before[0]['prefix']
        for r,s in zip(history,before,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','warm','angle','level','mode','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
            revisions(r)
        if k!='startup':
            for x,y in zip(history[0]['trace'],before[0]['trace'],strict=True):
                assert x['encoder']==y['encoder'] and x['obs']==y['obs']
                if x['issued']!=y['issued']:
                    assert x['readout']['revision']
                    break
    return (*result,process_time()-start)


def score(study,roles,verify_group,files,reference,controls,candidate):
    start = process_time()
    root = study.ROOT
    source = reference.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files.update([root/'PROTOCOL.md',Path(__file__),source,Path(study.__file__),
                  Path(study.__file__).with_suffix('.cjs'),*map(Path,archive['pins']),
                  *[study.path(g) for g in range(4)]])
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify_group,range(4)),roles)
    for k in controls:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(r for r in archive['holds'] if r['role'] in controls)
    traces = {(r['role'],r['seed']):r for module,keys in ((study,roles),(reference,controls))
              for g in range(4) for r in sim.play.read(module.path(g)) if r['role'] in keys}
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['opening'] = opening.impacts(rows)
        scores[k]['switches'] = panel.detail([r for r in rows if r['offer'] in (3,6)])
        assert scores[k]['opening']['first']==sum(any(r['active'][:1]) for r in v)
    contrasts = {}
    for b in groups:
        if b==candidate:
            continue
        c = audit.compare(candidate,b,groups,traces,waits,scores)
        c['lost_first'] = [s['seed'] for r,s in zip(groups[candidate],groups[b],strict=True)
                           if any(s['active'][:1]) and not any(r['active'][:1])]
        a = scores[candidate]['all']
        c['checks'].update(first=not c['lost_first'],seconds=a['second']>scores[b]['all']['second'],
                           all_started=not a['misses'])
        contrasts[b] = c
    d.update(statistics=scores,contrasts=contrasts,
             passed={k:all(c['checks'].values()) for k,c in contrasts.items()})
    base.save(root,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['opening']['first'],s['opening']['both'],s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    source = diagnostic.ROOT/'results.json'
    score(run,ROLES,verify,{source,*map(Path,json.loads(source.read_text())['pins'])},
          run.panel,('drive','wide'),'launch')
