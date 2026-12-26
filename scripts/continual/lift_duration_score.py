"""CL1223. Replay motion and check the averaged velocity objective."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import sqrt
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import lift_duration as run,response_return_score as source
from .lift_duration import ROOT,ROLES
from .response_return_score import original,linear,paired,panel,last,sim,base,study,matched_compare
from .early_energy_score import G

REF = run.prior.ROOT/'switch'
CAP = sum(abs(linear.LEVER))*.030*8*linear.STEP


def duration(prefix,origin,taps,h):
    if prefix[-1]['readout'].get('stretch'):
        taps = np.stack([np.convolve(t,[1/3]*3) for t in taps])
    return paired.combined(prefix,origin,taps,h)


def check_scope(rows):
    for r,lesson in zip(rows,last.replay(rows),strict=True):
        for t in r['trace']:
            n,e,o = t['readout'],t['effect'],t['opening']
            if not n:
                continue
            c = n.get('stretch')
            req = e['request']
            if (not req or e['cue'] or e['n']>1 or
                not e['n'] and (r['role']=='confirmed' or not o or req['time']>(t['i']+15)/30)):
                assert not c
                continue
            ratio = e['ratio'] if e['n'] else lesson['prior'] or o['ratio']
            speed = -req['incoming'] if e['n'] else o['rise']
            assert bool(c)==(ratio is not None and (sqrt(2*G*.16)-speed*ratio)/(1+ratio)>CAP)
            if c:
                assert c==dict(approach=speed,law=ratio) and 'early' not in n


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=duration,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(REF/run.path(g).name) if r['role']=='carry']
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        check_scope(history)
        seen = changed = False
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            for x,y in zip(r['trace'],s['trace'],strict=True):
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                seen |= 'stretch' in (x['readout'] or {})
                if x['issued']!=y['issued']:
                    assert seen
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = REF/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    groups['carry'],waits['carry'] = archive['groups']['carry'],archive['waits']['carry']
    holds.extend(r for r in archive['holds'] if r['role']=='carry')
    traces = {}
    for g in range(4):
        rows = sim.play.read(run.path(g))+sim.play.read(REF/run.path(g).name)
        traces.update({(r['role'],r['seed']):r for r in rows if r['role'] in groups})
    with patch.object(study.panel.run,'LEVEL',(.57,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = source.contacts(rows)
        s['phases'] = source.phases(groups[k])
        s['reads'] = sum('stretch' in (t['readout'] or {}) for r in rows for t in r['trace'])
        s['pairs'] = {str(level):[r['seed'] for r in groups[k] if r['level']==level
                                 and r['active'][1:3]==[True,True]] for level in (.57,.76)}
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    contrasts = {}
    for a in ROLES:
        v = matched_compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['checks']['weak'] = len(scores[a]['pairs']['0.57'])>len(scores[k]['pairs']['0.57'])
            c['common'] = {j:source.common(scores[a]['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                           for j in (2,3,4)}
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
