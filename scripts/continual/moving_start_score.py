"""CL1216. Rebuild surface corrections and contrast powered play."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

import numpy as np
from . import moving_start as run, first_balance_score as paired
from .moving_start import ROOT,ROLES
from .first_balance_score import original,linear,sim,panel,base,study,contacts,common,matched_compare

G = -json.loads((ROOT.parent/'cl666_motion_frame/results.json').read_text())['symmetric'][0][3]


def evidence(r):
    positions = {}
    entries = []
    for t in r['trace']:
        now = (t['i']+15)/30
        e,n,o = t['effect'],t['readout'],t['opening']
        if not t['started'] or t['stopped']:
            assert n is None
            continue
        j = t['i']+15
        positions[j] = float(np.dot(t['encoder'],linear.LEVER))
        req = e['request']
        rev = (n or {}).get('revision')
        if n:
            ahead = (req['time']-now)*30 if req else 0
            early = bool(o and e['n']==0 and ahead>0)
            assert ('early' in n)==early
            if early:
                assert abs(n['early']['at']-ahead)<1.e-9 and n['early']['rate']==req['effort']
        if e['n'] or not o or not req or o['time']<=now:
            assert not rev
            continue
        i = int(req['time']*30+.5)
        seen = r['role']!='requested' and i+1 in positions and i-1 in positions
        speed = .015*(positions[i+1]-positions[i-1]) if seen else req['effort']
        updated = o['time']+2*(1+o['ratio'])*speed/G
        assert bool(rev)==(now<updated<now+14/30)
        if rev:
            assert rev['seen']==seen and rev['center']==2*i
            np.testing.assert_allclose([rev['speed'],rev['time'],now+n['h']/30],[speed,updated,updated],rtol=0,atol=1e-9)
            entries.append(dict(at=now,seen=seen,speed=speed,base=o['time'],time=updated))
    truth = r['contacts'][1]['time']+.5 if len(r['contacts'])>1 else None
    return dict(seed=r['seed'],entries=entries,truth=truth)


def summarize(rows):
    result = dict(records=rows)
    for key,seen in [('early',False),('feedback',True)]:
        pairs = [(v,r['truth']) for r in rows if r['truth'] is not None
                 if (v:=next((x for x in r['entries'] if x['seen']==seen),None))]
        result[key] = dict(n=len(pairs),**{k:mean(1000*abs(x[k]-y) for x,y in pairs)
                                          for k in ('base','time') if pairs})
    return result


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(paired.run.path(g)) if r['role']=='lift']
    for k in ROLES:
        new = [r for r in rows if r['role']==k]
        diverged = False
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
            if not diverged and k!='startup':
                for x,y in zip(r['trace'],s['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                    if x['issued']!=y['issued']:
                        assert 'revision' in x['readout']
                        diverged = True
                        break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = paired.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for k,module in [('guided',run.prior),('lift',paired.run)]:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
        holds.extend(r for r in archive['holds'] if r['role']==k)
        traces.update({(k,r['seed']):r for g in range(4)
                       for r in sim.play.read(module.path(g)) if r['role']==k})
    scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = contacts(rows)
        if k in ROLES:
            s['revisions'] = summarize([evidence(r) for (role,_),r in traces.items() if role==k])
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
