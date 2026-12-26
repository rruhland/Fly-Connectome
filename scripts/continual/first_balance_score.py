"""CL1214. Independent check of the paired descent and rebound constraints."""
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import median
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import first_balance as run, lift_lead_score as helper
from .first_balance import ROOT,ROLES
from .lift_lead_score import original,linear,sim,panel,base,study,contacts,common

standard = linear.linearize
check_standard = linear.verify


def combined(prefix,origin,taps,h):
    note = prefix[-1]['readout']
    p,a = standard(prefix,origin,taps,h)
    if 'early' not in note:
        return p,a
    q,b = standard(prefix,origin,taps,note['early']['at'])
    first = np.zeros_like(a[1:])
    first[:,:b.shape[1]] = b[1:]
    return np.r_[p,q[1:]],np.vstack((a,first))


def check(note,model):
    if 'early' not in note:
        return check_standard(note,model)
    p,a = model
    scale = np.array([1]+[.001]*8)
    np.testing.assert_allclose(p*scale,note['pending'],atol=1e-8,rtol=0)
    x = a.T*scale/linear.STEP
    target = np.array([note['aim']]+[note['demand']]*4+[note['early']['rate']]*4)
    gram = x.T@x+np.diag([.35**2]+[.016**2*4]*8)
    answer = x[:3]@np.linalg.solve(gram,target-p*scale)
    np.testing.assert_allclose(answer,note['change'],atol=1e-8,rtol=0)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=combined,verify=check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    archive = sim.play.read(run.prior.path(g))
    for k in ROLES:
        ref = [r for r in archive if r['role']==('startup' if k=='startup' else 'guided')]
        new = [r for r in rows if r['role']==k]
        diverged = False
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
            for t in r['trace']:
                e,n = t['effect'],t['readout']
                if not n:
                    continue
                req = e['request']
                ahead = (req['time']-(t['i']+15)/30)*30 if req else 0.
                early = bool(t['opening'] and not e['n'] and ahead>0)
                assert ('early' in n)==early
                if early:
                    assert abs(n['early']['at']-ahead)<1e-9
                    assert n['early']['rate']==(req['effort'] if k=='lift' else 0.)
            if not diverged:
                for x,y in zip(r['trace'],s['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                    if x['issued']!=y['issued']:
                        assert 'early' in x['readout']
                        diverged = True
                        break
    return (*result[:-1],process_time()-start)


def matched_compare(a,groups,waits,traces,scores):
    # CL975 medians are undefined when a short matched window contains no
    # active motion. Preserve exposure for rates, use matched defined pairs
    # for both medians and retain a list of every excluded window.
    matched = study.prior.audit.matched
    paired = matched.base.paired
    contrast,totals = matched.contrast,paired.totals
    def compare(x,y,groups,traces,waits):
        blocks = []
        def gather(rows):
            blocks.append(rows)
            return totals([dict(r,jerk=r['jerk'] or 0.,speed=r['speed'] or 0.) for r in rows])
        with patch.object(paired,'totals',gather):
            c = contrast(x,y,groups,traces,waits)
        valid = [all(r[k] is not None for r in pair for k in ('jerk','speed'))
                 for pair in zip(*blocks,strict=True)]
        seeds = [r['seed'] for r in groups[x]
                 if all(paired.extract(traces[k,r['seed']]) for k in (x,y))]
        c['missing_motion'] = [seed for seed,ok in zip(seeds,valid,strict=True) if not ok]
        for k,rows in zip((x,y),blocks,strict=True):
            for field in ('jerk','speed'):
                c['motion'][k][field] = median(r[field] for r,ok in zip(rows,valid) if ok)
        return c
    with patch.object(matched,'contrast',compare):
        return study.compare(a,groups,waits,traces,scores)


def main():
    start = process_time()
    src = run.prior.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(linear.__file__),Path(helper.__file__),Path(helper.energy.__file__),ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),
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
