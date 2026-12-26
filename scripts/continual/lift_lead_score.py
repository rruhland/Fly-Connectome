"""CL1209. Verify both moment clocks independently and measure actual contact."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import first_write_frontier as linear,short_energy as energy
from . import lift_lead as run,frame_play_score as original
from .lift_lead import ROOT,ROLES
from .frame_play_score import panel,sim,base,study

standard = linear.linearize


def separate(prefix,origin,taps,h):
    note = prefix[-1]['readout']
    if 'speedTime' not in note:
        return standard(prefix,origin,taps,h)
    p,a = standard(prefix,origin,taps,note['angleTime'])
    q,b = standard(prefix,origin,taps,note['speedTime'])
    p[1:] = q[1:]
    a[1:] = 0.
    a[1:,:b.shape[1]] = b[1:]
    return p,a


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.object(linear,'linearize',separate)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    archive = sim.play.read(run.prior.path(g))
    for k in ROLES:
        ref = [r for r in archive if r['role']==('startup' if k=='startup' else 'guided')]
        new = [r for r in rows if r['role']==k]
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
            for t in r['trace']:
                e,n = t['effect'],t['readout']
                if not n:
                    continue
                advance = e['n']>=2 or e['n']==1 and bool(e['cue'])
                assert ('speedTime' in n)==advance
                if advance:
                    v = n['h']-min(1.,n['h']/2)
                    assert v==n['speedTime'] and n['angleTime']==(v if k=='both' else n['h'])
        seen = False
        for x,y in zip(new[0]['trace'],ref[0]['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            seen |= 'speedTime' in (x['readout'] or {})
            if x['issued']!=y['issued']:
                assert seen
                break
    return (*result[:-1],process_time()-start)


def powered(c):
    return c['speed']>.05 and c['rise']>=.045


def contacts(rows):
    out = {}
    for j in range(1,4):
        eligible = [r for r in rows if any(t['started'] for t in r['trace'])
                    and len(r['contacts'])>=j and all(map(powered,r['contacts'][1:j]))]
        opportunities = [r for r in eligible if len(r['contacts'])>j]
        detail = {}
        for r in opportunities:
            a,b = r['contacts'][j-1:j+1]
            e = energy.evaluate(dict(r,contacts=[a,b]))
            cues = [t for t in r['trace'] if t['readout'] and t['obs']['now']<b['time'] and
                    t['effect']['n']+int(bool(t['effect']['cue']))==j and
                    (j!=1 or t['effect']['n']==1)]
            def at(t):
                left = b['time']-t['obs']['now']
                note = t['readout']
                return dict(lead=1000*left,error=1000*(note['h']/30-left),
                            velocity=1000*(note.get('speedTime',note['h'])/30-left))
            detail[r['seed']] = dict(e,dt=1000*(b['time']-a['time']),
                                    first=at(cues[0]) if cues else None,last=at(cues[-1]) if cues else None)
        out[j+1] = dict(eligible=len(eligible),contacts=len(opportunities),
                        active=sum(x['active'] for x in detail.values()),detail=detail)
    return out


def common(rows,other):
    seeds = sorted(rows.keys()&other.keys())
    def summarize(v):
        def field(key):
            return median(v[j][key] for j in seeds) if seeds else None
        return dict(active=sum(v[j]['active'] for j in seeds),
                    **{k:field(k) for k in ('actual','minimum','rise','dt')})
    return dict(seeds=seeds,trial=summarize(rows),other=summarize(other))


def main():
    start = process_time()
    src = run.prior.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(linear.__file__),Path(energy.__file__),ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),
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
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    contrasts = {}
    for a in ROLES:
        v = study.compare(a,groups,waits,traces,scores)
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
