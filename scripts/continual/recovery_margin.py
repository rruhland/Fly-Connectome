"""CL788. Evaluator-only velocity margin as each new request arrives."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import (retrospective as fresh, opening_information as info,
               contact_authority as capacity, exposure_score)

ROOT=Path('artifacts/cl788_recovery_margin')
sim=info.sim
room=capacity.room
CLOCKS=('next','request','revision')


def sources():
    for i in range(4):
        path=fresh.path('plain',i)
        assert sha256(path.read_bytes()).hexdigest()==json.loads((fresh.ROOT/'results.json').read_text())['hashes'][str(path)]
        for r in sim.play.read(path):
            if r['offer'] is not None:
                yield 'plain',r,r['level']
        path=info.ROOT/f'part-{i}.json.gz'
        assert sha256(path.read_bytes()).hexdigest()==json.loads((info.ROOT/'results.json').read_text())['hashes'][str(path)]
        for r,(_,_,donor,k,_) in zip(sim.play.read(path),info.cases(i),strict=True):
            if k=='time':
                yield 'teacher',donor,.70
            if k in ('aim','response','public'):
                yield k,r,.70


def world(row,level,engine):
    rig=sim.motor.prior.rig_for(row['mode'],row['flex'])[0]
    w=fresh.law(level)(rig,row['seed'],'drop')
    if row['swap']:
        w.flex.omega*=1.27
    header=dict(swap=row['swap'],sign=row['sign'],repeat=True)
    for i,t in enumerate(row['trace']):
        out=engine(header if i==0 else None,t['issued'])
        assert t['measured']==out['measured']
        w.advance(t['i'],out['steps'])
    assert w.hits==row['contacts'] and w.end==row['end']
    return w


def inspect(r,w,m):
    event=w.hits[m]
    t=event['time']
    n=w.frames[w.times.index(t)].rotation[:,2]
    low=max(.0500001,capacity.needed(event,n,w.elasticity,.045))
    start=int(np.ceil(w.hits[m-1]['time']*30-1e-8))+15
    stop=next((j for j,x in enumerate(r['trace']) if x['stopped']),len(r['trace']))
    end=min(stop,int(np.ceil(t*30-1e-8))+15)
    u=np.array([x['issued'][1:4] for x in r['trace']])
    du=np.diff(u,axis=0,prepend=0.)
    if stop<len(u):
        assert not du[stop:].any()
    def clock(name):
        if name=='next':
            return start if start<end else None
        for j in range(start,end):
            x=r['trace'][j]
            e=x['effect']
            cue=e['n']==m-1 and e['cue'] is not None
            revised=e['n']==m and e['cue'] is None
            if x['readout'] and (revised or (name=='request' and cue)):
                return j
        return None
    def limits(j):
        if j is None:
            return None
        tilt,lift=room.kernels(t*30+15-np.arange(j,end),w,r['swap'])
        best,bound=capacity.envelope(tilt,lift,u[j-1],du[j:end],event['speed'],float((tilt*du[j:end]).sum()))
        assert bound is not None and bound>=event['speed']-1.e-7
        # Count upward reference room for each pitch axis, in motor counts.
        remaining=(u[j-1]+room.LIMIT)/room.TICK
        read=r['trace'][j]['readout']
        return dict(lead=1000*(t-r['trace'][j]['i']/30),best=1000*best,bound=1000*bound,
                    within=bool(bound>=low),free=bool(best>=low),counts=remaining.tolist(),
                    saturated=int((remaining==0).sum()),
                    error=None if not read else 1000*((r['trace'][j]['i']+read['h'])/30-t))
    return dict(actual=1000*event['speed'],needed=1000*float(low),rise=1000*event['rise'],
                previous_rise=1000*w.hits[m-1]['rise'],gap=1000*(t-w.hits[m-1]['time']),
                **{k:limits(clock(k)) for k in CLOCKS})


def measure(r,w):
    result=dict(seed=r['seed'],flex=r['flex'],level=w.elasticity,end=w.end)
    for m in (1,2,3):
        if len(w.hits)<=m:
            return dict(result,failed=m+1,reason='absent')
        if not exposure_score.active(w.hits[m]):
            return dict(result,failed=m+1,reason='second' if m==1 else 'inactive',
                        **({} if m==1 else inspect(r,w,m)))
    return dict(result,failed=None,reason='through')


def summarize(rows):
    fail=[r for r in rows if r['reason']=='inactive']
    def mid(v):
        return median(v) if v else None
    def at(k):
        g=[r[k] for r in fail if r[k]]
        return dict(n=len(g),**{name:sum(v[name] for v in g) for name in ('within','free','saturated')},
                    counts=mid([sum(v['counts']) for v in g]),blocked=sum(v['saturated']>0 for v in g),
                    lead=mid([v['lead'] for v in g]),bound=mid([v['bound'] for v in g]),
                    error=mid([abs(v['error']) for v in g if v['error'] is not None]))
    return dict(n=len(rows),reasons=dict(Counter(r['reason'] for r in rows)),
                third=sum(r['failed']==3 for r in fail),fourth=sum(r['failed']==4 for r in fail),
                **{k:mid([r[k] for r in fail]) for k in ('actual','needed','previous_rise','gap')},
                **{k:at(k) for k in CLOCKS})


def report():
    groups={k:[] for k in ('plain','teacher','aim','response','public')}
    with sim.play.engine('settling_cross') as engine:
        for k,r,level in sources():
            groups[k].append(measure(r,world(r,level,engine)))
    assert [len(g) for g in groups.values()]==[24,16,16,16,16]
    scores={k:summarize(g) for k,g in groups.items()}
    a=scores['plain']
    f=a['reasons']['inactive']
    checks=dict(use_request=2*a['request']['within']>=f,earlier=2*(a['next']['n']-a['next']['within'])>=f,
                absent=a['reasons'].get('absent',0)>f)
    return dict(groups=groups,scores=scores,checks=checks)


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['checks'])
    for k,s in d['scores'].items():
        print(k,s['reasons'],s['third'],s['fourth'],[(s[f]['within'],s[f]['n']) for f in CLOCKS])
    print('CPU',process_time()-start)
