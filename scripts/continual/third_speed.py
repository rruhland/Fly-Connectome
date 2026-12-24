"""CL815. Offline third-contact authority and motor predictions on fixed receipts."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import second_drop_score as replay, contact_authority as capacity, exposure_score, write_authority

ROOT=Path('artifacts/cl815_third_speed')
sim,study,room=replay.sim,replay.study,capacity.room
BANK=np.array(json.loads(Path('artifacts/cl758_table_tool/prior.json').read_text()))
LEVER=np.deg2rad(write_authority.LEVER)
TAPS=np.diff(BANK,axis=1,prepend=0.,append=0.)
TAPS[:,0]+=1.


def predicted(a,later):
    # CL761 linear readout at its own forecast time, evaluated on the
    # subsequent issued (bounded) increments. No new writes beyond expiry.
    speed=np.array(a['pending'][1:],float)
    age=a['h']-np.arange(len(later))
    for i,w in enumerate(a['weights']):
        for j,t in enumerate(TAPS):
            v=np.convolve(t,w)
            gain=np.interp(age,np.arange(len(v))+.5,v,left=0.,right=0.)
            gain=np.where(age<.5,np.maximum(0.,age+.5)*v[0],gain)
            gain=np.where(age>len(v)-.5,np.maximum(0.,len(v)+.5-age)*v[-1],gain)
            speed[j]+=gain@later[:,i]*LEVER[i]*30.
    return dict(estimate=float(speed.mean()*1000),minimum=float(speed.min()*1000),
                maximum=float(speed.max()*1000),demand=a['demand']*1000)


def analyze(r,w):
    hits=r['contacts']
    verdict=[exposure_score.active(h) for h in hits]
    ret=dict(seed=r['seed'],role=r['role'],mode=r['mode'],flex=r['flex'],swap=r['swap'],sign=r['sign'],
             reached=len(hits)>=3,second=verdict[1],third=bool(verdict[2:3] and verdict[2]),
             level=r['level'])
    if not ret['reached']:
        return ret
    h=hits[2]
    t=h['time']
    normal=w.sample(t).rotation[:,2]
    low=float(max(.0500001,capacity.needed(h,normal,r['level'],.045)))
    trace=r['trace']
    u=np.array([v['issued'][1:4] for v in trace])
    du=np.diff(u,axis=0,prepend=0.)
    start=ceil(hits[1]['time']*30-1e-8)+15
    end=min(ceil(t*30-1e-8)+15,next((i for i,v in enumerate(trace) if v['stopped']),len(trace)))
    rows=[]
    for i in range(start,end):
        v=trace[i]
        a,e=v['readout'],v['effect']
        tilt,lift=room.kernels(t*30+15-np.arange(i,end),w,r['swap'])
        change=du[i:end]
        best,narrow=capacity.envelope(tilt,lift,u[i-1],change,h['speed'],float((tilt*change).sum()))
        assert best>=narrow>=h['speed']-1e-7
        extra=float((lift*change).sum())
        window=dict(i=v['i'],lead=(t-v['i']/30)*1000,free=1000*best,narrow=1000*narrow,
                    possible=bool(narrow>=low),unconstrained=bool(best>=low),
                    pending=1000*(h['speed']-extra),delivered=extra*1000)
        if a and ((e['n']==1 and e['cue']) or (e['n']==2 and not e['cue'])):
            k=ceil(a['h'])
            assert i+k<=len(du)
            window.update(confirmed=e['n']==2,error=1000*((v['i']+a['h'])/30-t),
                          **predicted(a,du[i:i+k]))
        rows.append(window)
    request=next((v for v in rows if 'confirmed' in v),None)
    confirm=next((v for v in rows if v.get('confirmed')),None)
    last=next((v['lead'] for v in reversed(rows) if v['possible']),None)
    return dict(ret,actual=1000*h['speed'],needed=1000*low,at_start=rows[0] if rows else None,
                last=last,request=request,confirm=confirm,rows=rows)


def group(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    p=study.path(g)
    expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
    assert sha256(p.read_bytes()).hexdigest()==expected[str(p)]
    saved=iter(sim.play.read(p))
    stats=[]
    waits=0
    worlds=[]
    class Observed(sim.play.desk.World):
        def __init__(self,*args):
            super().__init__(*args)
            worlds.append(self)
    with patch.object(sim.play.desk,'World',Observed),patch.object(sim.motor.long_offer,'LAST',59), \
            sim.play.engine(study.SCRIPT) as engine:
        for parent,key,level,angle,j,camera,room_id in study.cases(g):
            with study.scenes.view(camera,room_id):
                results={}
                for role in study.ROLES:
                    r=next(saved)
                    assert r['role']==role and r['seed']==key['seed']
                    worlds.clear()
                    view=replay.verify(parent,r,level,role,engine)
                    if level is None:
                        assert not any(x['started'] or any(x['issued']) for x in view['trace'])
                        waits+=1
                    else:
                        results[role]=analyze(r,worlds[-1])
                for k,s in results.items():
                    stats.append(dict(s,gained=s['second'] and not results['reset']['second'],group=g))
    assert next(saved,None) is None
    return stats,waits,process_time()-start


def summarize(records):
    reached=[r for r in records if r['reached']]
    med=lambda seq:median(seq) if seq else None
    def window(key):
        pairs=[(r,r[key]) for r in reached if r[key] is not None]
        return dict(n=len(pairs),possible=sum(v['possible'] for r,v in pairs),
                    free=sum(v['unconstrained'] for r,v in pairs),
                    late=sum(v.get('error',0)>0 for r,v in pairs),
                    short=sum(v.get('estimate',1e6)<r['needed'] for r,v in pairs),
                    **{f:med([v[f] for r,v in pairs if f in v]) for f in
                       ('lead','pending','delivered','narrow','error','estimate','demand')})
    return dict(n=len(records),reached=len(reached),third=sum(r['third'] for r in reached),
                **{k:med([r[k] for r in reached if r[k] is not None]) for k in ('actual','needed','last')},
                **{k:window(k) for k in ('at_start','request','confirm')})


def grade(rows):
    scores={}
    for role in study.ROLES:
        g=[r for r in rows if r['role']==role]
        scores[role]=dict(all=summarize(g),gained=summarize([r for r in g if r['gained']]),
                          good=summarize([r for r in g if r['second'] and r['third']]),
                          lost=summarize([r for r in g if r['second'] and not r['third']]))
    return scores


if __name__=='__main__':
    rows=[]
    cpu=waits=0
    with ProcessPoolExecutor(3) as pool:
        for g,n,c in pool.map(group,range(4)):
            rows.extend(g)
            waits+=n
            cpu+=c
    d=dict(scores=grade(rows),rows=rows,waits=waits)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['scores']['carry']['gained'],cpu)
