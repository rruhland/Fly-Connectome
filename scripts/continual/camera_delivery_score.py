"""CL796. Check cadence, altered marks, exposure replay and motor consequences."""
from hashlib import sha256
import json
from math import isclose
from statistics import median
from time import process_time
from unittest.mock import patch
from . import camera_delivery as study, early_revision_score as prior, desk_landmarks

audit,sim,base=prior.audit,study.sim,study.base


def verify_marks(r,b,kind):
    changed=False
    prev=None
    vision=sim.play.desk.Vision()
    verify_index=0
    stream=iter(r['detections'])
    for t in r['trace']:
        for p in t['obs']['samples']:
            d=next(stream)
            stamp=d['gate']['stamp']
            ball=d['ball']
            wrist=d['wrist']
            assert stamp+.009<=t['obs']['now']
            if prev:
                dt=stamp-prev['gate']['stamp']
                assert dt>0
                if kind=='cadence':
                    assert isclose(dt,.048)
            if not changed and kind in ('missing','biased'):
                old=b['detections'][verify_index]
                assert stamp==old['gate']['stamp'] and d['wrist']==old['wrist']
                expected=old['ball']
                if prev and prev['gate']['verified']:
                    expected,changed=study.alter(kind,prev['ball'],expected)
                assert ball==(list(expected) if expected else None)
                assert changed==('original' in d['gate'])
                if changed:
                    assert d['gate']['original']==old['ball']
            hand=wrist['ball'] if wrist and t['obs']['now']-wrist['stamp']<=.068 else None
            packet=vision.observe(dict(ball=ball,face=d['face'],stamp=stamp),hand)
            assert p==(dict(t=stamp+.5,**{k:packet[k] for k in ['y','z','vz']}) if packet else None)
            prev=d
            verify_index+=1
    assert next(stream,None) is None
    assert sum('original' in d['gate'] for d in r['detections'])==int(changed)
    return changed


def details(r,changed):
    m=audit.base.metrics(r)
    result=dict(m,sign=r['sign'],swap=r['swap'],level=r['level'],changed=changed,
                marks=desk_landmarks.sim_landmarks(r['detections']))
    for n in (0,1):
        forecasts=prior.optical.snapshot(r['trace'],n)
        at,time=forecasts.get('velocity',[None,None])
        hit=r['contacts'][n+1]['time']+.5 if len(r['contacts'])>n+1 else None
        valid=time is not None and time>at and hit is not None
        result[str(n+2)]=dict(contact=hit is not None,opening='original' in forecasts,
            lead=(hit-at)*1000 if valid else None,error=(time-hit)*1000 if valid else None,
            timely=bool(valid and hit-at>=.1-1.e-8),confirmed='confirmed' in forecasts)
    return result


def load():
    hashes={}
    baseline=json.loads((base.ROOT/'results.json').read_text())['hashes']
    groups={k:[] for k in ('original',*study.MODES)}
    waits={k:[] for k in groups}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(base.SCRIPT) as engine:
        for group in range(4):
            for kind in groups:
                path=study.path(kind,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                if kind=='original':
                    assert hashes[str(path)]==baseline[str(path)]
                    original=rows
                for r,b,(key,level,j) in zip(rows,original,base.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']=='plain'
                    assert (r['level'],r['offer'])==(level,j)
                    changed=verify_marks(r,b,kind)
                    with patch.object(sim.play.desk,'World',base.law(level)):
                        audit.verify(r,base.exchange(engine,None))
                    if level is None:
                        waits[kind].append(dict(seed=r['seed'],allowed=any(t['started'] for t in r['trace']),
                                          wrote=any(any(t['issued']) for t in r['trace']),changed=changed))
                    else:
                        groups[kind].append(details(r,changed))
    return groups,waits,hashes


def summary(rows):
    s=audit.previous.summarize(rows)
    for k in ('2','3'):
        g=[r[k] for r in rows]
        s[k]={x:sum(p[x] for p in g) for x in ['contact','opening','confirmed','timely']}
        s[k].update(n=sum(p['lead'] is not None for p in g),
                    lead=prior.med([p['lead'] for p in g if p['lead'] is not None]),
                    error=prior.med([abs(p['error']) for p in g if p['error'] is not None]))
    return dict(s,changed=sum(r['changed'] for r in rows),
                paired_marks=sum(r['marks'] is not None for r in rows))


def report():
    groups,waits,hashes=load()
    scores={k:summary(g) for k,g in groups.items()}
    effects={}
    for k in study.MODES:
        e=audit.paired.contrast(groups[k],groups['original'])
        s=scores[k]
        e['material']=min(e['net'],e['triple'])<=-3 or any(
            scores['original'][j]['timely']-s[j]['timely']>=.25*s['n'] for j in ('2','3'))
        effects[k]=e
    return dict(scores=scores,effects=effects,waits=waits,groups=groups,hashes=hashes)


if __name__=='__main__':
    start=process_time()
    d=report()
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['changed'],s['misses'],s['pair'],s['triple'],s['all_active'],s['2'],s['3'])
    print('CPU',process_time()-start)
