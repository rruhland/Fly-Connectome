"""CL732. Evaluate available image velocities before grading impact direction."""
from hashlib import sha256
from statistics import mean,median
from unittest.mock import patch
import json
import math
import numpy as np
from . import drift_views as study, exposure_score as base, departure
from .optical_drift import OpticalDrift

KEYS=('vx','vy','early_y','out_y','tilt')


def raw(rows,wrist):
    data={}
    i=int(wrist)
    for r in rows:
        g=r['gate']
        mark=r['wrist'] if wrist else dict(stamp=g['stamp'],ball=r['ball'])
        if mark and mark['ball']:
            data[mark['stamp']]=mark['ball']
    start=g['continuity'][i]['began']
    t,u=np.asarray([(stamp,b[0]) for stamp,b in data.items() if stamp>=start]).T
    t=t-t.mean()
    return float(t@(u-u.mean())/(t@t)*.020/median([v[2] for v in list(data.values())[:5]]))


def measurements(row):
    motion=OpticalDrift()
    values={}
    prefix=[]
    sequence=iter(row['detections'])
    for trace in row['trace']:
        for _ in trace['obs']['samples']:
            mark=next(sequence)
            motion.observe(mark)
            prefix.append(mark)
            for k in KEYS[:2]:
                value=getattr(motion,k)
                if value is not None and k not in values:
                    values[k]=dict(at=trace['i']/30,value=value,raw=raw(prefix,k=='vx'))
        motion.read(trace)
        for k in KEYS[2:]:
            value=getattr(motion,k)
            if value is not None and k not in values:
                values[k]=dict(at=trace['i']/30,value=value)
    assert next(sequence,None) is None
    return values


def trial(row,step):
    values=measurements(row)
    case=departure.replay(row,step)
    if len(case['events'])>=2:
        second=case['events'][1]
        v=second['before']
        n=second['normal']
        y=second['before'][1]+second['dv'][1]
        truth=dict(vx=v[0],vy=v[1],early_y=y,out_y=y,tilt=n[1]/n[2])
        for k,m in values.items():
            m['truth']=truth[k]
            j=1 if k in ('vx','vy') else 2
            if len(case['events'])>j:
                m['lead_ms']=1000*(case['events'][j]['t']-m['at'])
    return dict(base.evaluate(row),values=values)


def summarize(rows):
    metrics={}
    for key in KEYS:
        pts=[r['values'][key] for r in rows if 'truth' in r['values'].get(key,{})]
        live=[p for p in pts if p.get('lead_ms',0)>0]
        unit=180/math.pi if key=='tilt' else 1000
        def error(k):
            return mean(abs(p.get(k,0)-p['truth'])*unit for p in live) if live else None
        metrics[key]=dict(pre=len(live),available=len(pts),error=error('value'),zero=error('zero'),
                          raw=error('raw') if key in ('vx','vy') else None,
                          lead_ms=median(p['lead_ms'] for p in live) if live else None,
                          signs=sum(p['truth']*p['value']>0 for p in live))
    def lead(row,k):
        return row['values'].get(k,{}).get('lead_ms',0)
    both=sum(min(lead(r,'vx'),lead(r,'vy'))>=80 for r in rows)
    early=sum(lead(r,'early_y')>=60 for r in rows)
    def beats(k,x):
        error=metrics[k]['error']
        return error is not None and error<x
    return dict(motion=base.summarize(rows),metrics=metrics,both=both,early=early,
                initial=both>=6 and beats('vx',15) and beats('vy',15),
                revised=early>=6 and beats('early_y',25))


def main():
    rows,hashes=[],{}
    with patch.object(study.play,'rig_for',study.rig_for),study.play.engine('recorded_motion') as engine:
        for i in range(4):
            path=study.ROOT/f'part-{i}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            records=study.play.read(path)
            assert [(r['seed'],r['mode']) for r in records]==[
                (s,k) for s in range(73201+i,73209,4) for k in study.MODES]
            for r in records:
                assert r['role']=='lead' and r['flex']
                step=study.shake.exchange(engine,0)
                base.check(r,step,authorization='verified')
                rows.append(trial(r,step))
    scores={k:summarize([r for r in rows if r['mode']==k]) for k in study.MODES}
    for k,s in scores.items():
        print(k,s['both'],s['early'],s['initial'],s['revised'],s['motion']['misses'],s['motion']['pair'],
              [(j,v['pre'],v['error'],v['raw']) for j,v in s['metrics'].items()])
    result=dict(scores=scores,rows=rows,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
