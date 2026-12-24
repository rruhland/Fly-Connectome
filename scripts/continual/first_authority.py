"""CL774. Offline interval from release evidence to the first impact."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
import numpy as np
from . import common_lift, sensor_switch, reference_motion, contact_authority as capacity

ROOT=Path('artifacts/cl774_first_authority')
CLOCKS=('decision','receipt','hypothetical')
room=capacity.room


def sources():
    for study in (common_lift,sensor_switch,reference_motion):
        expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
        for i in range(4):
            path=study.ROOT/f'part-{i}.json.gz'
            assert sha256(path.read_bytes()).hexdigest()==expected[str(path)]
            for r in sensor_switch.play.read(path):
                if r['role']!='gradual':
                    continue
                if study==sensor_switch and (r['level'],r['age'],r['shutter'])!=(.70,40,31):
                    continue
                yield r


def available(detections):
    earliest=-1.
    for d in detections:
        gate=d['gate']
        earliest=max(earliest,gate['stamp']+.009)
        if d['wrist']:
            earliest=max(earliest,d['wrist']['stamp']+.001)
        if gate['verified']:
            assert gate['read']>=earliest-1.e-9
            return gate['read'],earliest
    return None,None


def peak(world,swap,lead):
    if lead is None or lead<=0:
        return 0.
    n=int(np.ceil(lead*30))
    tilt,lift=room.kernels(lead*30-np.arange(n),world,swap)
    result,_=capacity.envelope(tilt,lift,np.zeros(3),np.zeros((n,3)),0.,None)
    return 1000*result


def measure(r):
    t=r['contacts'][0]['time']
    decision,receipt=available(r['detections'])
    trace=r['trace']
    first=next((x['i']/30 for x in trace if x['started']),None)
    assert decision==first and r['contacts'][0]['speed']<=.05
    onset=next((x['i']/30 for x in trace if max(map(abs,x['measured']))>=.17),None)
    rig=room.old.rig_for(r['mode'],r['flex'])[0]
    world=room.Account(rig,r['seed'],'drop')
    if r['swap']:
        world.flex.omega*=1.27
    age=r.get('initial',60 if r['mode']=='slow' else 40)
    clocks={}
    for k,at in zip(CLOCKS,(decision,receipt,t-.100),strict=True):
        lead=None if at is None else t-at
        clocks[k]=dict(ms=None if lead is None else 1000*lead,maximum=peak(world,r['swap'],lead))
    return dict(seed=r['seed'],flex=r['flex'],age=age,mode=r['mode'],swap=r['swap'],impact=t,
                actual_mm_s=1000*r['contacts'][0]['speed'],
                onset_ms=None if onset is None else 1000*(onset-t),clocks=clocks)


def summary(rows):
    data={}
    for k in CLOCKS:
        values=[r['clocks'][k] for r in rows]
        leads=[v['ms'] for v in values if v['ms'] is not None]
        speeds=[v['maximum'] for v in values]
        good=[r for r in rows if r['clocks'][k]['maximum']>50]
        data[k]=dict(n=len(speeds),missing=len(speeds)-len(leads),late=sum(x<=0 for x in leads),
                     lead=median(leads),span=[min(leads),max(leads)],
                     peak=median(speeds),stationary=sum(x<=1.e-7 for x in speeds),
                     above=len(good),seeds=sorted(set(x['seed'] for x in good)))
    return dict(data,onset=median(r['onset_ms'] for r in rows if r['onset_ms'] is not None))


def report():
    rows=[measure(r) for r in sources()]
    assert len(rows)==len({(x['seed'],x['flex']) for x in rows})==48
    return dict(all=summary(rows),by_age={str(k):summary([r for r in rows if r['age']==k])
                for k in (40,60)},records=rows)


if __name__=='__main__':
    start=process_time()
    result=report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['all'])
    for age,r in result['by_age'].items():
        print(age,[(r[k]['lead'],r[k]['above'],r[k]['stationary']) for k in CLOCKS],r['onset'])
    print('CPU',process_time()-start)
