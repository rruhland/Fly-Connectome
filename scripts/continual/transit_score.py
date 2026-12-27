"""CL1791. Judge fixed offline proposals against the same three arrivals."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .transit_native import source,ROOT,OUT,ROLES


def motion(rows,i):
    total = rapid = 0
    jerk = []
    variation = []
    for r in rows:
        n = min(r['steps'])
        assert n>4
        v = np.diff(r['q'][i][:n],axis=0)
        turns = (v[:-1]*v[1:]<0)&(np.minimum(abs(v[:-1]),abs(v[1:]))>.001)
        rapid += sum(int((np.diff(np.flatnonzero(x))<=3).sum()) for x in turns.T)
        jerk.append(np.diff(v*60.,n=2,axis=0)*3600)
        variation.append(float(abs(np.diff(v,axis=0)).sum()*60))
        total += len(v)
    return dict(rapid=rapid,ticks=total,rapid_rate=rapid*60/total,variation=float(np.mean(variation)),
                absolute=float(np.sqrt((np.vstack(jerk)**2).mean())))


def grades(rows,i):
    w = np.array([r['wins'] for r in rows],dtype=bool)
    touched = np.array([r['hit'] for r in rows],dtype=bool)
    legal = w[:,0]
    stable = w.all(1)
    stats = dict(count=len(w),contact=int(touched[:,i].sum()),legal=w[:,:,i].sum(0).tolist(),
                 stable=int(stable[:,i].sum()),touch_miss=int((~touched[:,0]&touched[:,i]).sum()),
                 won_miss=int((~touched[:,0]&legal[:,i]).sum()),
                 stable_miss=int((~touched[:,0]&stable[:,i]).sum()))
    for name,y in [('nominal',legal),('robust',stable)]:
        stats[name] = dict(saved=int((y[:,i]&~y[:,0]).sum()),lost=int((~y[:,i]&y[:,0]).sum()))
    return stats


def delivery(rows,i):
    measurements = []
    for r in rows:
        d = r['details'][ROLES[i]]
        at = d['first']+d['clock']
        k = int(at)
        if k+1>=r['steps'][i]:
            continue
        q = np.array(r['q'][i])
        error = q[k]+(at-k)*(q[k+1]-q[k])-d['target']
        measurements.append(dict(error=float(np.linalg.norm(error)),radius=d['radius'],exit=d['exit'],
            fast=bool(abs(np.array(d['code'])[:5]).max()>1.0000001),
            model=d['radius']<=.055 and d['exit']<=.60 and d['depth']<=.002))
    return dict(n=len(measurements),fast=sum(r['fast'] for r in measurements),
                model=sum(r['model'] for r in measurements),
                **{k:float(np.median([r[k] for r in measurements])) for k in ('radius','exit','error')})


def main():
    start = process_time()
    data = source.read(OUT)
    assert list(ROLES)==data['roles'] and all(source.digest(k)==v for k,v in data['pins'].items())
    old = source.read(source.TEST)['rows']
    flag = []
    all_rows = []
    for k,(r,b) in enumerate(zip(data['rows'],old,strict=True)):
        assert (r['k'],r['id'],r['leg'])==(k,b['id'],b['leg'])
        assert (r['radius']>.055)==('wins' in r)
        if 'wins' in r:
            assert np.array_equal(np.array(r['wins'])[:,0],np.array(b['wins'])[:,0])
            assert np.max(abs(np.asarray(r['rates'])))<=.8
            flag.append(r)
            all_rows.append(r)
        else:
            all_rows.append(dict(hit=[b['hit'][0]]*5,wins=[[z[0]]*5 for z in b['wins']]))
    misses = [r for r in flag if not r['hit'][0]]
    results = {}
    for i,k in enumerate(ROLES):
        x = results[k] = dict(flag=grades(flag,i),full=grades(all_rows,i),motion=motion(flag,i),
                  by_panel={p:grades([r for r in flag if r['panel']==p],i) for p in [914,1102]})
        if i:
            x.update(delivery=delivery(flag,i),miss=delivery(misses,i))
            y = results['original']
            x['advance'] = (x['flag']['stable_miss']>=4 and x['flag']['legal'][0]>y['flag']['legal'][0]
                    and x['flag']['stable']>y['flag']['stable']
                    and x['motion']['rapid_rate']<=y['motion']['rapid_rate'] and k not in ('future','both'))
        print(k,x['flag'],x.get('miss'),flush=True)
    buf = json.dumps(dict(stats=results,n=len(flag),misses=len(misses),cpu=data['cpu']+process_time()-start,
                          pins=source.pins({OUT,source.TEST,Path(__file__)})),allow_nan=False)
    with (ROOT/'results.json').open('x') as f:
        f.write(buf+'\n')


if __name__=='__main__':
    main()
