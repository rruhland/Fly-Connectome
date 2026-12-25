"""CL1026. Resolve which reversals changed with the calibrated observer."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import session_clock as run
from .session_clock_score import load,paired,sim,source,base

ROOT = Path('artifacts/cl1026_turn_cost')
KEYS = ('calibrated','fixed')


def events(block,key,threshold):
    result = []
    for axis,q in zip(paired.motion.AXES,np.array([t[key] for t in block]).T,strict=True):
        speed = np.diff(q)*30
        i = np.flatnonzero(abs(speed)>threshold)
        turns = i[1:][np.diff(np.sign(speed[i]))!=0]
        for a,b in zip(turns,turns[1:]):
            result.append(dict(axis=axis,tick=block[b+1]['i'],gap=int(b-a),
                               distance=float(abs(np.diff(q[a:b+1])).sum())))
    return result


def read(g):
    a = sim.play.read(run.path(g))
    b = [r for r in sim.play.read(source.path(g)) if r['role']=='nearest']
    for r,s in zip(a,b,strict=True):
        assert r['seed']==s['seed']
        if r['level'] is None:
            continue
        blocks = [paired.extract(v) for v in (r,s)]
        n = min(map(len,blocks))
        assert all(len(v)==0 for v in blocks) or n>=5
        for name,t,active in zip(KEYS,(r,s),blocks,strict=True):
            second = t['contacts'][1]['time'] if len(t['contacts'])>1 else None
            for mode,block in [('matched',active[:n]),('active',active),('trace',t['trace'])]:
                if not block:
                    continue
                for key in ('issued','measured'):
                    for threshold in ((2,3,5) if mode=='matched' else (3,)):
                        obs = events(block,key,threshold)
                        if threshold==3:
                            assert sum(v['gap']<=3 for v in obs)==paired.measure(block,key)['counts']['arm']['fast']
                        for e in obs:
                            # Endpoint of measured change, or exchange issuing a reference.
                            e['phase'] = ('missing' if second is None else 'early' if e['tick']/30<second else 'later')
                        yield dict(role=name,seed=t['seed'],group=g,mode=mode,key=key,threshold=threshold,
                                   steps=len(block)-1,events=[e for e in obs if e['gap']<=4])


def summary(rows,gap):
    seq = [(r,e) for r in rows for e in r['events'] if e['gap']<=gap]
    seconds = sum(v['steps'] for v in rows)/30
    return dict(n=len(rows),seconds=seconds,count=len(seq),rate=len(seq)/seconds,
                by_group=[sum(r['group']==g for r,e in seq) for g in range(4)],
                distance=sum(e['distance'] for r,e in seq),median=median(e['distance'] for r,e in seq),
                **{k:dict(Counter(str(e[k]) for r,e in seq)) for k in ('axis','phase','gap')})


def grade(data):
    out = {}
    for mode in ('matched','active','trace'):
        for key in ('issued','measured'):
            for threshold,gap in ([(3,3),(2,3),(5,3),(3,2),(3,4)] if mode=='matched' else [(3,3)]):
                values = [summary([r for r in data if (r['mode'],r['key'],r['threshold'],r['role'])
                                  ==(mode,key,threshold,k)],gap) for k in KEYS]
                a,b = values
                delta = a['count']-b['count']
                changes = [x-y for x,y in zip(a['by_group'],b['by_group'],strict=True)]
                out[f'{mode}_{key}_{threshold}_{gap}'] = dict(zip(KEYS,values,strict=True),
                    delta=delta,changes=changes,omit=delta-max(changes),rate_difference=a['rate']-b['rate'])
    return out


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(paired.__file__),Path(paired.motion.__file__)}
    old = load(run.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    rows = [v for g in range(4) for v in read(g)]
    parts = grade(rows)
    for k,v in old['motion'].items():
        assert abs(v['fast']-parts['matched_measured_3_3'][k]['rate'])<1e-10
    result = dict(data=rows,parts=parts,cpu=process_time()-begin,pins={str(p):base.score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in parts.items():
        print(k,v['delta'],v['changes'],round(v['rate_difference'],2))
    print(parts['matched_measured_3_3'],result['cpu'])


if __name__=='__main__':
    main()
