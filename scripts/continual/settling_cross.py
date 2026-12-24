"""CL780. Isolate susceptibility of a recorded set of actions to extra motion."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from . import launch_energy as sim, assisted_opening as teacher, free_motion as study
from .cross_restitution import snapshot

ROOT=Path('artifacts/cl780_settling_transfer')
CASES={'none':(0,False),'once+':(1,False),'once-':(-1,False),'repeat+':(1,True),'repeat-':(-1,True)}
ROLES=['gradual','extra_speed','first','all']


def sources(part):
    for s in (sim,teacher,study):
        path=s.ROOT/f'part-{part}.json.gz'
        assert json.loads((s.ROOT/'results.json').read_text())['hashes'][str(path)]==sha256(path.read_bytes()).hexdigest()
        for r in sim.play.read(path):
            if r['role'] in ROLES and r.get('arm','low')=='low':
                yield r


def replay(row,engine):
    cmd=np.array([t['issued'] for t in row['trace']])
    hold=np.r_[False,False,(np.diff(cmd[:-1,1:4],axis=0)==0.).all(axis=1)]
    stop=next((j for j,t in enumerate(row['trace']) if t['stopped']),None)
    ref={0:'none',1:'repeat+',-1:'repeat-'}[row['sign']]
    rig=sim.motor.prior.rig_for(row['mode'],row['flex'])[0]
    records=[]
    for name,(sign,repeat) in CASES.items():
        world=sim.law('low')(rig,row['seed'],'drop')
        if row['swap']:
            world.flex.omega*=1.27
        header=dict(swap=row['swap'],sign=sign,repeat=repeat)
        values=[]
        for j,t in enumerate(row['trace']):
            assert t['i']==j-15
            out=engine(header if j==0 else None,t['issued'])
            assert out['issued']==t['issued']
            world.advance(t['i'],out['steps'])
            values.append(out['measured'])
            if name==ref:
                assert out['measured']==t['measured']
        if name==ref:
            assert world.hits==row['contacts'] and world.end==row['end']
        assert world.times[-1]==2.
        q=np.array(values)
        if name=='none':
            base=q
        delta=np.linalg.norm(q-base,axis=1)
        travel=None if stop is None else float(np.linalg.norm(np.diff(q[stop:],axis=0),axis=1).sum())
        records.append(dict(snapshot(world.hits,world.end),seed=row['seed'],flex=row['flex'],role=row['role'],
                            source=name==ref,case=name,events=out['events'],travel=travel,
                            peak=float(delta.max()),held=float(delta[hold].max()) if hold.any() else None,
                            speed2=1000*world.hits[1]['speed'] if len(world.hits)>1 else None))
    return records


def part(i):
    start=process_time()
    with sim.play.engine('settling_cross') as engine:
        rows=[x for r in sources(i) for x in replay(r,engine)]
    return rows,process_time()-start


def summary(rows):
    travel=[r['travel'] for r in rows if r['travel'] is not None]
    holds=[r['held'] for r in rows if r['held'] is not None]
    return dict(**{k:sum(x[k] for x in rows) for k in ('pair','triple','active','target_hits')},
                flexible=sum(x['flex'] and x['triple'] for x in rows),
                n_stop=len(travel),travel=median(travel) if travel else None,
                n_hold=len(holds),max_hold=max(holds) if holds else None,peak=median(r['peak'] for r in rows),
                speed2=median(r['speed2'] for r in rows if r['speed2'] is not None))


def compare(a,b):
    assert [(r['seed'],r['flex']) for r in a]==[(r['seed'],r['flex']) for r in b]
    d={}
    for k in ['pair','triple']:
        diff=[y[k]-x[k] for x,y in zip(a,b,strict=True)]
        d[k]=dict(win=diff.count(1),loss=diff.count(-1),
                  flex=sum(v for v,r in zip(diff,a) if r['flex']),net=sum(diff))
    return d


def report(rows):
    scores,effects={},{}
    for role in ROLES:
        series=defaultdict(list)
        for r in rows:
            if r['role']==role:
                series[r['case']].append(r)
                if r['source']:
                    series['source'].append(r)
        assert set(series)==set(CASES)|{'source'}
        assert all(len(g)==len(set((r['seed'],r['flex']) for r in g))==16 for g in series.values())
        scores[role]={k:summary(g) for k,g in series.items()}
        effects[role]={k:compare(series['none'],series[k]) for k in series if k!='none'}
        for sign in ['+','-']:
            effects[role]['additional'+sign]=compare(series['once'+sign],series['repeat'+sign])
        if role=='gradual':
            ref=series
        else:
            for k in series:
                effects[role]['vs_gradual_'+k]=compare(ref[k],series[k])
    delta=effects['all']
    restore=delta['vs_gradual_none']['triple']['net']-delta['vs_gradual_source']['triple']['net']
    changed=[effects['gradual']['additional'+s]['triple'] for s in ['+','-']]
    return dict(scores=scores,effects=effects,restored=restore,prioritize=restore>=3,
                material=any(d['win']+d['loss']>=4 for d in changed))


if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        parts=list(pool.map(part,range(4)))
    rows=[r for group,_ in parts for r in group]
    data=dict(report(rows),records=rows)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for k,g in data['scores'].items():
        print(k,{name:(s['pair'],s['triple'],s['active']) for name,s in g.items()})
    print('Restored',data['restored'],'material',data['material'],'CPU',sum(t for _,t in parts))
