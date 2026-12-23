"""CL739. Recompute public observations, receipts, motion and grouped outcomes."""
from hashlib import sha256
import json
from unittest.mock import patch

from . import (first_flight_score as flight, joint_moments as study, exposure_score as base,
               first_repeat as old, exposure_play as play)


def detail(row,ref):
    r=flight.detail(row,ref)
    ask=[t['readout'] for t in row['trace'] if t.get('readout')]
    if row['role']=='frozen':
        assert all(w==[0,.25,.5,.25,0,0,0,0] for t in ask for w in t['weights'])
    return dict(r, sign=row['sign'], updates=len(ask))


def load():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(play,'rig_for',old.rig_for), play.engine('joint_moments') as engine:
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            rows=play.read(p)
            assert [(r['seed'],r['flex'],r['role']) for r in rows]==[
                (73901+n,f,k) for n in range(i,8,4) for f in (False,True) for k in study.ROLES]
            for r in rows:
                assert (r['mode'],r['swap'],r['sign'])==study.conditions(r['seed']-73901)
                if r['role']=='early':
                    ref=r
                base.check(r,old.exchange(engine,r['sign'],r['swap']),authorization='verified',
                           frequency=1.27 if r['swap'] else 1.)
                groups[r['role']].append(detail(r,ref))
    return groups,hashes


def contrast(a,b):
    result=flight.contrast(a,b)
    for t,x,y in zip(result['records'],a,b,strict=True):
        assert (x['sign'],x['flex'])==(y['sign'],y['flex'])
        t.update(flex=x['flex'],sign=x['sign'])
    for name in ('pair','triple'):
        d=[t[name] for t in result['records']]
        result[name+'_wins']=d.count(1)
        result[name+'_losses']=d.count(-1)
        result[name+'_flex']=sum(t[name] for t in result['records'] if t['flex'])
    return result


def qualifies(effect,n,flex=False):
    return any(effect[count]>=n and effect[name+'_trim']>0 and
               (not flex or effect[name+'_flex']>0) for count,name in [('net','pair'),('triple','triple')])


def summary(groups):
    scores={k:flight.summarize(g) for k,g in groups.items()}
    effects={k:contrast(groups['online'],g) for k,g in groups.items() if k!='online'}
    panels={str(f):{k:flight.summarize([r for r in g if r['flex']==f]) for k,g in groups.items()}
            for f in [False,True]}
    a,b=scores['online'],scores['early']
    e=effects['early']
    behavior=qualifies(e,3,True) and e['lost_second']<=1
    x,y=a['motion']['actual'],b['motion']['actual']
    motion=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.1*y['jerk_per_speed']
            and a['near_end']>=b['near_end']-2 and not a['early'])
    learning=all(qualifies(effects[k],2) for k in ('frozen','broken'))
    for k,s in scores.items():
        print(k,s['misses'],s['active'],s['pair'],s['triple'],s['all_active'],s['best'],
              s['near_end'],s['motion']['actual'],s['rise_mm'],s['radius4'])
    for k,t in effects.items():
        print(k,{a:b for a,b in t.items() if a!='records'})
    print('Behavior, motion, learning',behavior,motion,learning)
    return dict(behavior=behavior,motion=motion,learning=learning,scores=scores,panels=panels,effects=effects)


def main():
    groups,hashes=load()
    result=dict(summary(groups),groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
