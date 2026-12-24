"""CL755. Reconstruct causal inputs, direct commands, and simulated motion."""
from collections import defaultdict
from hashlib import sha256
import json
from statistics import median
from unittest.mock import patch

from . import (lift_interval as study,shaft_repeat_score as previous, long_offer_score as base,
               joint_moments_score as paired)
from .rising_pair_score import change

motor=study.motor


def verify(row,engine):
    assert list(motor.shaft_view.estimates(row))==[t['obs']['shaft'] for t in row['trace']]
    base.verify(row,motor.prior.exchange(engine,row['sign'],row['swap']))


def metrics(row,ref):
    q=base.metrics(row)
    full=sum(any(abs(u-v)>=7.99*360/4096 for u,v in zip(x['issued'],y['issued']))
             for x,y in zip(row['trace'],row['trace'][1:]))
    return dict(q,swap=row['swap'],sign=row['sign'],difference=change(ref,row),full=full)


def part(i,s):
    path=s.ROOT/f'part-{i}.json.gz'
    return motor.play.read(path),str(path),sha256(path.read_bytes()).hexdigest()


def load(s=study):
    groups=defaultdict(list)
    hashes={}
    with patch.object(motor.long_offer,'LAST',s.LAST),motor.play.engine(s.SCRIPT) as engine:
        for i in range(4):
            rows,path,h=part(i,s)
            hashes[path]=h
            for row,(key,k) in zip(rows,study.plans(i,s),strict=True):
                assert row['role']==k and all(row[n]==v for n,v in key.items())
                if k==s.ROLES[0]:
                    ref=row
                verify(row,engine)
                groups[k].append(metrics(row,ref))
    return groups,hashes


def summarize(g):
    s=previous.summarize(g)
    return dict(s,full=sum(r['full'] for r in g),speed23=[
        median(h['contacts'][j][0] for h in g if len(h['contacts'])>j) for j in (1,2)],
        pairs_by_blade=[sum(r['active'][1:3]==[True]*2 for r in g if r['flex']==f) for f in [False,True]])


def movement(a,b):
    return (a['motion']['actual']['jerk_per_speed']<=b['motion']['actual']['jerk_per_speed']*1.1
            and a['reversals_per_s']<=1.1*b['reversals_per_s'] and not a['early'])


def report(groups,tests):
    scores={k:summarize(g) for k,g in groups.items()}
    effects={k:{r:paired.contrast(groups[k],groups[r]) for r in comparisons}
             for k,comparisons in tests.items()}
    for k,s in scores.items():
        print(k,s['misses'],s['active'][1],s['pair'],s['pairs_by_blade'],s['triple'],s['immediate'],
              s['at_least'][3],s['all_active'],s['best'],s['terminal_ready'],s['ends'],s['speed23'],
              s['full'],round(s['reversals_per_s'],1),s['motion']['actual'])
    for k,d in effects.items():
        for r,e in d.items():
            print(k,'vs',r,{a:b for a,b in e.items() if a!='records'})
    return scores,effects


def main():
    groups,hashes=load()
    scores,effects=report(groups,dict(interval=['center','drift','mid'],mid=['center','drift']))
    checks={}
    for k,d in effects.items():
        s=d['center']
        checks[k]=dict(behavior=s['net']>=3 and s['pair_flex']>0 and s['triple']>0 and s['pair_losses']<=1
                       and all(e['net']>=2 and e['pair_trim']>0 for e in d.values()) and not scores[k]['early'],
                       motion=movement(scores[k],scores['center']))
    print(checks)
    data=dict(scores=scores,effects=effects,checks=checks,groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
