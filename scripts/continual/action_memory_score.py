"""CL741. Audit action timing and reissue the changed and reference controllers."""
from hashlib import sha256
import json
import subprocess
from unittest.mock import patch
from . import (action_memory as study, joint_moments_score as audit, first_flight_score as flight,
               exposure_play as play, exposure_score as base, first_repeat as prior)
from .write_authority import ONSET


def late(row):
    counts={k:dict(n=0,maxed=0,reversals=0) for k in ('actual','forecast')}
    old=delta=[0]*3
    for t in row['trace']:
        u=t['issued'][1:4]
        d=[a-b for a,b in zip(u,old)]
        if ask:=t.get('readout'):
            actual=next((h['time']*30-t['i'] for h in row['contacts']
                         if h['time']*30>t['i']+1.e-9),float('inf'))
            for k,lead in [('actual',actual),('forecast',ask['h'])]:
                if lead>=ONSET-1.e-9:
                    continue
                c=counts[k]
                c['n']+=1
                c['maxed']+=int(max(map(abs,d))>=8*360/4096)
                c['reversals']+=int(any(a*b<0 and min(abs(a),abs(b))>=2*360/4096
                                        for a,b in zip(d,delta)))
        old,delta=u,d
    return counts


def load():
    groups={k:[] for k in ('early','independent',*study.ROLES)}
    hashes={}
    prior_groups,original=audit.load()
    with patch.object(play,'rig_for',prior.rig_for),play.engine('action_memory') as engine:
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            rows=iter(play.read(p))
            for ref in play.read(study.old.ROOT/f'part-{i}.json.gz'):
                if ref['role']=='online':
                    groups['independent'].append(dict(audit.detail(ref,early),late=late(ref)))
                if ref['role']!='early':
                    continue
                early=ref
                groups['early'].append(audit.detail(early,early))
                for k in study.ROLES:
                    r=next(rows)
                    assert r['role']==k and all(r[f]==ref[f] for f in ('mode','swap','seed','flex','sign'))
                    base.check(r,prior.exchange(engine,r['sign'],r['swap']),authorization='verified',
                               frequency=1.27 if r['swap'] else 1.)
                    groups[k].append(dict(audit.detail(r,early),late=late(r)))
            assert next(rows,None) is None
    assert groups['early']==prior_groups['early']
    assert [{k:v for k,v in r.items() if k!='late'} for r in groups['independent']]==prior_groups['online']
    return groups,{**hashes,**original}


def main():
    groups,hashes=load()
    scores={k:flight.summarize(g) for k,g in groups.items()}
    effects={k:audit.contrast(groups['online'],g) for k,g in groups.items() if k!='online'}
    late_counts={k:{name:{f:sum(t['late'][name][f] for t in g) for f in ('n','maxed','reversals')}
                    for name in ('actual','forecast')} for k,g in groups.items() if k!='early'}
    a,b=scores['online'],scores['early']
    e=effects['early']
    behavior=audit.qualifies(e,3,True) and e['lost_second']<=1
    x,y=a['motion']['actual'],b['motion']['actual']
    motion=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.10*y['jerk_per_speed']
            and a['near_end']>=b['near_end']-2 and not a['early']
            and late_counts['online']['actual']['maxed']<late_counts['independent']['actual']['maxed'])
    learning=all(audit.qualifies(effects[k],2) for k in ('frozen','zero'))
    for k,s in scores.items():
        print(k,s['active'],s['pair'],s['triple'],s['best'],s['all_active'],s['near_end'],s['radius4'],
              s['motion']['actual'],late_counts.get(k))
    for k,t in effects.items():
        print(k,{a:b for a,b in t.items() if a!='records'})
    print('Behavior, motion, learning',behavior,motion,learning)
    memory=json.loads(subprocess.check_output(['node','-e',
        'console.log(JSON.stringify(require("./scripts/continual/action_memory.cjs").memory))']))
    result=dict(behavior=behavior,motion=motion,learning=learning,table=memory,
                late=late_counts,scores=scores,effects=effects,groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
