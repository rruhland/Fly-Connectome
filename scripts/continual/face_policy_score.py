"""CL745. Verify command histories, fitted tool state and closed-loop outcomes."""
from hashlib import sha256
import json
from unittest.mock import patch
from . import (face_policy as study, face_response as predictor, exposure_play as play,
               first_flight_score as flight, joint_moments_score as audit,
               first_repeat as prior, exposure_score as base)


def load():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(play,'rig_for',prior.rig_for),play.engine('face_policy') as engine:
        for i in range(4):
            path=study.ROOT/f'part-{i}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            rows=iter(play.read(path))
            memories={}
            for j in range(6):
                key=study.conditions(i,j)
                for role in study.ROLES:
                    r=next(rows)
                    assert r['role']==role and all(r[k]==v for k,v in key.items())
                    if role=='early':
                        ref=r
                    for packet,t in zip(predictor.packets(r),r['trace'],strict=True):
                        assert all(t['obs'][k]==packet[k] for k in ('now','frames'))
                    step=study.exchange(engine,key,memories.get(role))
                    base.check(r,step,authorization='verified',frequency=1.27 if r['swap'] else 1.)
                    memories[role]=engine('save',{})
                    assert memories[role]==r['memory']
                    if role=='online':
                        online=r
                    if role in ('reset','frozen') and not j:
                        assert r['contacts']==online['contacts']
                        assert r['trace']==online['trace']
                    if role=='frozen':
                        if j and memories['frozen']['n']>2:
                            assert all(v['coef']==r['trace'][0]['coef'] for v in r['trace'])
                    g=flight.detail(r,ref)
                    groups[role].append(dict(g,history=i,index=j,sign=r['sign']))
            assert next(rows,None) is None
    return groups,hashes


def compare(x,y):
    e=audit.contrast(x,y)
    for row,r in zip(e['records'],x,strict=True):
        row.update(history=r['history'],index=r['index'])
    for name in ('pair','triple'):
        changes=[sum(r[name] for r in e['records'] if r['history']==h) for h in range(4)]
        e[name+'_histories']=changes
        e[name+'_trim']=sum(changes)-max(changes)
    return e


def summary(groups):
    def later(g):
        return [r for r in g if r['index']>=2]
    scores={k:flight.summarize(g) for k,g in groups.items()}
    effects={k:compare(groups['online'],g) for k,g in groups.items() if k!='online'}
    carry={k:compare(later(groups['online']),later(groups[k])) for k in ('reset','frozen')}
    a,b=scores['online'],scores['encoder']
    e=effects['encoder']
    behavior=audit.qualifies(e,3,True) and e['lost_second']<=2
    x,y=a['motion']['actual'],b['motion']['actual']
    motion=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.1*y['jerk_per_speed']
            and a['near_end']>=b['near_end']-2 and not a['early'])
    learning=all(audit.qualifies(c,2) for c in carry.values())
    panels={}
    for field in ('index','mode','flex','sign'):
        for value in sorted({r[field] for r in groups['early']}):
            panels[f'{field}_{value}']={k:flight.summarize([r for r in g if r[field]==value])
                                        for k,g in groups.items()}
    for k,s in scores.items():
        print(k,s['misses'],s['active'],s['pair'],s['triple'],s['all_active'],s['best'],
              s['near_end'],s['motion']['actual'],s['rise_mm'],s['radius4'])
    for c in (effects,carry):
        for k,t in c.items():
            print(k,{a:b for a,b in t.items() if a!='records'})
    print('Behavior, motion, learning',behavior,motion,learning)
    return dict(behavior=behavior,motion=motion,learning=learning,scores=scores,
                panels=panels,effects=effects,carry=carry)


def main():
    groups,hashes=load()
    result=dict(summary(groups),groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
