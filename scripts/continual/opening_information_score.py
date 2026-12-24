"""CL783. Reissue every command and check the public-only plan from its actual prefix."""
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import opening_information as study, lift_interval_score as audit

sim=study.sim
teacher=study.teacher


def metrics(r,ref):
    plan=r.get('plan',dict(start=0,targets=[]))
    first=plan['start']
    assert r['trace'][:first]==ref['trace'][:first]
    if first:
        assert r['trace'][first]['obs']==ref['trace'][first]['obs']
        assert r['trace'][first]['measured']==ref['trace'][first]['measured']
    applied=clipped=post=0
    contact=r['contacts'][1] if len(r['contacts'])>1 else None
    for j,t in enumerate(r['trace']):
        target=(t['readout'] or {}).get('teacher')
        if target is None:
            continue
        assert first<=j<first+len(plan['targets']) and target==plan['targets'][j-first]
        assert t['obs']['allowed'] and not t['stopped']
        applied+=1
        clipped+=any(abs(v-z)>study.room.TICK*.501 for v,z in zip(target,t['issued'][1:4]))
        post+=bool(contact and t['i']/30>contact['time'])
    base=ref['contacts'][1]
    def delta(k):
        return 1000*(contact[k]-base[k]) if contact else None
    return dict(audit.metrics(r,ref),requested=len(plan['targets']),applied=applied,
                clipped=clipped,post=post,dv=delta('speed'),dh=delta('rise'),dt=delta('time'))


def load(verify=True):
    groups={k:[] for k in ('original','flex',*study.ROLES)}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(teacher.SCRIPT) as engine:
        for i in range(4):
            rows,path,digest=audit.part(i,study)
            hashes[path]=digest
            for r,(key,ref,donor,role,plan) in zip(rows,study.cases(i),strict=True):
                assert all(r[k]==v for k,v in key.items()) and r['role']==role
                assert r['plan']==plan
                if role==study.ROLES[0]:
                    groups['original'].append(metrics(ref,ref))
                    groups['flex'].append(metrics(donor,ref))
                if role=='public':
                    assert study.solve(**study.opening(r))==plan
                if verify:
                    audit.verify(r,teacher.exchange(engine,plan))
                groups[role].append(metrics(r,ref))
    assert all(len(g)==16 for g in groups.values())
    return groups,hashes


def grade(groups):
    scores,effects=audit.report(groups,{k:['original','flex'] for k in study.ROLES})
    for k,s in scores.items():
        g=groups[k]
        s.update({f:sum(r[f] for r in g) for f in ('requested','applied','clipped','post')})
        for f in ('dv','dh','dt'):
            vals=[r[f] for r in g if r[f] is not None]
            s[f]=median(vals) if vals else None
    priority=[]
    for k in study.ROLES[:-1]:
        d=effects[k]['flex']
        lost={r['seed'] for r in d['records'] if r['triple']<0}
        if d['triple']<=-3 and len(lost)>=2:
            priority.append(k)
    d=effects['public']['original']
    passed=(d['triple']>=3 and d['triple_trim']>0 and d['triple_flex']>0 and d['net']>=0
            and audit.movement(scores['public'],scores['original']))
    return dict(scores=scores,effects=effects,priority=priority,passed=passed)


if __name__=='__main__':
    start=process_time()
    g,hashes=load()
    d=dict(grade(g),groups=g,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('Priority',d['priority'],'imitate',d['passed'])
    print('CPU',process_time()-start)
