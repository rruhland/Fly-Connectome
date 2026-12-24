"""CL786. Verify common trajectories through the intervened collision."""
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import launch_components as study, lift_interval_score as audit

sim,teacher=study.sim,study.teacher


def measure(r,src,donor):
    a,b,d=(x['contacts'][1] for x in (src,r,donor))
    assert r['contacts'][0]==src['contacts'][0]
    assert all(a[k]==b[k] for k in ('time','speed','radius','z'))
    role=r['condition']
    x=a['outgoing'][:2] if role=='vertical' else d['outgoing'][:2]
    z=a['outgoing'][2] if role=='horizontal' else d['outgoing'][2]
    assert b['outgoing']==[*x,z]
    cutoff=a['time']
    def marks(row):
        return [p for p in row['detections'] if p['gate']['read']<=cutoff]
    assert marks(src)==marks(r)
    assert all(s==t for s,t in zip(src['trace'],r['trace'],strict=True) if t['i']/30<=cutoff)
    # Equal velocities leave the entire trajectory unchanged. A world
    # intervention can change the ball path even with unchanged writes.
    if a['outgoing']==b['outgoing']:
        assert src['trace']==r['trace'] and src['contacts']==r['contacts']
    def changed(field):
        return next((1000*(t['i']/30-cutoff) for s,t in zip(src['trace'],r['trace'],strict=True)
                     if s[field]!=t[field]),None)
    detail=audit.metrics(r,r)
    del detail['difference']
    return dict(detail,
                obs=changed('obs'),write_ms=changed('issued'),motion_ms=changed('measured'),
                changed=a['outgoing']!=b['outgoing'],dh=1000*(b['rise']-a['rise']),
                timing=1000*(a['time']-d['time']))


def load(verify=True):
    groups={k:[] for k in ('aim','response','flex',*study.ROLES)}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(teacher.SCRIPT) as engine:
        for i in range(4):
            rows,path,digest=audit.part(i,study)
            hashes[path]=digest
            for r,(key,src,donor,role) in zip(rows,study.cases(i),strict=True):
                assert all(r[k]==v for k,v in key.items()) and r['condition']==role and r['role']==src['role']
                if role in ('horizontal','response_velocity'):
                    groups[src['role']].append(audit.metrics(src,src))
                    if role=='horizontal':
                        groups['flex'].append(audit.metrics(donor,donor))
                if verify:
                    with patch.object(sim.play.desk,'World',study.law(role,donor['contacts'][1]['outgoing'])):
                        audit.verify(r,teacher.exchange(engine,src['plan']))
                groups[role].append(measure(r,src,donor))
    assert all(len(g)==16 for g in groups.values())
    return groups,hashes


def grade(groups):
    scores={k:audit.summarize(g) for k,g in groups.items()}
    effects={}
    for k in study.ROLES:
        g=groups[k]
        src='response' if k=='response_velocity' else 'aim'
        e=audit.paired.contrast(g,groups[src])
        rescued=[[x['seed'],x['flex']] for x,y,z in zip(g,groups[src],groups['flex'],strict=True)
                 if x['triple'] and not y['triple'] and z['triple']]
        effects[k]=dict(e,rescued=rescued,passed=len(rescued)>=3 and e['triple_trim']>0)
        s=scores[k]
        s['changed']=sum(x['changed'] for x in g)
        for f in ('obs','write_ms','motion_ms','dh','timing'):
            values=[r[f] for r in g if r[f] is not None]
            s[f]=dict(n=len(values),median=median(values) if values else None)
    return dict(scores=scores,effects=effects)


if __name__=='__main__':
    start=process_time()
    g,h=load()
    d=dict(grade(g),groups=g,hashes=h)
    for k,r in d['effects'].items():
        print(k,r['rescued'],r['triple_wins'],r['triple_losses'],r['passed'])
    (study.ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)
