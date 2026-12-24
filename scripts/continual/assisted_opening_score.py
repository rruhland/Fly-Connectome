"""CL778. Score native motion, separating requested and attained changes."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import assisted_opening as teacher, lift_interval_score as audit

sim=teacher.sim


def metrics(r,ref):
    plan=r.get('plan',dict(start=0,targets=[]))
    first=plan['start']
    assert r['trace'][:first]==ref['trace'][:first]
    requests=[t['readout'].get('teacher') if t['readout'] else None for t in r['trace']]
    issued=absent=0
    for i,x in enumerate(requests):
        if x is None:
            continue
        assert first<=i<first+len(plan['targets']) and x==plan['targets'][i-first]
        issued+=1
        absent+=any(abs(v-z)>teacher.room.TICK*.501 for v,z in zip(x,r['trace'][i]['issued'][1:4]))
    a,b=r['contacts'][1],ref['contacts'][1]
    m=audit.metrics(r,ref)
    return dict(m,requested=len(plan['targets']),fulfilled=issued,clipped=absent,
                expected=1000*plan.get('expected',[0.,0.])[1],extra=1000*plan.get('extra',0.),
                dv=1000*(a['speed']-b['speed']),dt=1000*(a['time']-b['time']),
                dh=1000*(a['rise']-b['rise']),post=bool(first and any(
                    i/30-.5>a['time'] and v is not None for i,v in enumerate(requests))))


def load(verify=True):
    groups={k:[] for k in ('original',*teacher.ROLES)}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(teacher.SCRIPT) as engine:
        for part in range(4):
            path=teacher.ROOT/f'part-{part}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            rows=iter(sim.play.read(path))
            for a,b in teacher.original(part):
                groups['original'].append(metrics(a,a))
                for role in teacher.ROLES:
                    r=next(rows)
                    assert r['role']==role and all(r[k]==a[k] for k in ['seed','flex','swap','sign','mode'])
                    if verify:
                        plan=teacher.teacher(a,b,role)
                        assert plan==r['plan']
                        audit.verify(r,teacher.exchange(engine,plan))
                    groups[role].append(metrics(r,a))
            assert next(rows,None) is None
    return groups,hashes


def grade(groups):
    scores={k:dict(audit.summarize(g),
                   **{f:sum(x[f] for x in g) for f in ('requested','fulfilled','clipped','post')},
                   **{f:median(x[f] for x in g) for f in ('extra','expected','dv','dt','dh')})
            for k,g in groups.items()}
    effects={k:audit.paired.contrast(groups['extra_speed'],groups[k]) for k in ('original','hold_speed')}
    passed=(effects['original']['triple']>=3 and effects['hold_speed']['triple']>=2 and
            all(x['triple_trim']>0 and x['net']>=0 for x in effects.values()))
    return dict(scores=scores,effects=effects,passed=passed)


if __name__=='__main__':
    start=process_time()
    groups,hashes=load()
    data=dict(grade(groups),groups=groups,hashes=hashes)
    for k,x in data['scores'].items():
        print(k,x['active'],x['pair'],x['triple'],x['all_active'],x['ends'],
              [x[f] for f in ('requested','fulfilled','clipped','post','extra','expected','dv','dt','dh')])
    print(data['passed'])
    (teacher.ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)
