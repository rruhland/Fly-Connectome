"""CL845. Recompute chronological beliefs and verify every recorded policy action."""
from hashlib import sha256
import json
from time import process_time
import numpy as np
from . import clock_replication as study

audit=study.prior.audit
RESULT=study.ROOT/'results.json'


def errors(history):
    def means(rows):
        return {k:float(np.mean([abs(r[k]-age) for r,age in rows]))
                for k in (*study.ROLES,'shifted','rigid')}
    rows=[(r,study.AGES[i//4]) for i,r in enumerate(history['predictions'])]
    return dict(release=means([r for i,r in enumerate(rows) if i%4!=3]),
                waits=means(rows[3::4]),first=means(rows[::4]),
                group=[means(rows[i:i+3]) for i in range(0,len(rows),4)])


def grade(groups,waits,mae):
    scores={k:audit.panel_score.summary(g) for k,g in groups.items()}
    effects={k:{b:audit.comparison(groups[k],groups[b]) for b in ('body','constant','local','frozen') if k!=b}
             for k in ('local','carry')}
    def common(k,b):
        s,u=scores[k],scores[b]
        return dict(permission=not effects[k][b]['new_misses'] and not s['early'] and
                    not any(r['allowed'] or r['wrote'] for r in waits[k]),
                    band=s['target_hits']>=u['target_hits'],motion=audit.audit.movement(s,u))
    tests={}
    for role in effects:
        b,c=effects[role]['body'],effects[role]['constant']
        tests[role]=dict(original=min(b['net'],b['triple'])>=2 and min(b['pair_trim'],b['triple_trim'])>0,
                         losses=max(b['pair_losses'],b['triple_losses'])<=1,
                         constant=min(c['net'],c['triple'])>=0 and max(c['net'],c['triple'])>0,
                         error=mae[role]<mae['constant'])
        for ref in ('body','constant'):
            tests[role].update({ref+'_'+k:v for k,v in common(role,ref).items()})
    e,f=effects['carry']['local'],effects['carry']['frozen']
    memory=mae['carry']<mae['local'] and min(e['net'],e['triple'])>0 and max(e['pair_losses'],e['triple_losses'])==0
    pitch=dict(pair=f['net']>=2,triple=f['triple']>0,protected=max(f['pair_losses'],f['triple_losses'])==0,
               **common('carry','frozen'))
    return dict(scores=scores,effects=effects,tests=tests,passed={k:all(v.values()) for k,v in tests.items()},
                memory=memory,pitch=pitch,pitch_pass=all(pitch.values()))


def check_history(history):
    assert len(history['records'])==len(history['predictions'])==16
    assert [r['seed'] for r in history['records']]==list(range(84501,84517))
    for x,y in zip(history['predictions'],study.infer(history['records']),strict=True):
        for k in y:
            np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1.e-10)
    return errors(history)


def verify():
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in study.ROLES}
    files=[study.CAL,study.SOURCE,study.captures.BANK,*[study.path(g) for g in study.SETTINGS]]
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in files}
    mae=check_history(study.sim.play.read(study.CAL))
    for g in study.SETTINGS:
        with study.replay(g) as (engine,cases):
            for row,args in zip(study.sim.play.read(study.path(g)),cases,strict=True):
                role=row['role']
                view,info=study.prior.verify(row,*args,study.panel.policy(engine,role))
                if role=='body':
                    base=row
                assert row['prefix']==base['prefix'] and base['seed']==row['seed']
                changed=None
                for t,b in zip(row['trace'],base['trace'],strict=True):
                    assert t['measured']==b['measured'] and t['obs']==b['obs']
                    if t['issued']!=b['issued']:
                        changed=t['i']
                        break
                if row['level'] is None:
                    waits[role].append(dict(seed=view['seed'],allowed=any(t['started'] for t in view['trace']),
                                            wrote=any(any(t['issued']) for t in view['trace']),**info))
                else:
                    m=audit.panel_score.metrics(view)
                    m['motion']=study.prior.measured_motion(view)
                    groups[role].append(dict(m,group=g,offer=row['offer'],first_change=changed,**info))
    for rows in groups.values():
        assert all(x['gate']==y['gate'] for x,y in zip(rows,groups['body'],strict=True))
    return dict(grade(groups,waits,mae['release']),groups=groups,waits=waits,errors=mae,hashes=hashes)


if __name__=='__main__':
    start=process_time()
    data=verify()
    RESULT.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['tests'],data['memory'],data['pitch'],'CPU',process_time()-start)
