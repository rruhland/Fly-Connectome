"""CL794. Audit early revisions against a separate public-only estimator."""
from hashlib import sha256
import json
from math import isclose
from statistics import median
from time import process_time
from unittest.mock import patch
from . import early_revision as study, lift_interval_score as audit, rising_evidence as optical

sim=study.sim


def measure(r,b,group,prior):
    t=r['trace'][-1]
    raw=t['initial']
    opening=t['opening']
    new=t['revision']
    role=r['role']
    saved=t['lesson']
    pred=optical.snapshot(r['trace'],0)
    assert r['memory']==((saved['delta'] if saved else prior) if role=='carry' else None)
    if saved:
        assert saved['delta']==max(-2/30,min(2/30,saved['time']-raw['time']))
    at,time=pred.get('velocity',[None,None])
    if new:
        assert role!='plain' and at==new['at'] and isclose(new['time'],time,abs_tol=1.e-10)
        assert at<time and at<pred.get('confirmed',[float('inf')])[0]
        assert isclose(opening['time']-raw['time'],max(-2/30,min(2/30,time-raw['time'])),abs_tol=1.e-10)
    elif role!='plain' and time and time>at:
        change=max(-2/30,min(2/30,time-raw['time']))
        revised=raw['time']+change
        assert change==0 or revised<=at or revised-raw['at']>=14/30 or raw['rise']+change*optical.G/2<=.25
    if role=='fresh':
        for x,y in zip(r['trace'],b['trace'],strict=True):
            if x['revision']:
                break
            assert x['obs']==y['obs'] and x['issued']==y['issued']
    m=audit.metrics(r,b)
    hit=r['contacts'][1]['time'] if len(r['contacts'])>1 else None
    moved=m['difference']['motion']
    lead=None if moved is None or hit is None else 1000*(hit-moved)
    return dict(m,group=group,level=r['level'],offer=r['offer'],prior=prior,
                revised=bool(new),lead=lead,opening_error=None if hit is None or not opening
                else 1000*(opening['time']-.5-hit))


def inputs(row,original=audit.base.flight.inputs):
    # CL735 checks a fixed opening. Use its validator on the original cue
    # while checking revision history here. Motor replay sees the full trace.
    saved=delta=None
    for t in row['trace']:
        if saved is not None and t['opening']!=saved:
            assert delta is None and t['revision'] and t['revision']['at']==(t['i']+15)/30
            assert t['effect']['n']==0
        if delta:
            assert delta==t['revision']
        saved,delta=t['opening'],t['revision']
    return original(dict(row,trace=[dict(t,opening=t['initial']) for t in row['trace']]))


def load(verify=True):
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in groups}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine, \
            sim.play.engine(sim.SCRIPT) as baseline:
        for group in range(4):
            for role in study.ROLES:
                memory=None
                path=study.path(role,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                if role=='plain':
                    base=rows
                elif role=='fresh':
                    fresh=rows
                else:
                    assert rows[0]['trace']==fresh[0]['trace']
                for r,b,(key,level,j) in zip(rows,base,study.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role
                    assert r['level']==level and r['offer']==j and r['trace'][-1]['i']==59
                    if verify:
                        with patch.object(sim.play.desk,'World',study.law(level)), patch.object(audit.base.flight,'inputs',inputs):
                            audit.verify(r,study.exchange(engine,memory))
                            assert r['memory']==engine('save',None)
                            if role=='plain':
                                audit.verify(dict(r,role='gradual'),baseline)
                    if level is None:
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['obs']['allowed'] for t in r['trace']),
                            wrote=any(any(t['issued']) for t in r['trace']),changed=memory!=r['memory']))
                    else:
                        m=measure(r,b,group,memory)
                        groups[role].append(dict(m,switch=j>0 and level!=groups[role][-1]['level']))
                    memory=r['memory']
    return groups,waits,hashes


def med(x):
    return median(x) if x else None


def summarize(g):
    s=audit.summarize(g)
    return dict(s,revised=sum(r['revised'] for r in g),
                moved=sum(r['lead'] is not None and r['lead']>0 for r in g),
                lead=med([r['lead'] for r in g if r['lead'] is not None]),
                error=med([abs(r['opening_error']) for r in g if r['opening_error'] is not None]))


def grade(groups,waits):
    def subset(test):
        part={k:[r for r in g if test(r)] for k,g in groups.items()}
        effects={}
        scores={k:summarize(g) for k,g in part.items()}
        for k,ref in [('fresh','plain'),('carry','plain'),('carry','fresh')]:
            d=audit.paired.contrast(part[k],part[ref])
            d['streams']=[sum(r['triple'] for r,p in zip(d['records'],part[k],strict=True)
                              if p['group']==j) for j in range(4)]
            a,b=scores[k],scores[ref]
            x,y=a['median_post_stop_deg'],b['median_post_stop_deg']
            d['passed']=(d['triple']>=3 and d['triple']>max(d['streams'])
                and sum(v>0 for v in d['streams'])>=2 and d['net']>=0 and audit.movement(a,b)
                and x is not None and y is not None and x<=1.1*y
                and not any(r['allowed'] or r['wrote'] or r['changed'] for r in waits[k]))
            effects[k+'_'+ref]=d
        return dict(scores=scores,effects=effects)
    full=subset(lambda r:True)
    eff=full['effects']
    return dict(full=full,switch=subset(lambda r:r['switch']),repeat=subset(lambda r:r['offer'] and not r['switch']),
                advance=dict(fresh=eff['fresh_plain']['passed'],
                             carry=eff['carry_plain']['passed'] and eff['carry_fresh']['passed']))


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    result=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for k,s in result['full']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['ends'],s['revised'],s['moved'],s['error'])
    print('Advance',result['advance'],'CPU',process_time()-start)
