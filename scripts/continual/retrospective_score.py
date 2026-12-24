"""CL785. Recompute saved updates, motion, collision paths and interruptions."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import retrospective as study, lift_interval_score as audit

sim=study.sim


def measure(r,base,group):
    m=audit.metrics(r,base)
    idx=[t['credit'] for t in r['trace']]
    updates=[u for t in idx for u in t['updates']]
    changed=[j for j,v in enumerate(idx) if any(v.get('applied',[]))]
    for j,t in enumerate(idx):
        for u in t['updates']:
            assert u['start']<u['time'] and u['time']+.5<=j
        assert all(abs(x)<=2*360/4096 for x in t.get('applied',[]))
    if r['offer']==0:
        first=next((j for j,t in enumerate(idx) if t['updates']),len(idx))
        assert all(a['issued']==b['issued'] and a['obs']==b['obs'] and a['measured']==b['measured']
                   for a,b in zip(r['trace'][:first],base['trace'][:first],strict=True))
    def errors(k):
        return median(abs(u['error'][k]) for u in updates) if updates else None
    lead=m['difference'].get('motion_lead_ms')
    return dict(m,updates=len(updates),applied=len(changed),pitch_mae=errors(0),speed_mae=errors(1),
                group=group,offer=r['offer'],before=lead is not None and lead>0)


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
                for r,b,(key,level,j) in zip(rows,base,study.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role
                    assert r['level']==level and r['offer']==j and r['trace'][-1]['i']==59
                    if verify:
                        with patch.object(sim.play.desk,'World',study.law(level)):
                            audit.verify(r,study.exchange(engine,memory))
                            assert r['memory']==engine('save',None)
                            if role=='plain':
                                # The new wrapper logs its post-bound residual rather
                                # than the raw readout. Check the untouched actions.
                                step=sim.motor.prior.exchange(baseline,r['sign'],r['swap'])
                                for t in r['trace']:
                                    out=step('gradual' if t['i']==-15 else None,t['obs'])
                                    assert out['issued']==t['issued'] and out['measured']==t['measured']
                    previous=memory['n'] if memory else 0
                    memory=r['memory']
                    if level is None:
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['obs']['allowed'] for t in r['trace']),
                            wrote=any(any(t['issued']) for t in r['trace']),updates=memory['n']-previous))
                    else:
                        m=measure(r,b,group)
                        assert memory['n']==previous+(m['updates'] if role!='plain' else 0)
                        groups[role].append(m)
    return groups,waits,hashes


def summarize(g):
    s=audit.summarize(g)
    s.update({k:sum(r[k] for r in g) for k in ('updates','applied','before')})
    s.update({k:median(r[k] for r in g if r[k] is not None) for k in ('pitch_mae','speed_mae')})
    return dict(s,flexible=sum(r['triple'] and r['flex'] for r in g),
                curve=[sum(r['triple'] for r in g if r['offer']==j) for j in range(6)])


def grade(groups,waits):
    def subset(test):
        part={k:[r for r in g if test(r['offer'])] for k,g in groups.items()}
        effects={}
        for k in ('plain','shift'):
            d=audit.paired.contrast(part['carry'],part[k])
            d['streams']=[sum(r['triple'] for r,p in zip(d['records'],part[k],strict=True)
                              if p['group']==j) for j in range(4)]
            effects[k]=d
        return dict(scores={k:summarize(g) for k,g in part.items()},effects=effects)
    initial=subset(lambda i:i<2)
    later=subset(lambda i:i>=2)
    full=subset(lambda i:True)
    effects=later['effects']
    p=effects['plain']
    s=later['scores']
    passed=(p['triple']>=3 and p['triple_flex']>0 and p['net']>=0
            and all(d['triple_trim']>0 and sum(v>0 for v in d['streams'])>=2 for d in effects.values())
            and audit.movement(s['carry'],s['plain']) and not full['scores']['carry']['early']
            and not any(r['allowed'] or r['wrote'] or r['updates'] for r in waits['carry']))
    return dict(initial=initial,later=later,full=full,passed=passed)


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    result=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for k,s in result['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['ends'],s['applied'],s['before'])
    print('Advance',result['passed'],'CPU',process_time()-start)
