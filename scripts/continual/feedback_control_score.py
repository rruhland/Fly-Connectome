"""CL777. Verify observed feedback, state restoration and paired gains after acquisition."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import feedback_control as study, lift_interval_score as audit

sim=study.sim


def load(verify):
    groups={k:[] for k in study.ROLES}
    hashes={}
    with sim.play.engine(study.SCRIPT) as engine,sim.play.engine(sim.SCRIPT) as baseline, \
            patch.object(sim.motor.long_offer,'LAST',59):
        for group in range(4):
            for role in study.ROLES:
                path=study.path(role,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                memory=None
                rows=sim.play.read(path)
                assert len(rows)==6
                for j,r in enumerate(rows):
                    key,law=study.plan(group,j)
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role and r['level']==law
                    assert r['trace'][-1]['i']==59
                    if verify:
                        with patch.object(sim.play.desk,'World',sim.change.law(law)):
                            audit.verify(r,study.exchange(engine,memory))
                            if role=='plain':
                                audit.verify(dict(r,role='gradual'),baseline)
                        assert r['memory']==engine('save',None)
                    if role=='snapshot' and j>=2:
                        assert memory==r['memory']
                    memory=r['memory']
                    if role=='snapshot' and j<2:
                        a=groups['carry'][6*group+j]
                        assert a['trace']==r['trace'] and memory==a['memory']
                    if role=='reset' and not j:
                        assert groups['carry'][6*group]['trace']==r['trace']
                    groups[role].append(r)
    return groups,hashes


def measure(r,base,i):
    m=audit.metrics(r,base)
    notes=[t['feedback'] for t in r['trace']]
    events=[f['event'] for f in notes if f['event']]
    return dict(m,group=i//6,offer=i%6,level=r['level'],events=len(events),
                examples=sum(f['examples'] for f in notes),labels=sum(f['labels'] for f in notes),
                applied=sum(any(e['applied']) for e in events),opening=sum(
                    bool(e['n']==0 and any(e['applied'])) for e in events))


def summarize(rows):
    v=audit.summarize(rows)
    delays=[r['difference'].get('motion_lead_ms') for r in rows]
    leads=[l for l in delays if l is not None]
    return dict(v,changed=len(leads),lead_ms=median(leads) if leads else None,
                before=sum(l>0 for l in leads),
                flexible=sum(r['triple'] and r['flex'] for r in rows),
                curve=[sum(r['triple'] for r in rows if r['offer']==j) for j in range(6)],
                **{k:sum(r[k] for r in rows) for k in ('events','examples','labels','applied','opening')})


def evaluate(rows):
    scores={k:summarize(g) for k,g in rows.items()}
    effects={}
    for k,g in rows.items():
        if k=='carry':
            continue
        d=audit.paired.contrast(rows['carry'],g)
        d['streams']=[sum(t['triple'] for t,r in zip(d['records'],g) if r['group']==i) for i in range(4)]
        effects[k]=d
    return dict(scores=scores,effects=effects)


def report(groups):
    metrics={k:[measure(r,groups['plain'][i],i) for i,r in enumerate(rows)] for k,rows in groups.items()}
    assert len(set(r['seed'] for r in metrics['carry']))==24
    def subset(f):
        return evaluate({k:[v for v in g if f(v)] for k,g in metrics.items()})
    early=subset(lambda r:r['offer']<2)
    later=subset(lambda r:r['offer']>=2)
    full=evaluate(metrics)
    effects=later['effects']
    b=effects['plain']
    s=later['scores']
    passed=(b['triple']>=3 and b['triple_flex']>0 and b['net']>=0 and b['pair_losses']<=2
            and audit.movement(s['carry'],s['plain']) and not full['scores']['carry']['early']
            and all(v['triple_trim']>0 and sum(y>0 for y in v['streams'])>=2 for v in effects.values()))
    return dict(passed=passed,early=early,later=later,full=full,metrics=metrics)


if __name__=='__main__':
    start=process_time()
    groups,hashes=load(True)
    result=dict(report(groups),hashes=hashes)
    print('advance',result['passed'])
    for k,s in result['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['ends'],s['applied'],s['before'])
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)
