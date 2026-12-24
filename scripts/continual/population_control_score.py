"""CL771. Verify serialized histories, baseline commands, and every native contact."""
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import population_control as sim, lift_interval_score as audit

s=sim.study


def originals(engine):
    base={}
    hashes=json.loads((sim.old.ROOT/'results.json').read_text())['hashes']
    for i in range(4):
        rows,path,h=audit.part(i,sim.old)
        assert h==hashes[path]
        for r in rows:
            if r['role']!='gradual':
                continue
            step=s.motor.prior.exchange(engine,r['sign'],r['swap'])
            for t in r['trace']:
                out=step('reset' if t['i']==-15 else None,t['obs'])
                for k in ('issued','measured','started','stopped'):
                    assert out[k]==t[k]
            base[r['seed'],r['flex']]=r
    assert len(base)==16
    return base


def verify(engine,role,flex,hashes):
    path=sim.path(role,flex)
    hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
    rows=s.play.read(path)
    assert len(rows)==8
    memory=None
    for n,row in enumerate(rows):
        assert row['role']==role and all(row[k]==v for k,v in sim.old.conditions(n,flex).items())
        audit.verify(row,sim.exchange(engine,memory))
        memory=engine('save',None)
        assert memory==row['memory']
    return rows


def metrics(row,base):
    m=audit.metrics(row,base)
    active=[x for x in row['trace'] if x.get('readout')]
    return dict(m,limit=sum(any(abs(v)>=34*360/4096 for v in p['issued'][1:4]) for p in active),
                calls=len(active))


def summarize(g):
    r=audit.summarize(g)
    def counts(group):
        return [sum(x['active'][1:3]==[True]*2 for x in group),sum(x['triple'] for x in group)]
    return dict(r,limits=sum(x['limit'] for x in g),calls=sum(x['calls'] for x in g),
                before=sum((x['difference'].get('motion_lead_ms') or 0)>0 for x in g),
                pairs_curve=[counts([x for x in g if x['seed']==j]) for j in range(76901,76909)],
                later=counts([x for x in g if x['seed']>76901]),
                through_flex=sum(x['triple'] and x['flex'] for x in g))


def grade(scores,d):
    reset=d['reset']
    x,b=scores['carry'],scores['reset']
    behavior=(reset['triple']>=3 and 0<reset['triple_flex']<reset['triple'] and reset['net']>=0
              and reset['pair_losses']<=2 and reset['triple_trim']>0 and audit.movement(x,b))
    update=(all(d[k]['triple_trim']>0 for k in ('fixed','rotate','cold','table'))
            and d['iso']['triple']>0)
    return dict(behavior=behavior,learning=behavior and update)


def main():
    start=process_time()
    hashes={}
    with patch.object(s.play.desk,'World',s.change.law(.70)),patch.object(s.motor.long_offer,'LAST',59), \
            s.play.engine(sim.SCRIPT) as engine:
        base=originals(engine)
        records={'reset':[base[k] for k in sorted(base)]}
        for role in sim.ROLES:
            records[role]=sorted([r for f in (False,True) for r in verify(engine,role,f,hashes)],
                                 key=lambda r:(r['seed'],r['flex']))
    groups={k:[metrics(r,base[r['seed'],r['flex']]) for r in rows] for k,rows in records.items()}
    scores={k:summarize(g) for k,g in groups.items()}
    effects={k:audit.paired.contrast(groups['carry'],g) for k,g in groups.items() if k!='carry'}
    changes={k:[audit.change(x,y) for x,y in zip(records['carry'],v,strict=True)] for k,v in records.items()
             if k!='carry'}
    checks=grade(scores,effects)
    print(checks)
    for k,x in scores.items():
        print(k,x['active'],x['pair'],x['triple'],x['through_flex'],x['all_active'],x['terminal_ready'],
              x['before'],x['ends'],x['later'])
    result=dict(scores=scores,checks=checks,groups=groups,changes=changes,effects=effects,hashes=hashes)
    (sim.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
