"""CL787. Exact reissue and paired accounting against the unchanged CL775 control."""
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import late_authority as study, lift_interval_score as audit, assisted_opening as source

sim=study.sim


def measure(row,ref):
    r=audit.metrics(row,ref)
    changes=[x['readout']['h'] for x in row['trace'] if x['readout'] and any(x['readout'].get('applied',[]))]
    for t in row['trace']:
        if row['role'] in study.ROLES and t['readout']:
            assert all(0<=v<=1 for v in t['readout']['gain'])
    return dict(r,before=(r['difference'].get('motion_lead_ms') or 0)>0,changes=changes)


def load(verify=True):
    groups={k:[] for k in ('gradual',*study.ROLES)}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(study.SCRIPT) as engine:
        for i in range(4):
            rows,path,digest=audit.part(i,study)
            hashes[path]=digest
            pairs=iter(rows)
            for ref,_ in source.original(i):
                groups['gradual'].append(measure(ref,ref))
                for role in study.ROLES:
                    r=next(pairs)
                    assert r['role']==role and all(r[k]==ref[k] for k in ['seed','mode','sign','swap','flex'])
                    if verify:
                        audit.verify(r,engine)
                    groups[role].append(measure(r,ref))
            assert next(pairs,None) is None
    return groups,hashes


def grade(groups):
    tests={k:['gradual'] for k in study.ROLES}
    tests['local']+=['cut','table','coast']
    scores,effects=audit.report(groups,tests)
    checks={}
    for k,g in groups.items():
        changes=[h for r in g for h in r['changes']]
        s=scores[k]
        s.update(changes=len(changes),h_ms=median(changes)/.030 if changes else None,
                 before=sum(r['before'] for r in g))
        if k=='gradual':
            continue
        base=scores['gradual']
        d=effects[k]['gradual']
        wins=len({r['seed'] for r in d['records'] if r['triple']>0})
        motion=audit.movement(s,base)
        passed=(d['triple']>=3 and wins>=2 and d['triple_flex']>0 and d['triple_trim']>0
                and d['net']>=0 and s['immediate']<=base['immediate'] and motion)
        checks[k]=dict(motion=motion,passed=passed)
    learned=checks['local']['passed'] and all(effects['local'][k]['triple_trim']>0 for k in ['table','cut'])
    return dict(scores=scores,effects=effects,checks=checks,learned=learned)


if __name__=='__main__':
    start=process_time()
    g,h=load()
    d=dict(grade(g),groups=g,hashes=h)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['checks'],'learned',d['learned'])
    print('CPU',process_time()-start)
