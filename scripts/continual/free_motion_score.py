"""CL779. Score the inverse in closed loop against the original CL775 control."""
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import free_motion as study, lift_interval_score as audit, assisted_opening as source

sim=study.sim


def load(verify=True):
    groups={k:[] for k in ('original',*study.ROLES)}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(study.SCRIPT) as engine:
        for i in range(4):
            rows,path,hashes_value=audit.part(i,study)
            hashes[path]=hashes_value
            pairs=iter(rows)
            for ref,_ in source.original(i):
                for role in groups:
                    r=ref if role=='original' else next(pairs)
                    if role!='original':
                        assert r['role']==role and all(r[k]==ref[k] for k in ['seed','mode','sign','swap','flex'])
                        if verify:
                            audit.verify(r,engine)
                    reads=[x for x in r['trace'] if x['readout']]
                    learned=[t for t in reads if t['readout'].get('learned')]
                    assert learned==reads[:len(learned)]
                    if role=='all':
                        assert learned==reads
                    if role!='original':
                        assert learned and all(t['obs']['allowed'] for t in learned)
                        j=r['trace'].index(learned[0])
                        assert r['trace'][:j]==ref['trace'][:j]
                    a,b=r['contacts'][1],ref['contacts'][1]
                    groups[role].append(dict(audit.metrics(r,ref),learned=len(learned),reads=len(reads),
                                             dv=1000*(a['speed']-b['speed']),dh=1000*(a['rise']-b['rise'])))
            assert next(pairs,None) is None
    return groups,hashes


def grade(groups):
    scores,effects=audit.report(groups,dict(first=['original','all'],all=['original']))
    checks={}
    for k,g in groups.items():
        scores[k].update(learned=sum(x['learned'] for x in g),reads=sum(x['reads'] for x in g),
                         dv=median(x['dv'] for x in g),dh=median(x['dh'] for x in g))
        if k=='original':
            continue
        d=effects[k]['original']
        motion=audit.movement(scores[k],scores['original'])
        passed=d['triple']>=3 and d['triple_flex']>0 and d['triple_trim']>0 and d['net']>=0 and motion
        checks[k]=dict(motion=motion,passed=passed)
    return dict(scores=scores,effects=effects,checks=checks)


if __name__=='__main__':
    start=process_time()
    groups,hashes=load()
    data=dict(grade(groups),groups=groups,hashes=hashes)
    print(data['checks'])
    (study.ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)
