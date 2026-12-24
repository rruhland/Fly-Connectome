"""CL769. Audit reference position statistics under the fixed restitution switch."""
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import reference_motion as study, lift_interval_score as audit


def gate(s,base,d):
    seeds=set(r['seed'] for r in d['records'] if r['triple']>0)
    return (d['triple']>=3 and len(seeds)>=2 and d['triple_flex']>0
            and d['net']>=0 and d['pair_losses']<=2 and audit.movement(s,base))


def main():
    start=process_time()
    env=study.study
    with patch.object(env.play.desk,'World',env.change.law(.70)):
        groups,hashes=audit.load(study)
    scores,effects=audit.report(groups,dict(finite=['gradual','contract'],contract=['gradual']))
    counts={k:[] for k in groups}
    for i in range(4):
        for row in audit.part(i,study)[0]:
            calls=[p for p in row['trace'] if p.get('readout')]
            limit=34*360/4096
            upper=sum(min(p['issued'][1:4])<=-limit for p in calls)
            lower=sum(max(p['issued'][1:4])>=limit for p in calls)
            counts[row['role']].append(dict(seed=row['seed'],flex=row['flex'],n=len(calls),
                upper=upper,lower=lower,events=row['trace'][-1]['events']))
    for k,g in groups.items():
        delays=[1000*(r['contacts'][2][-1]-r['difference']['motion']) for r in g
                if len(r['contacts'])>=3 and r['difference']['motion'] is not None]
        scores[k].update(changed=len(delays),before=sum(v>0 for v in delays),
                         lead=median(delays) if delays else None,
                         limits={f:sum(r[f] for r in counts[k]) for f in ('n','upper','lower','events')})
    checks={k:gate(scores[k],scores['gradual'],effects[k]['gradual']) for k in effects}
    checks['finite'] &= effects['finite']['contract']['triple']>0
    print(checks)
    data=dict(groups=groups,hashes=hashes,scores=scores,effects=effects,checks=checks,counts=counts)
    (study.ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
