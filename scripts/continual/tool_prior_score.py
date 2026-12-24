"""CL759. Audit the arithmetic of the prior and subsequent updates separately."""
import json
from . import tool_prior as study,lift_interval_score as audit


def passes(e):
    return e['net']>=2 and e['pair_trim']>0 and e['triple']>=1


def main():
    groups,hashes=audit.load(study)
    scores,effects=audit.report(groups,dict(online=['drift','mean','fresh','broken'],
                                          mean=['drift'],fresh=['drift']))
    checks={}
    for k in ['mean','online','fresh']:
        e=effects[k]['drift']
        checks[k]=dict(behavior=e['net']>=3 and e['triple']>=2 and min(e['pair_trim'],e['triple_trim'],
                       e['pair_flex'])>0 and e['pair_losses']<=2 and not scores[k]['early'],
                       motion=audit.movement(scores[k],scores['drift']))
    checks['learning']=all(passes(effects['online'][k]) for k in ['mean','broken'])
    checks['transfer']=passes(effects['online']['fresh'])
    print(checks)
    result=dict(groups=groups,checks=checks,scores=scores,effects=effects,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
