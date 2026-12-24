"""CL904. Check each movement proposal by an independent covariance solve."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import table_rhythm as study, motion_prior_score as dense
from .table_rhythm import ROOT, ROLES, run, verify, motion_prior, audit


def compare(a,b,effect,waits):
    return dict(smoother=a['reversals_per_s']<=.9*b['reversals_per_s'] and
                a['motion']['actual']['jerk_per_speed']<=b['motion']['actual']['jerk_per_speed'],
                retained=all(a[k]>=b[k] for k in ('pair','triple','all_active','target_hits'))
                and effect['pair_losses']<=1,
                permission=not a['early'] and not effect['new_misses']
                and not any(x['allowed'] or x['wrote'] for x in waits))


def main():
    start=process_time()
    files={Path(__file__),Path(dense.__file__),Path(motion_prior.__file__),motion_prior.PRIOR,
           motion_prior.donor.source.DONOR}
    prior=json.loads(motion_prior.PRIOR.read_text())
    assert prior==motion_prior.train()
    chrono=motion_prior.prior(np.array(prior['lags']),'temporal')
    lags=dict(table=chrono,short=np.stack([np.eye(3)*chrono[1,0,0]**i for i in range(len(chrono))]))
    old=audit.load(run.ROOT/'results.json', files)
    groups,waits=({k:[] for k in ROLES} for _ in range(2))
    counts={k:0 for k in ROLES}
    changed={k:[] for k in ROLES}
    cpu=0.
    for g in range(4):
        batch=audit.load(study.path(g),files)
        cpu+=batch['cpu']
        base={r['seed']:r for r in audit.load(run.path(g), files)['rows'] if r['role']=='cold'}
        assert len(batch['rows'])==8
        for r in batch['rows']:
            role=r['role']
            counts[role]+=dense.validate(r,lags[role])
            other=base[r['seed']]
            assert r['prefix']==other['prefix']
            for a,b in zip(r['trace'],other['trace'],strict=True):
                assert a['obs']==b['obs'] and a['measured']==b['measured']
                if a['issued']!=b['issued']:
                    assert a['readout']['initial']==b['readout']['change']
                    changed[role].append(r['seed'])
                    break
            (groups if r['level'] is not None else waits)[role].append(r['metrics'])
    for d,k in ((groups,'groups'),(waits,'waits')):
        d['cold']=old[k]['cold']
        for role in ROLES:
            assert [r['seed'] for r in d[role]]==[r['seed'] for r in d['cold']]
    result={}
    scores={k:verify.panel_score.summary(g) for k,g in groups.items()}
    effects={k:verify.comparison(groups[k],groups['cold']) for k in ROLES}
    effects['longer']=verify.comparison(groups['table'],groups['short'])
    checks={k:compare(scores[k],scores['cold'],effects[k],waits[k]) for k in ROLES}
    timing={str(lag):{k:[sum(sum(r['active']) for r in rows if r['group']%2==lag),
                         sum(r['triple'] for r in rows if r['group']%2==lag)]
                     for k,rows in groups.items()} for lag in (0,1)}
    result.update(scores=scores,checks=checks,counts=counts,changed=changed,timing=timing,
                  groups=groups,waits=waits,effects=effects,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,a in scores.items():
        print(k,a['active'],a['pair'],a['triple'],a['all_active'],a['target_hits'],a['ends'],
              a['reversals_per_s'],a['motion']['actual']['jerk_per_speed'])
    print(checks,counts,timing)


if __name__=='__main__':
    main()
