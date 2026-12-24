"""CL749. Rebuild views and audit the full flight on every start."""
from hashlib import sha256
import json
from . import shaft_control as study, long_offer_score as base, joint_moments_score as audit
from .rising_pair_score import change


def load():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with study.play.engine('shaft_control') as engine:
        for i in range(4):
            path=study.ROOT/f'part-{i}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            rows=iter(study.play.read(path))
            for n in range(i,16,4):
                key=study.conditions(n)
                for role in study.ROLES:
                    r=next(rows)
                    assert r['role']==role and all(r[k]==v for k,v in key.items())
                    if role=='original':
                        original=r
                    assert list(study.shaft_view.estimates(r))==[t['obs']['shaft'] for t in r['trace']]
                    step=study.prior.exchange(engine,r['sign'],r['swap'])
                    base.verify(r,step)
                    a=base.metrics(r)
                    groups[role].append(dict(a,sign=r['sign'],difference=change(original,r)))
            assert next(rows,None) is None
    return groups,hashes


def compare(a,b):
    e=audit.contrast(a,b)
    diffs=[int(x['longest']>=4)-int(y['longest']>=4) for x,y in zip(a,b,strict=True)]
    assert len({r['seed'] for r in a})==len(a)
    return dict(e,four=sum(diffs),trim=sum(diffs)-max(diffs),
                flex=sum(d for d,r in zip(diffs,a) if r['flex']),
                gains=[r['seed'] for d,r in zip(diffs,a) if d>0],
                losses=[r['seed'] for d,r in zip(diffs,a) if d<0])


def main():
    groups,hashes=load()
    scores={k:base.summarize(g) for k,g in groups.items()}
    effects={k:compare(groups['center'],groups[k]) for k in ('original','drift')}
    e,c=effects['original'],effects['drift']
    a,b=scores['center'],scores['original']
    behavior=(e['four']>=3 and c['four']>=2 and min(c['trim'],e['trim'],e['flex'])>0
              and e['lost_second']<=1 and e['pair_losses']<=1)
    x,y=a['motion']['actual'],b['motion']['actual']
    motion=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.10*y['jerk_per_speed']
            and a['terminal_ready']>=b['terminal_ready']-2 and not a['early'])
    for k,s in scores.items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['at_least'],s['best'],
              s['best_seeds'],s['near_end'],s['ends'],s['motion']['actual'])
    for k,r in effects.items():
        print(k,{f:v for f,v in r.items() if f!='records'})
    print(behavior,motion)
    data=dict(behavior=behavior,motion=motion,effects=effects,scores=scores,groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
