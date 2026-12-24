"""CL751. Audit full fresh trajectories including long holds."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from statistics import median
from unittest.mock import patch
from . import shaft_repeat as study, shaft_control_score as audit, long_offer_score as base

old=study.study


def part(i):
    path=study.ROOT/f'part-{i}.json.gz'
    groups={k:[] for k in old.ROLES}
    with patch.object(old.long_offer,'LAST',study.complete_offer.LAST),old.play.engine('shaft_control') as engine:
        rows=iter(old.play.read(path))
        for n in range(i,24,4):
            key=study.conditions(n)
            for role in old.ROLES:
                row=next(rows)
                assert row['role']==role and all(row[k]==v for k,v in key.items())
                if role=='original':
                    ref=row
                assert list(old.shaft_view.estimates(row))==[t['obs']['shaft'] for t in row['trace']]
                step=old.prior.exchange(engine,row['sign'],row['swap'])
                base.verify(row,step)
                g=base.metrics(row)
                groups[role].append(dict(g,swap=row['swap'],sign=row['sign'],difference=audit.change(ref,row)))
        assert next(rows,None) is None
    return groups,str(path),sha256(path.read_bytes()).hexdigest()


def compare(a,b):
    effect=audit.compare(a,b)
    delta=[sum(x['active'])-sum(y['active']) for x,y in zip(a,b,strict=True)]
    wins=[int(x['longest']>=8)-int(y['longest']>=8) for x,y in zip(a,b,strict=True)]
    best=delta.index(max(delta))
    return dict(effect,total=sum(delta),total_trim=sum(delta)-max(delta),outlier=a[best]['seed'],
                eight=sum(wins),eight_flex=sum(d for r,d in zip(a,wins) if r['flex']),
                eight_rigid=sum(d for r,d in zip(a,wins) if not r['flex']),
                eight_wins=[r['seed'] for r,d in zip(a,wins) if d>0],
                eight_losses=[r['seed'] for r,d in zip(a,wins) if d<0],
                remaining_wins=sum(k!=best and w>0 for k,w in enumerate(wins)))


def summarize(g):
    return dict(base.summarize(g),median_run=median(r['longest'] for r in g),
                immediate=sum(not r['longest'] for r in g),
                reversals_per_s=median(r['actual']['reversals']/r['actual']['active_s'] for r in g
                                       if r['actual']['active_s']>0),
                target_hits=sum(ok and abs(h[1]-160)<=20 for r in g for h,ok in zip(r['contacts'],r['active'])))


def main():
    hashes={}
    groups={k:[] for k in old.ROLES}
    with ProcessPoolExecutor(4) as workers:
        for sub,path,digest in workers.map(part,range(4)):
            hashes[path]=digest
            for k,g in groups.items():
                g.extend(sub[k])
    scores={k:summarize(g) for k,g in groups.items()}
    effects={k:compare(groups['center'],groups[k]) for k in ('drift','original')}
    e,d=effects['original'],effects['drift']
    a,b=scores['center'],scores['original']
    behavior=(e['eight']>=3 and d['eight']>=2 and min(e['eight_flex'],e['eight_rigid'])>0 and
              min(e['remaining_wins'],d['remaining_wins'])>=2 and min(e['total_trim'],d['total_trim'])>0
              and b['active'][1]-a['active'][1]<=1 and e['pair_losses']<=1 and not a['early'])
    motion=(a['reversals_per_s']<=b['reversals_per_s']*1.10 and
            a['motion']['actual']['jerk_per_speed']<=b['motion']['actual']['jerk_per_speed']*1.10
            and a['terminal_ready']>=b['terminal_ready']-2)
    for k,s in scores.items():
        print(k,{f:s[f] for f in ('at_least','misses','pair','triple','best','best_seeds','all_active',
                                   'target_hits','ends','terminal_ready','median_run','reversals_per_s')},
              s['motion']['actual'])
    for k,v in effects.items():
        print(k,{f:y for f,y in v.items() if f!='records'})
    print('Replication and motion',behavior,motion)
    data=dict(behavior=behavior,motion=motion,scores=scores,effects=effects,hashes=hashes,groups=groups)
    (study.ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
