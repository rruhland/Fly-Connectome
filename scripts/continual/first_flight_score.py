"""CL735. Recompute optical features before checking control receipts."""
from hashlib import sha256
import json
import math
from statistics import mean
from unittest.mock import patch

from . import first_flight as study, exposure_score as base, pitch_bias_score as prior
from .rising_pair_score import change


def inputs(row):
    obs=study.OpticalDrift()
    marks=iter(row['detections'])
    opening=None
    for j,t in enumerate(row['trace']):
        for _ in t['obs']['samples']:
            obs.observe(next(marks))
        assert study.state(obs)==t['obs']['drift']
        obs.read(t)
        p=t['opening']
        if p:
            if not opening:
                assert t['obs']['allowed'] and t['effect']['n']==0
                assert p['index']+1<=j and p['at']==j/30
                opening=p
            assert opening==p
    assert next(marks,None) is None
    return opening


def detail(row,ref):
    opened=inputs(row)
    delta=change(ref,row)
    if row['role']=='early':
        if delta['write'] is not None:
            assert opened and delta['write']+.5+1.e-8>=opened['at']
    def first(r):
        return next((t['i'] for t in r['trace'] if t['started']),None)
    assert first(row)==first(ref)
    r=base.evaluate(row)
    shaft=[1000*h['outgoing'][1] for h in row['contacts']]
    bias=[math.degrees(c['bias']) for t in row['trace'] if
          (c:=t['effect']['cue']) and 'bias' in c and c['at']==(t['i']+15)/30]
    return dict(r,swap=row['swap'],shaft=shaft,impulse=[b-a for a,b in zip(shaft,shaft[1:])],
                opened=opened is not None,opening_lead_ms=(1000*(row['contacts'][1]['time']+.5-opened['at'])
                if opened and len(row['contacts'])>1 else None),difference=delta,bias_deg=bias,
                changed_early=r['contacts'][:2]!=base_contacts(ref))


def base_contacts(row):
    return [[1000*h['speed'],1000*h['rise'],1000*h['radius'],h['time']] for h in row['contacts'][:2]]


def read():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(study.study.play,'rig_for',study.study.rig_for),study.study.play.engine('first_flight') as engine:
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            rows=study.study.play.read(p)
            assert [(r['seed'],r['mode'],r['role']) for r in rows]==[
                (73501+n,m,k) for n in range(i,8,4) for m in study.MODES for k in study.ROLES]
            for r in rows:
                assert r['swap']==bool(i%2) and r['flex']
                if r['role']=='lead':
                    ref=r
                base.check(r,study.exchange(engine,r['swap']),authorization='verified',
                           frequency=1.27 if r['swap'] else 1.)
                groups[r['role']].append(detail(r,ref))
    return groups,hashes


def summarize(g):
    def height(r,j):
        return r['contacts'][j][1] if len(r['contacts'])>j else 0.
    return dict(prior.summarize(g),onsets=sum(r['opened'] for r in g),
                opening_ms=prior.median([r['opening_lead_ms'] for r in g if r['opening_lead_ms'] is not None]),
                shortfall=mean(max(0,160-height(r,j)) for r in g for j in (1,2,3)))


def contrast(a,b):
    def paired(t):
        return t['active'][1:3]==[True,True]
    records=[]
    for x,y in zip(a,b,strict=True):
        assert (x['seed'],x['mode'])==(y['seed'],y['mode'])
        records.append(dict(seed=x['seed'],mode=x['mode'],pair=int(paired(x))-int(paired(y)),
                            triple=int(prior.streak(x))-int(prior.streak(y)),
                            lost_second=x['active'][1:2]!=[True] and y['active'][1:2]==[True]))
    def delta(part,k):
        return sum(t[k] for t in part)
    seeds=sorted(set(t['seed'] for t in records))
    def trimmed(k):
        return delta(records,k)-max(delta([t for t in records if t['seed']==s],k) for s in seeds)
    return dict(net=delta(records,'pair'),by_view=[delta([t for t in records if t['mode']==m],'pair')
                                                 for m in study.MODES],
                lost_second=delta(records,'lost_second'),pair_trim=trimmed('pair'),
                triple=delta(records,'triple'),triple_trim=trimmed('triple'),records=records)


def main():
    groups,hashes=read()
    scores={k:summarize(g) for k,g in groups.items()}
    views={m:{k:summarize([r for r in g if r['mode']==m]) for k,g in groups.items()} for m in study.MODES}
    effects={k:contrast(groups['both'],g) for k,g in groups.items() if k!='both'}
    a,b=scores['both'],scores['lead']
    e=effects['lead']
    advance=(e['net']>=3 and min(e['by_view'])>0 and e['pair_trim']>0 and e['lost_second']<=1
             and e['triple']>=2 and a['radius4']<=b['radius4'] and not a['early'])
    learn=advance and effects['fixed']['triple']>=2 and effects['fixed']['triple_trim']>0
    x,y=a['motion']['actual'],b['motion']['actual']
    smooth=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.1*y['jerk_per_speed']
            and a['near_end']>b['near_end']-3)
    for k,s in scores.items():
        print(k,s['onsets'],s['active'],s['pair'],s['triple'],s['all_active'],s['fourth'],s['near_end'],
              s['radius4'],[views[m][k]['pair'] for m in study.MODES],s['motion']['actual'])
    print(advance,learn,smooth)
    report=dict(advance=advance,learn=learn,smooth=smooth,scores=scores,views=views,effects=effects,
                groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
