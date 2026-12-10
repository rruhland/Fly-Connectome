"""Matched physical-arrival and paid-retention accounting for the sealed TT521 course."""
from collections import Counter

import numpy as np

from . import tt521_full_streaks as F
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes


def compare(a,b):
    out=[]
    for point_a,point_b in zip(a['points'],b['points']):
        if point_a['card']!=point_b['card'] or point_a['shot']!=point_b['shot']:
            raise ValueError('Matched stream changed its assigned opening')
        offers_a,offers_b=[r['placements']['delivered'] for r in (point_a,point_b)]
        labels_a,labels_b=[rally_outcomes(r['events']) for r in (point_a,point_b)]
        exact=[]
        for i,(oa,ob) in enumerate(zip(offers_a,offers_b)):
            if oa['near_bounce'] is None or ob['near_bounce'] is None:
                break
            ha,hb=arrival(point_a['events'],oa),arrival(point_b['events'],ob)
            if ha!=hb:
                break
            x,y=labels_a[i],labels_b[i]
            exact.append(dict(leg=i,incoming_sha256=ha,legal=[x['legal'],y['legal']],
                              powered=[x['powered'],y['powered']],
                              touch=[oa['near_contact'] is not None,ob['near_contact'] is not None]))
        first=[]
        for r,offers in ((point_a,offers_a),(point_b,offers_b)):
            first.append(None if not offers or offers[0]['near_bounce'] is None else arrival(r['events'],offers[0]))
        delta=next((i for i,(u,v) in enumerate(zip(point_a['actions'],point_b['actions']))
                    if u!=v),None)
        out.append(dict(point_index=point_a['point_index'],release=point_a['card']['id'],
                        same_first_legal_incoming=first[0] is not None and first[0]==first[1],
                        both_no_first_legal_incoming=first==[None,None],first_incoming=first,
                        first_different_command=delta,exact_common_prefix_offers=exact))
    return out


def main():
    p=F.check();r=F.report(p)
    if not r['complete']:
        raise ValueError('Finish the unchanged full sixteen before final analysis')
    rows=[];counts={role:Counter() for role in ('coupled','shadow')}
    for i,c in enumerate(p['assessment']):
        tapes={role:_read(F.ROOT/f'streak-{i:02d}-{role}.json.gz') for role in F.ROLES}
        pair={role:compare(tapes['stock'],tapes[role]) for role in ('coupled','shadow')}
        for role,points in pair.items():
            for point in points:
                counts[role]['matched_points']+=1
                counts[role]['matched_first']+=point['same_first_legal_incoming']
                counts[role]['both_no_first']+=point['both_no_first_legal_incoming']
                for o in point['exact_common_prefix_offers']:
                    counts[role][f"legal_{int(o['legal'][0])}_{int(o['legal'][1])}"]+=1
        scores={role:tapes[role]['returns'] for role in F.ROLES}
        rows.append(dict(index=i,id=c['id'],width=c['exposure'],returns=scores,
                         paired_physical_arrivals=pair,
                         full_stream_sha256={role:_hash(F.ROOT/f'streak-{i:02d}-{role}.json.gz') for role in F.ROLES}))
    groups={};paired={}
    for width in ('all','compact','lateral'):
        rs=[z for z in rows if width=='all' or z['width']==width]
        groups[width]={role:dict(n=len(rs),total=sum(z['returns'][role] for z in rs),
             median=float(np.median([z['returns'][role] for z in rs])),
             zeros=sum(z['returns'][role]==0 for z in rs)) for role in F.ROLES}
        paired[width]={}
        for role in ('coupled','shadow'):
            delta=[z['returns'][role]-z['returns']['stock'] for z in rs]
            paired[width][role]=dict(delta=delta,gains=sum(x>0 for x in delta),
                losses=sum(x<0 for x in delta),ties=sum(x==0 for x in delta),
                median_delta=float(np.median(delta)),mean_delta=float(np.mean(delta)))
    cost={}
    for role in F.ROLES:
        points=[q for i in range(16) for q in _read(F.ROOT/f'streak-{i:02d}-{role}.json.gz')['points']]
        controls=sum(len(q['actions']) for q in points)
        cost[role]=dict(points=len(points),controls=controls,
            cpu_s=sum(q['cpu_s'] for q in points),wall_s=sum(q['wall_s'] for q in points),
            actor_cpu_s=sum(q['actor_cpu_s'] for q in points),
            cpu_ms_per_control=1000.*sum(q['cpu_s'] for q in points)/controls,
            activations=sum(len(q['starts']) for q in points),
            legal=sum(v['legal'] for q in points for v in rally_outcomes(q['events'])),
            powered=sum(v['powered'] for q in points for v in rally_outcomes(q['events'])))
    out=dict(protocol_sha256=_hash(F.PLAN),complete=True,groups=groups,paired_streak_difference=paired,rows=rows,
             exact_common_incoming_counts={k:dict(v) for k,v in counts.items()},cost=cost,
             limitation='Whole-streak counts include all actual earned continuations. Same-ball causal gains/losses '
                        'use only exact physical incoming hashes before histories diverge. No claim that later '
                        'different arrivals are a matched failed ball or independent replicate.')
    _write(F.ROOT/'matched-results.json',out)
    print(groups,counts,cost,flush=True)


if __name__=='__main__':
    main()
