"""Audit physical acquisition and verify one earned early approach without a near actor."""
from argparse import ArgumentParser
from collections import Counter
import math
import os

import numpy as np

from . import tt501_early_equilibrium as t,tt462_streak_witness as native
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


REVIEW=t.ROOT/'physical-review.json'
PROOF=t.ROOT/'native-witness.json'


def polar(g):
    return [(g['card']['id'],r['leg']) for r in g['placements']['delivered']]


def matched(a,b):
    A,B=a['actions'],b['actions'];diff=next((j for j,(x,y) in enumerate(zip(A,B)) if x!=y),None);
    valid=min(len(A),len(B)) if diff is None else diff
    check=t.stock.source.direct.lesson.prior.arrival;S=[]
    pa,pb=map(lambda x:x['placements']['delivered'],(a,b));xa,xb=map(lambda x:rally_outcomes(x['events']),(a,b));
    for i,(x,y) in enumerate(zip(pa,pb)):
        x0=x['far_contact']['time'];y0=y['far_contact']['time'];
        if x0!=y0 or valid<math.ceil(60.*x0-1.e-10) or check(a['events'],x)!=check(b['events'],y):break
        S.append(dict(leg=i+1,legal=[xa[i]['legal'],xb[i]['legal']],powered=[xa[i]['powered'],xb[i]['powered']]))
    return diff,S


def separation(record,contact):
    if contact is None:return None
    t0=contact['time'];
    hit=next((q for q in record['events'] if q['kind']=='separation' and q.get('collider')=='learner_racket' and t0<=q['time']<=t0+.075),None)
    return None if hit is None else hit['velocity']


def exam():
    R={};d=_read(t.EXAM);B={z['key']:z['result'] for z in d['rows']};p=t.seal();rx=[]
    for c in p['held']:
        i=c['id'];a,b=[B[f'{i}/{r}'] for r in ('tt487','learned')];g,h=a['record'],b['record'];k,s=matched(g,h);T=[]
        for o in (a,b):
            m=o['summary'];f=rally_outcomes(o['record']['events']);
            T.append(dict(score=m['legal'],answered=m['powered'],nodelivery=not f,first_legal=bool(f and f[0]['legal']),offered=len(f),
                          winner=m['wins'],zero_playable=bool(f and m['legal']==0),terminal=m['terminal']))
        rx.append(dict(id=i,scope=c['exposure'],first_distinct_cmd=k,shared_incoming=s,roles=T,actuated=len({v['n'] for v in h['moves'] if v['change']>.085})))
    for j,k in enumerate(('tt487','learned')):
        x=[v['roles'][j] for v in rx];R[k]=dict(legal=sum(z['score'] for z in x),median=float(np.median([z['score'] for z in x])),
            playable_median=float(np.median([z['score'] for z in x if not z['nodelivery']])),
            **{m:sum(z[m] for z in x) for m in ('answered','nodelivery','first_legal','winner','zero_playable')});
    allsame=[h for row in rx for h in row['shared_incoming']];return dict(path=_hash(t.EXAM),roles=R,paired=rx,
        exact=dict(receipts=len(allsame),new=sum(q['legal']==[False,True] for q in allsame),lost=sum(q['legal']==[True,False] for q in allsame),
        opening_new=sum(q['leg']==1 and q['legal']==[False,True] for q in allsame),opening_lost=sum(q['leg']==1 and q['legal']==[True,False] for q in allsame)))


def report():
    g=_read(t.GRADE);raw=_read(t.CONTROL)['rows'];arms=_read(t.BRANCH)['rows'];cuts=_read(t.CUT)['rows'];
    A={int(q['key']):q['result']['record'] for q in raw};D={q['key']:q['result']['record'] for q in arms};
    R=[];S=[];B=[];terminal=Counter();
    for a in g['physical']:
        i,j=a['id'],a['leg'];before=A[i]['placements']['delivered'][j]['near_contact'];
        for k,e in enumerate(a['alternatives']):
            r=D[f'{i}/{k}'];after=r['placements']['delivered'][j]['near_contact'];
            ending=next((q for q in reversed(r['events']) if q['kind'] in ('point','timeout','let')),None)
            terminal[ending['kind']+':'+str(ending.get('reason')) if ending else 'missing']+=1
            first=e['first_change'];last=e['last_change'];
            timings=dict(first_to_raw_impact=None if before is None or first is None else before['time']*60.-first,
                first_to_actual_impact=None if after is None or first is None else after['time']*60.-first,
                latest_to_actual_impact=None if after is None or last is None else after['time']*60.-last)
            achieved=max((np.linalg.norm(z[:3])*1.e3 for z in e['attained_body'].values()),default=0.);
            B.append(dict(id=i,scope=a['scope'],leg=j,option=k,mm_body_difference=achieved,baseline=a['raw'],candidate=e,
                          audited_contact_ball=[None if q is None else q['ball'] for q in (before,after)],terminal=ending,
                          audited_outgoing_native=[separation(A[i],before),separation(r,after)],**timings));
            if timings['first_to_actual_impact'] is not None:S.append(timings['first_to_actual_impact']);
            if timings['latest_to_actual_impact'] is not None:R.append(timings['latest_to_actual_impact']);
    physical=dict(n=len(B),authority_n=sum(q['candidate']['actuated'] for q in B),
        median_difference_mm=float(np.median([q['mm_body_difference'] for q in B])) if B else None,
        touched_branches=len(S),first_lead_median=float(np.median(S)) if S else None,
        last_lead_median=float(np.median(R)) if R else None,material_in_postimpact=sum(k<0. for k in R),
        estimated_cpu_s=sum(q['result']['summary']['cpu_s'] for q in raw+arms),
        new_ids=sorted({q['id'] for q in B if not q['baseline']['legal'] and q['candidate']['legal']}),
        rescued_with_answer=sorted({q['id'] for q in B if not q['baseline']['legal'] and q['candidate']['powered']}),
        collateral_ids=sorted({q['id'] for q in B if q['baseline']['legal'] and not q['candidate']['legal']}),
        terminal_counts=terminal,arms=B)
    out=t.normalize(dict(protocol=_hash(t.PLAN),grade=_hash(t.GRADE),physical=physical,nocue=[q['origin']['id'] for q in cuts if q['cue'] is None],
                        exam=exam() if t.EXAM.exists() and len(_read(t.EXAM)['rows'])==32 else None));
    _write(REVIEW,out);return out


def proof(out):
    wins=[z for z in out['physical']['arms'] if not z['baseline']['legal'] and z['candidate']['powered']];
    if not wins:return None
    z=max(wins,key=lambda g:g['candidate']['score']-g['baseline']['score']);i,k=z['id'],z['option'];
    tape=_read(t.BRANCH);entry=_read(t.CONTROL);p=t.seal();c=next(q for q in p['practice'] if q['id']==i);checks={};
    base=next(q for q in entry['rows'] if q['key']==str(i));other=next(q for q in tape['rows'] if q['key']==f'{i}/{k}');
    with native.court(_read(t.stock.source.PLAN)['ready']) as (a,clear):
        for tag,g in (('stock',base),('early',other)):
            r=g['result']['record'];v=dict(card=c['card'],shot=c['shot'],actions=r['actions'],events=r['events'],placements=r['placements']);
            with t.stock.local.partner.enabled([]):checks[tag]=native.replay_point(a,clear,v,'tt501-'+tag)
    if [q['stats']['near'] for q in checks.values()]!=[z['baseline']['score'],z['candidate']['score']]:
        raise ValueError('Earned outcome changed in independent action-only reissue')
    result=t.normalize(dict(comparison=z,reissue=_hash(t.CONTROL),alternatives=_hash(t.BRANCH),verification=checks,
                            clear=all(a['clearance']['clear'] for a in checks.values())));
    _write(PROOF,result);return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--proof',action='store_true');p.add_argument('--core',type=int,default=4);x=p.parse_args();
    y=report();print('TT501 physical', {k:v for k,v in y['physical'].items() if k!='arms'}, flush=True)
    if x.proof:os.sched_setaffinity(0,{x.core});w=proof(y);print('TT501 proof',None if w is None else (w['comparison']['id'],w['clear']),flush=True)
