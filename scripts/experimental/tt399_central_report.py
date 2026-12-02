"""Count all paid and failed physical central and widened curriculum point receipts."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt399_central_direct as t
from .tt4_transfer_trial import _hash, _write


def limits(x):
    return np.quantile(x,[0,.10,.50,.90,1.],axis=0).tolist() if len(x) else None


def tally(row,scope):
    e=row['events'];s=row['score'];c=row['placements']['card'];p=row['placements'];o={x['leg']:x for x in p['delivered']}
    if t.MP.audit(e,opening_side=1)!=s or len(o)!=s['opponent'] or sum(bool(q['near_landed']) for q in o.values())!=s['learner']:
        raise ValueError('Native issued commands and scores do not agree')
    C=Counter();grade=[];paid_xyz=[];receive=[];inputs={};cap=row['tt243']['stop'] not in ('point','timeout','let')
    for j,q in enumerate(p['requested']):
        k=q['leg']; next_time=p['requested'][j+1]['time_s'] if j+1<len(p['requested']) else float('inf');v=o.get(k)
        if scope=='central' and (q['target']!=list(t.central_draw(c,k)) or q['draw']!=t.core.PROFILE):
            raise ValueError('A central offer was substituted or was not genuinely independently asked')
        legal_feed=any(x['kind']=='legal_return' and x['side']==1 and q['time_s']<=x['time']<next_time for x in e)
        C['total_requests']+=1
        if not v:
            kind='eligible_far_failed_delivery' if legal_feed else 'no_legal_feed'
            C[kind]+=1;grade.append(dict(leg=k,target=q['target'],grade=kind))
            continue
        if not legal_feed:raise ValueError('Far delivered an answer without a real preceding feed')
        point=t.mixed.h.arrival(e,v); t0=v['near_contact']; paid=bool(v['near_landed']); powered=paid and (k+1 in o);line=v['receive_line'];b=v['near_bounce']['location'];
        if line:receive.append([line['xyz'][0],line['xyz'][2], *line['velocity']]);
        if paid:paid_xyz.append(t0['ball']);
        typ='paid' if paid else 'censored' if cap and k==max(o) else 'touched_fault' if t0 else 'untouched'
        r=dict(leg=k,target=q['target'],grade=typ,incoming_sha256=point,near_bounce=b,receive_line=line,
               contact_center=t0['ball'] if t0 else None,powered_answer=powered)
        C.update({'actual_far_delivery':1,typ:1,'opening_paid':bool(not k and paid),'paid_and_powered':powered,
                  'actual_far_opening':int(k==0),'sensed_line_at_minus_1_10m':bool(line)})
        if scope=='wide':
            w=next(a['tt381'] for a in row['tt278'] if a['leg']==k)
            C.update(dict(native_lower_path=bool(w['lower_full_timed']),native_upper_path=bool(w['upper_timed']),
                          true_deep_low_contact=bool(w['actual_deep_lower_contact']),true_high_contact=bool(w['actual_upper_contact'])))
        grade.append(r);inputs[(k,point)]=r
    return dict(id=c['id'],return_count=[s['learner'],s['opponent']],outcome=row['tt243']['stop'],counts=dict(C),
                receive_lines=receive,paid_contact_centers=paid_xyz,tape_receipts=grade,exact_inputs=inputs,
                time_s=row['tt243']['native_game_s'],pupil_readouts=row['tt386']['readouts'])


def report():
    p=t.seal();result={}
    for scope in ('central','wide'):
        tapes={k:t.ROOT/f'{scope}-{k}.json.gz' for k in ('base','taught')};summaries={};ledgers={}
        for k,path in tapes.items():
            d=t.mixed.h.finished(path,t.N)
            if d['cards']!=p['decks'][scope]['assessment'] or d['mode']!='frozen' or d['plan_sha256']!=_hash(t.ROOT/(scope+'-plan.json')):
                raise ValueError('Need all preassigned points including every missing delivery')
            a=[tally(r,scope) for r in d['rows']];ledgers[k]=[x.pop('exact_inputs') for x in a];C=Counter();
            for r in a:C.update(r['counts'])
            own=[r['return_count'][0] for r in a];far=[r['return_count'][1] for r in a];
            summaries[k]=dict(tape=str(path),sha256=_hash(path),scores=own,far=far,med=float(np.median(own)),
                              five=sum(q>=5 for q in own),fifteen=sum(q>=15 for q in own),best=max(own),all_counts=dict(C),
                              terminal_stops=dict(Counter(r['outcome'] for r in a)),games=a,
                              line_fields=['x_m','z_m','vx_mps','vy_mps','vz_mps'],
                              line_quantiles=limits([v for r in a for v in r['receive_lines']]),
                              contact_quantiles=limits([v for r in a for v in r['paid_contact_centers']]))
        matched=[]
        for k, v, w in zip(p['decks'][scope]['assessment'],ledgers['base'],ledgers['taught'],strict=True):
            matched.extend(dict(id=k['id'],leg=i[0],arrival=i[1],before=v[i]['grade'],after=w[i]['grade'],
                                powered_before=v[i]['powered_answer'],powered_after=w[i]['powered_answer']) for i in sorted(v.keys()&w.keys()))
        delta=np.array(summaries['taught']['scores'])-summaries['base']['scores']
        result[scope]=dict(roles=summaries,exact_native_shared=matched,paired=dict(delta=delta.tolist(),
                                 better=int(sum(delta>0)),worse=int(sum(delta<0)),tie=int(sum(delta==0))))
        print('TT399',scope,{k:(sum(q['scores']),sum(q['far']),q['med'],q['five']) for k,q in summaries.items()},result[scope]['paired'])
    _write(t.ROOT/'results.json',dict(plan=_hash(t.PLAN),fit=_hash(t.FIT),panels=result))


if __name__=='__main__':report()
