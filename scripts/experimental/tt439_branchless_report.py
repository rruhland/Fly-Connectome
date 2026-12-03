"""Verify delayed earnings, independent exact deliveries, and frozen endpoint comparisons."""
from collections import Counter

import numpy as np

from . import tt439_branchless_revision as t
from .tt4_transfer_trial import _hash,_read,_write

RESULT=t.ROOT/'results.json'


def clean_role(stage,role,rows):
    past=t.examples()['cases'] if role in ('warm','prior') else []
    use_updates=stage=='practice' and role in ('warm','cold')
    stable0=t.restored(stage,role).actual if stage=='held' and role in ('warm','cold') else []
    book=t.Ledger(past,stable0)
    stats=Counter(); whole=Counter();vol=Counter();sc=[];powered=[];ends=Counter();first=None;first_adapted=None
    clocks=0;cpu=0.;landings=[];all_records=[];enacted=0;enacted_random=0
    for i,row in enumerate(rows):
        ends[row['terminal']]+=1
        deliveries=row['placements']['delivered'];d={x['leg']+1:x for x in deliveries}
        whole['opening_absent']+=1 not in d
        whole['actual_unpaid_noncontact']+=sum(not o['near_landed'] and not o['near_contact'] for o in deliveries)
        whole['actual_unpaid_touched']+=sum(not o['near_landed'] and bool(o['near_contact']) for o in deliveries)
        req=row['placements']['requested']; own_awards=[x['time'] for x in row['events'] if x['kind']=='legal_return' and x['side']==1]
        for j,rq in enumerate(req):
            if rq['leg']+1 in d:continue
            hi=req[j+1]['time_s'] if j+1<len(req) else float('inf')
            whole['eligible_far_failed_delivery' if any(rq['time_s']<=w<hi for w in own_awards) else 'request_without_feed']+=1
        attained=sum(bool(x['near_landed'] and x['leg']+2 in d) for x in deliveries)
        sc.append([row['score']['learner'],row['score']['opponent']]);powered.append(attained)
        outcomes={}
        for o in deliveries:
            k=(o['leg'],t.C.mixed.h.arrival(row['events'],o))
            outcomes[k]=dict(paid=bool(o['near_landed']),powered=bool(o['near_landed'] and o['leg']+2 in d),
                             touched=bool(o['near_contact']))
        landings.append(outcomes)
        watch=row['chosen']
        if len(set(z['public_index'] for z in watch))!=len(watch):
            raise ValueError('More than one tried action for a single receive')
        # A public selection happens before exchange. Even an award on the same
        # exchange is consequently invisible when its current command is chosen.
        order=sorted([(x['cue'],0,x) for x in watch]+[(x['reward_tick'],1,x) for x in watch],key=lambda q:q[:2])
        for q,after,x in order:
            if not after and role!='frozen':
                y=book.values(np.array(x['key']))
                if not np.allclose(x['decision']['local_counts'],y[2],rtol=0.,atol=1e-8):
                    raise ValueError('Selection consulted a result before its public award')
            elif after and use_updates and x['credited']:
                book.append({k:x[k] for k in ('key','option','legal','powered','flight')})
        receipts={}
        for z in sorted(watch,key=lambda a:a['cue']):
            if z['reward_tick']<z['cue']:raise ValueError('A received shot was credited before its actual choice')
            x=z['decision'];p=z['credited'];j=z['option'];checks=bool(z['peak_actual_change']>.01)
            stats['attempted']+=1;stats['no_real_receipt']+=not p
            if not p:continue
            stats['credited']+=1; stats['attempted_nonzero']+=bool(j);stats['actual_nonzero']+=checks
            stats['official_paid']+=z['legal'];stats['powered']+=z['powered']
            stats['visible_outward']+=z['optical']['status']=='observed_outward'
            stats['visible_plane']+=z['optical']['crossings'][1] is not None
            stats['unpaid_noncontact']+=not z['legal'] and not z['postgame_native_contact']
            stats['unpaid_touched']+=not z['legal'] and z['postgame_native_contact']
            stats['powered_nonzero']+=bool(z['powered'] and checks and j)
            stats['prior_proposal_live']+=bool(x.get('archive_mass',[0]*len(t.NAMES))[j]>.12 and j)
            stats['explorations']+=bool(x.get('explore'))
            if checks and j:
                enacted+=1;enacted_random+=bool(x.get('explore'))
                receipts[str(z['public_index']-1)]=dict(signed_actuation_number=enacted,
                     randomized_nonzero_count=enacted_random,option=t.NAMES[j],randomized=bool(x.get('explore')))
            vol[(t.NAMES[j], 'powered' if z['powered'] else 'paid' if z['legal'] else 'fault')]+=1
            if checks and j and z['powered'] and first is None:
                first=dict(episode=i+1,release=row['id'],option=t.NAMES[j],receive=z['public_index'],
                           native_seconds=(clocks+z['reward_tick']+1)*t.MP.DT,elapsed_control_steps=clocks+z['reward_tick']+1,
                           earlier_point_cpu_s=cpu,point_cpu_s=row['cpu_s'])
            if checks and j and z['powered'] and x.get('observed_live',[0]*len(t.NAMES))[j]>.48 and first_adapted is None:
                first_adapted=dict(episode=i+1,release=row['id'],option=t.NAMES[j],
                                   native_seconds=(clocks+z['reward_tick']+1)*t.MP.DT)
        all_records.append(dict(id=row['id'],terminal=row['terminal'],own=sc[-1][0],far=sc[-1][1],powered=powered[-1],
                                stream_start_native_s=clocks*t.MP.DT,
                                enacted_receipts=receipts,
                                powered_receipt_times={str(u):d[u+2]['near_bounce']['time'] for u in
                                                       [x['leg'] for x in deliveries] if d[u+1]['near_landed'] and u+2 in d},
                                introduced_actuation=sum(z['peak_actual_change']>.01 for z in watch)))
        clocks+=len(row['actions']);cpu+=row['cpu_s']
    aa=np.array(sc)
    m=dict(scores=sc,powered_per_point=powered,powered_total=sum(powered),summed=aa.sum(axis=0).tolist(),
           median=float(np.median(aa[:,0])),five=int(sum(aa[:,0]>=5)),ten=int(sum(aa[:,0]>=10)),
           zero=int(sum(aa[:,0]==0)),max_own=int(aa[:,0].max()),
           ended=dict(ends),activity=dict(stats),physical=dict(whole),actions={f'{k}/{v}':n for (k,v),n in vol.items()},
           observed_cpu_s=cpu,first_powered_nonzero=first,first_powered_with_similar_prior_live_outcome=first_adapted,points=all_records)
    return m,landings


def run():
    p=t.seal(); full={}
    for s,roles in t.ROLES.items():
        states={}; key={}
        for r in roles:
            f=t.path(s,r);d=_read(f); rows=d['rows']
            if len(rows)!=t.N[s] or d['plan']!=_hash(t.PLAN):raise ValueError(f'Incomplete whole point stream {s} {r}')
            v,key[r]=clean_role(s,r,rows);states[r]=dict(tape=_hash(f),**v)
        compares={}
        for r in roles:
            if r=='frozen':continue
            q=[];all_exact_open=[];gs=states['frozen']['scores'];ts=states[r]['scores']
            derived=np.asarray(ts)[:,0]-np.asarray(gs)[:,0]
            for ordinal,(c,h,z) in enumerate(zip(p['decks'][s]['assessment'],key['frozen'],key[r],strict=True),1):
                for i in sorted(h.keys()&z.keys()):
                    a,b=h[i],z[i]
                    if not i[0]:all_exact_open.append(c['id'])
                    if a!=b:
                        pt=states[r]['points'][ordinal-1]
                        answered_time=pt['powered_receipt_times'].get(str(i[0]))
                        q.append(dict(id=c['id'],episode=ordinal,leg=i[0],arrival=i[1],old=a,new=b,
                                      enacted=pt['enacted_receipts'].get(str(i[0])),
                                      native_seconds=None if answered_time is None else pt['stream_start_native_s']+answered_time))
            compares[r]=dict(mean_diff=float(derived.mean()),better=int(sum(derived>0)),worse=int(sum(derived<0)),
                             equal=int(sum(derived==0)),exact_openings=all_exact_open,
                             exact_changes=q,first_exact_new_powered=next((x for x in q if not x['old']['paid'] and x['new']['powered']),None))
        # Chronological same-first-N describes achieved exposure, not a reallocation
        # of counterfactual trials onto different physically evolved points.
        n=min(states[r]['activity']['actual_nonzero'] for r in ('warm','cold'))
        exposure={r:[z for z in compares[r]['exact_changes'] if not z['old']['paid'] and z['new']['powered']
                     and z['enacted'] and z['enacted']['signed_actuation_number']<=n] for r in ('warm','cold')}
        full[s]=dict(roles=states,vs_baseline=compares,first_n_actual_changed=dict(n=n,new_powered=exposure))
        print('TT439',s,{r:(v['summed'],v['median'],v['zero'],v['five'],v['powered_total'])
                        for r,v in states.items()},flush=True)
        print('TT439 novel physical changes',{r:(v['better'],v['worse'],v['first_exact_new_powered']) for r,v in compares.items()},flush=True)
    _write(RESULT,dict(protocol=_hash(t.PLAN),stages=full))
    for role in ('warm','cold'):
        memory=t.restored('held',role)
        _write(t.ROOT/f'endpoint-{role}.json.gz',dict(protocol=_hash(t.PLAN),tape=_hash(t.path('practice',role)),
            carried_archive=_hash(t.PRIOR) if role=='warm' else None,chosen_passes=memory.actual))
    return full


if __name__=='__main__':run()
