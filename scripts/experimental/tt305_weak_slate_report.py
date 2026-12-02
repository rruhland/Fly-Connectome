"""Grade the paired TT305 information-acquisition games, never a policy."""
from collections import Counter

import numpy as np

from . import tt299_failed_contact_information as native, tt302_original_stereo_replay as optics
from . import tt305_random_weak_slate as trial
from .tt4_transfer_trial import _hash, _read, _write


def offer(row,tick):
    local=[d for d in row['placements']['delivered'] if d['far_contact']['time']<=tick*optics.DT]
    if not local:
        return None
    d=local[-1]
    nxt=next((x for x in row['placements']['delivered'] if x['leg']==d['leg']+1),None)
    out=native.outgoing(row['events'],d)
    observations=optics.grade(row,d,optics.classify(row['tt305']))
    return dict(leg=d['leg'],incoming_sha256=native.incoming(row['events'],d),physical_paid=d['near_landed'],
                physical_touch=bool(d['near_contact']),hit=None if d['near_contact'] is None else d['near_contact']['time'],
                separation=None if out is None else out['velocity'],far_answer=nxt is not None,
                observation=observations['observer'])


def physical_effect(left,right):
    if not left or not right or left['incoming_sha256']!=right['incoming_sha256']:
        return None
    a,b=[r['observation'] for r in (left,right)]
    if a['label']!='timed_deflection' or b['label']!='timed_deflection':
        return None
    a,b=a['observed'],b['observed']
    diff=np.subtract(b['outbound'],a['outbound'])
    q,r=map(np.asarray,(a['outbound_interval'],b['outbound_interval']))
    supported=np.maximum(q[0]-r[1],r[0]-q[1])
    return dict(optical_delta_mps=diff.tolist(),independent_interval_gap_mps=supported.tolist(),
                large_distinct_axis=bool(np.any(supported>=.25)),
                native_delta_mps=np.subtract(right['separation'],left['separation']).tolist())


def report():
    p=trial.seal(); roles=trial.ROLES
    docs={k:_read(trial.tape(k)) for k in roles}
    n=trial.N
    for k,d in docs.items():
        f=_read(trial.ROOT/(k+'-native.json.gz'))
        if d['cards']!=p['assessment'] or len(d['rows'])!=n or len(f['games'])!=n or f['source_sha256']!=_hash(trial.tape(k)):
            raise ValueError('Unverified or unequal complete native practice')
    result=[]
    for c,*pair in zip(p['assessment'],*(d['rows'] for d in docs.values()),strict=True):
        a,b=pair
        s=dict(id=c['id'],scores=[[r['score']['learner'],r['score']['opponent']] for r in pair],
               same_all_commands=a['actions']==b['actions'],same_all_events=a['events']==b['events'],
               terminal=[r['events'][-1].get('reason') for r in pair],unexercised_reasons=[r['tt305']['weak'] for r in pair])
        choices=[r['tt305']['choice'] for r in pair]
        if any(x is not None for x in choices):
            l,r=choices
            if l is None or r is None or {k:v for k,v in l.items() if k!='chosen'}!={k:v for k,v in r.items() if k!='chosen'}:
                raise ValueError('No matched preassignment nomination')
            k=l['tick']
            if a['actions'][:k]!=b['actions'][:k] or a['tt305']['encoder_blade'][:k+1]!=b['tt305']['encoder_blade'][:k+1]:
                raise ValueError('Difference arose before the nominee was exercised')
            first=next((i for i,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
            u,v=[offer(x,k) for x in pair]
            hit=min([float('inf')]+[o['hit'] for o in (u,v) if o and o['hit'] is not None])
            keep=min(min(len(x['actions']) for x in pair),k+13)
            enc=[np.asarray(x['tt305']['encoder_blade'][k:keep]) for x in pair]
            before=[i for i,row in enumerate(enc[0]) if row[0]*optics.DT<hit]
            motion=np.linalg.norm(enc[1][:,7:10]-enc[0][:,7:10],axis=1)
            actual_delta_radius=float(max(motion[before],default=0.))
            s.update(choice=l,same_issued_prefix=True,first_actual_changed_control=first,
                     actually_exercised=first is not None and first<k+5,
                     max_achieved_precontact_blade_shift_m=actual_delta_radius,
                     matched_actual_incoming=bool(u and v and u['incoming_sha256']==v['incoming_sha256']),offers=[u,v],
                     supported_echo_contrast=physical_effect(u,v))
        elif not s['same_all_commands'] or not s['same_all_events']:
            raise ValueError('An untriggered branch changed ordinary play')
        result.append(s)
    opens={k:Counter() for k in roles}
    for k,d in docs.items():
        for row in d['rows']:
            offs=row['placements']['delivered']
            qualifies=bool(offs and offs[0]['leg']==0)
            opens[k]['opening_legal_far_delivery' if qualifies else 'no_opening_legal_far_delivery']+=1
            opens[k]['total_actual_far_deliveries']+=row['score']['opponent']
            opens[k]['total_actual_own_returns']+=row['score']['learner']
    summary=dict(assigned=n,complete_native_pairs=n,physical_exercised=sum(bool(x.get('actually_exercised')) for x in result),
                 matched_actual_incoming=sum(bool(x.get('matched_actual_incoming')) for x in result),
                 visible_signed_contrasts=sum(bool((x.get('supported_echo_contrast') or {}).get('large_distinct_axis')) for x in result),
                 opening_ledger={k:dict(v) for k,v in opens.items()},promotion=False)
    _write(trial.ROOT/'practice-results.json',dict(plan_sha256=_hash(trial.PLAN),summary=summary,paired=result))
    print(summary,flush=True)


if __name__=='__main__':
    report()
