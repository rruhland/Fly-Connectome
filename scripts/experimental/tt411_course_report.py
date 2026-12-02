"""Verify all chronological teaching and the single teacher-off matched panel."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt411_central_course as t
from .tt4_transfer_trial import _hash, _read, _write


def terminal(row,f):
    if row['tt243']['stop'] not in ('point','timeout','let'):return 'native_cap'
    ends=[e for e in row['events'] if e['kind'] in ('point','timeout','let')]
    if not ends:raise ValueError('Original native terminal missing')
    z=ends[-1]; requests=f['tape_receipts']
    contacts=[v for v in requests if 'incoming_sha256' in v]
    if not contacts and f['counts'].get('no_legal_feed',0):who='no_legal_opening_feed'
    elif contacts and contacts[-1]['grade'] in ('touched_fault','untouched'):who='near_'+contacts[-1]['grade']
    elif requests and requests[-1]['grade']=='eligible_far_failed_delivery':who='far_eligible_failed_delivery'
    elif f['counts'].get('paid',0)>f['counts'].get('paid_and_powered',0) and z.get('winner',0)==1:who='legal_near_winner_without_answer'
    else:who='native_'+z['kind']+'_other'
    return who


def departures(doc,points):
    """Grade outgoing ball motion from scored native traces, evaluation only."""
    observations=[]
    for r,p in zip(doc['rows'],points,strict=True):
        by_leg={v['leg']:v for v in p['tape_receipts']}
        incoming=r['placements']['delivered']
        events=r['events']
        for k,offer in enumerate(incoming):
            grade=by_leg[offer['leg']]['grade']; touch=offer['near_contact']
            if not touch:continue
            end=incoming[k+1]['near_bounce']['time'] if k+1<len(incoming) else events[-1]['time']
            after=[e for e in events if touch['time']<e['time']<=end]
            outgoing=next((e for e in after if e['kind']=='separation' and e.get('collider')=='learner_racket'),None)
            fault=next((e for e in after if e['kind']=='point'),None) if grade=='touched_fault' else None
            observations.append(dict(id=p['id'],leg=offer['leg'],grade=grade,
                velocity=outgoing['velocity'] if outgoing else None,
                fault_reason=fault['reason'] if fault else None,
                net_before_fault=bool(fault and any(e['kind']=='net' and e['time']<=fault['time'] for e in after))))
    summary={}
    for grade in ('paid','touched_fault'):
        a=[v for v in observations if v['grade']==grade];vel=[v['velocity'] for v in a if v['velocity'] is not None]
        summary[grade]=dict(n=len(a),measured_separations=len(vel),median_velocity_mps=np.median(vel,axis=0).tolist() if vel else None,
            farward_separations=sum(v[1]>0 for v in vel),fault_reason=dict(Counter(v['fault_reason'] for v in a if v['fault_reason'])),
            net_before_fault=sum(v['net_before_fault'] for v in a))
    return dict(summary=summary,observations=observations)


def metrics(doc):
    outs=[];C=Counter();T=Counter();keys=[]
    for r in doc['rows']:
        f=t.earlier.physical.tally(r,'central');u=f.pop('exact_inputs'); keys.append(u); kind=terminal(r,f);f['terminal_attribution']=kind
        C.update(f['counts']);T[kind]+=1;outs.append(f)
    n=np.asarray([x['return_count'] for x in outs]);own=n[:,0];scope=dict()
    for phase,m in [('opening',lambda v:not v['leg']),('later',lambda v:v['leg']>0)]:
        arr=[v for o in outs for v in o['tape_receipts'] if 'incoming_sha256' in v and m(v)];c=Counter(v['grade'] for v in arr)
        scope[phase]=dict(deliveries=len(arr),paid=c['paid'],outcomes=dict(c))
    x=[v for o in outs for v in o['receive_lines']]
    return dict(total=n.sum(0).tolist(),score=n.tolist(),median=float(np.median(own)),zero=int(sum(own==0)),
                at_least_five=int(sum(own>=5)),at_least_ten=int(sum(own>=10)),at_least_fifteen=int(sum(own>=15)),
                maximum=int(max(own)),paid_fraction=float(n[:,0].sum()/n[:,1].sum()),counts=dict(C),terminal=dict(T),
                phase=scope,point=t.earlier.physical.limits(x),departures=departures(doc,outs),full=outs),keys


def report():
    p=t.seal();base=t.ENTRY;blocks=[]; h=t.earlier.center.mixed.h
    for s in t.BLOCKS:
        tape=t.ROOT/(s+'.json.gz');d=h.finished(tape,t.N);r=_read(t.ROOT/(s+'-credit.json'));e=Path(r['to_model'])
        expected=_hash(base)
        if (r['from_tape']!=_hash(tape) or r['protocol']!=_hash(t.PLAN) or r['from_model']!=expected
            or r['to_model_sha256']!=_hash(e) or r['risk_receipt_sha256']!=_hash(t.ROOT/(s+'-risk.json'))
            or d['cards']!=p['decks'][s]['assessment'] or any(v['tt408']['entrance']!=expected for v in d['rows'])):
            raise ValueError('Actual source/model/risk chronology changed')
        with np.load(base) as a, np.load(e) as b:
            n=len(a['groups']); m=len(b['groups'])
            if m!=n+r['new_labels'] or any(not np.array_equal(a[k],b[k][:n]) for k in a.files):raise ValueError('A new update destroyed or rewrote earlier labels')
        k=[];c=Counter();train=r['actual']
        for x in train:
            k.append(x['actual']['return_count']);c.update(x['actual']['counts'])
        r.update(scope=s,near_far_total=np.sum(k,0).tolist(),native_counts=dict(c),own=[int(v[0]) for v in k],
                 shown_earlier_success_retained=n,complete_bank_rows=m);blocks.append(r);base=e
    roles={};keys={};hashes={}
    for role,bank in [('entry',t.ENTRY),('final',base)]:
        f=t.ROOT/f'held-{role}.json.gz';d=h.finished(f,t.N_HELD)
        if d['cards']!=p['decks']['held']['assessment'] or any(v['searches'] or v['tt386']['candidate_rollouts'] or
              v['tt386']['runtime_training_only_observer'] or v['tt386']['policy_sha256']!=_hash(bank) for v in d['rows']):
            raise ValueError('The frozen assessment pupil was helped, screened, or different')
        roles[role],keys[role]=metrics(d);hashes[role]=_hash(f)
    exact=[]
    for c,a,b in zip(p['decks']['held']['assessment'],keys['entry'],keys['final'],strict=True):
        exact.extend(dict(id=c['id'],leg=i[0],arrival_sha256=i[1],before=a[i]['grade'],after=b[i]['grade'],
                          answered_before=a[i]['powered_answer'],answered_after=b[i]['powered_answer']) for i in sorted(a.keys()&b.keys()))
    diff=(np.array(roles['final']['score'])-np.array(roles['entry']['score']))[:,0];rng=np.random.default_rng(t.SEED+7)
    paired=dict(delta=diff.tolist(),win=int(sum(diff>0)),loss=int(sum(diff<0)),tie=int(sum(diff==0)),mean=float(diff.mean()),
                empirical95=np.quantile(rng.choice(diff,size=(10000,len(diff)),replace=True).mean(1),[.025,.975]).tolist(),
                sum_without_largest_abs=int(diff.sum()-max(diff,key=abs)))
    out=dict(protocol_sha256=_hash(t.PLAN),training=blocks,held=roles,paired=paired,exact_shared=exact,held_tape_sha256=hashes)
    _write(t.ROOT/'results.json',out)
    print('TT411 held',{k:(q['total'],q['median'],q['at_least_five'],q['at_least_ten'],q['terminal']) for k,q in roles.items()},paired,flush=True)


if __name__=='__main__':report()
