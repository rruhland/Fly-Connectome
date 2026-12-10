"""Inspect score-only learning provenance and matched physical inputs without mutating a learner."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt557_online_course as c
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes
from .tt258_matched_receives import arrival
from .tt111_course_report import paired_delta


def grader(point,window):
    # Deliberately kept out of the learner. Independent diagnostic only;
    # this result cannot change an assigned reward or checkpoint.
    t=window['t']/60.
    d=point['placements']['delivered']
    i=next((j for j in range(len(d)-1,-1,-1) if d[j]['far_contact']['time']<=t),None)
    if i is None:return None
    if d[i]['near_contact'] and d[i]['near_contact']['time']<=t:return None
    return i


def observation(i,r,point,seed):
    A=r['epochs']
    for j,e in enumerate(A):
        noise=np.random.default_rng(np.random.SeedSequence([seed,point,i,j])).normal(size=5)
        if not np.array_equal(noise,e['noise']):return False
    return True


def public_update_replay(x,anchors):
    # No placements or contact information is copied into this replay. Rebuild
    # the legal ledger directly from the public score event stream.
    state=c.player.State(x['start'])
    for q in x['points']:
        ledger=c.match.PointCounter(q['opening_count']);ledger.observe(q['events']);z=ledger.finish()
        public=dict(counted_times=z['counted_times'],reason=z['reason'],point_end=z['terminal']['time'])
        windows=[{k:r[k] for k in ('t','epochs')} for r in q['windows']]
        expected=state.update(c.player.settle(public,windows),anchors)
        seen=q['point_boundary_update']
        if any(k not in seen or not np.allclose(v,seen[k],atol=1.e-11,rtol=0.) for k,v in expected.items()):
            raise ValueError('Checkpoint update does not replay from ordinary public credit and acted exploration')
    if any(not np.allclose(v,x['current'][k],atol=1.e-11,rtol=0.) for k,v in state.dump().items()):
        raise ValueError('The carried checkpoint does not replay from score-only updates')


def collect(p,limit):
    roles={}
    anchors=np.asarray(p['anchors'])
    for label in ('carried','reset'):
        seen=[];wrong=[];h=Counter();physical=Counter();near_wins=0;signal=[];max_point=0
        clean=c.player.State().dump();before=clean
        for j in range(limit):
            f=c.path(label,j)
            if not f.exists():continue
            x=_read(f)
            if not x['complete']:continue
            if x['start']!=(before if label=='carried' else clean):
                raise ValueError('Final checkpoint is not the factual carried or reset course')
            seen.append(x)
            public_update_replay(x,anchors)
            before=x['current']
            for k,q in enumerate(x['points']):
                scores=rally_outcomes(q['events'])
                near_wins+=sum(d['won_on_return'] for d in scores)
                max_point=max(max_point,len(q['counted_times']))
                physical[q['reason']]+=1
                for a in q['windows']:
                    h[a['disposition']]+=1
                    if not observation(a['visual'],a,k,p['noise_seeds'][j]):
                        raise ValueError('Stored preassigned innovation ticket is wrong')
                    for e in a['epochs']:
                        noise=c.player.NOISE*np.asarray(e['noise'])
                        signal.append([j,float(np.linalg.norm(np.asarray(e['action'])-noise)),
                                       float(np.linalg.norm(noise))])
                    if a['disposition']=='actual':
                        i=grader(q,a);expect=a['public_interval']
                        if i!=expect or a['actual_credit']!=[d['reward'] for d in scores[i:i+3]]:
                            wrong.append(dict(release=q['card']['id'],window=a['t'],official_interval=expect,native_audit=i))
        roles[label]=dict(summary=c.summarize(seen),score_labels=dict(h),mislabeled=wrong,
                          natural_points=dict(physical),earned_winners=near_wins,max_unbroken_point=max_point,
                          shape_endpoint=None if not seen else list(np.asarray(seen[-1]['current']['W']).shape),
                          score_free_epoch_norms={},public_update_replay=True)
        if seen:
            roles[label].update(weight_norm=float(np.linalg.norm(seen[-1]['current']['W'])),
                                updated_points=sum(bool(q['point_boundary_update']['n']) for z in seen for q in z['points']))
        for j in range(0,limit,24):
            a=np.array([r[1:] for r in signal if j<=r[0]<j+24])
            if len(a):
                roles[label]['score_free_epoch_norms'][j]=dict(epochs=len(a),learned_logit_l2_median=float(np.median(a[:,0])),
                                                        random_logit_l2_median=float(np.median(a[:,1])))
    if c.path('carried',0).exists() and c.path('reset',0).exists():
        x,y=[_read(c.path(k,0)) for k in ('carried','reset')]
        parity=([r['actions'] for r in x['points']]==[r['actions'] for r in y['points']])
    else:parity=None
    return dict(roles=roles,initial_role_action_parity=parity,limit=limit)


def matched(p):
    rows=[]
    for i in p['final_indices']:
        roles={}
        for k in ('carried','reset','stock'):
            f=c.path(k,i)
            if not f.exists():continue
            z=_read(f)
            if z['complete']:
                pt=z['points'][0];o=rally_outcomes(pt['events'])
                roles[k]=dict(score=z['returns'],opening_paid=None if not o else o[0]['legal'],
                              opening_powered=None if not o else o[0]['powered'],
                              incoming=None if not o else arrival(pt['events'],pt['placements']['delivered'][0]),
                              natural_points=len(z['points']),
                              max_unbroken_point=max(len(q['counted_times']) for q in z['points']),
                              won_points=sum(q['reason']=='opponent_miss' for q in z['points']),
                              no_feed=sum(q['reason']=='no_playable_feed' for q in z['points']))
        rows.append(dict(id=p['assessment'][i]['id'],width=p['assessment'][i]['exposure'],by=roles))
    return rows


def run(limit=None):
    p=c.check()
    if limit is not None:
        a=collect(p,limit);_write(c.ROOT/'commissioning.json',a);print(a,flush=True)
    else:
        a=collect(p,c.LENGTH)
        rows=matched(p)
        x={};paired_plateau={}
        for a1,a0 in (('carried','stock'),('reset','stock'),('carried','reset')):
            by=[q['by'] for q in rows if a1 in q['by'] and a0 in q['by']]
            paired=[q for q in by if q[a1]['incoming'] is not None and q[a1]['incoming']==q[a0]['incoming']]
            key=f'{a1}-{a0}'
            x[key]=dict(exact_playable=len(paired),neither_playable=sum(q[a1]['incoming'] is None and
                    q[a0]['incoming'] is None for q in by),
                    saved_opening=sum(q[a1]['opening_paid'] and not q[a0]['opening_paid'] for q in paired),
                    lost_opening=sum(q[a0]['opening_paid'] and not q[a1]['opening_paid'] for q in paired),
                    saved_powered=sum(q[a1]['opening_powered'] and not q[a0]['opening_powered'] for q in paired),
                    lost_powered=sum(q[a0]['opening_powered'] and not q[a1]['opening_powered'] for q in paired))
            if by:paired_plateau[key]=dict(n=len(by),**paired_delta([q[a1]['score']-q[a0]['score'] for q in by]))
        _write(c.ROOT/'physical-audit.json',dict(complete=a,pairs=rows,opening_credit=x,streak_delta=paired_plateau))
        endpoint=c.path('carried',c.LENGTH-1)
        if a['roles']['carried']['summary']['n']==c.LENGTH and endpoint.exists():
            final=_read(endpoint)
            _write(c.ROOT/'learned-checkpoint.json',dict(protocol_sha256=_hash(c.PLAN),
                source=str(endpoint),source_sha256=_hash(endpoint),state=final['current'],
                description='Last factual chronological weights/covariance after updating through all 96 starts. '
                'Saved for reproducibility and frozen retention only; not a separately selected candidate.'))
        print(x,paired_plateau,flush=True)


def final_barrier():
    p=c.check()
    roles={}
    if any(c.path(k,j).exists() for k in ('carried','reset','stock') for j in p['final_indices']):
        raise ValueError('Final streams must still be unopened at the joint practice barrier')
    for role in ('carried','reset'):
        ends=[]
        before=c.player.State().dump()
        for j in range(p['final_indices'][0]):
            f=c.path(role,j);x=_read(f)
            if not x['complete'] or x['plan']!=_hash(c.PLAN):
                raise ValueError('Both chronological practice courses must end before any final start')
            c.match.verify_stream(x,c.service_deck(p,j),j)
            if x['start']!=(before if role=='carried' else c.player.State().dump()):
                raise ValueError('Broken practice state chronology')
            before=x['current']
            ends.append(dict(file=str(f),sha256=_hash(f),returns=x['returns']))
        roles[role]=ends
    f=c.ROOT/'final-barrier.json'
    _write(f,dict(protocol_sha256=_hash(c.PLAN),unopened_indices=p['final_indices'],practiced=roles))
    print('TT557 final barrier',[(k,len(v)) for k,v in roles.items()],_hash(f),flush=True)


def initial_retention(core):
    p=c.check()
    c.S.C.worker([core])
    for j,r in enumerate(p['retention']):
        f=c.path('retention-start',j);src=Path(r['path']);old=_read(src)['points'][0]
        counter=c.match.PointCounter(0);counter.observe(old['events']);s=counter.finish()
        if old['card']['id']!=r['id'] or s['reason']!='arm_fault' or any(old[k]!=v for k,v in s.items()):
            raise ValueError('Old stock source is not a complete audited initial point')
        fields=('actions','events','placements')
        sources=dict(source=str(src),source_sha256=_hash(src),fields={k:digest_json(old[k]) for k in fields})
        if j==0:
            new=c.point(p,old['card'],old['shot'],0,0,c.player.State(),c.SEED,False,False)
            if any(digest_json(new[k])!=sources['fields'][k] for k in fields):
                raise ValueError(f'Old TT503 sentinel {r["id"]} failed exact physical parity')
            _write(f,dict(new,provenance=dict(**sources,natively_replayed=True)))
        else:
            _write(f,dict(**s,card=old['card'],shot=old['shot'],provenance=dict(**sources,natively_replayed=False)))
    print('TT557 original retention point',p['retention'][0]['id'],'exact actions, events, placements, remaining 11 source-pinned',flush=True)


def opening_witness(core):
    p=c.check();rows=matched(p)
    if len(rows)!=c.FINAL or any(set(q['by'])!={'carried','reset','stock'} for q in rows):
        raise ValueError('Need every complete original final stream before choosing factual audit witnesses')
    checks=(('memory-gain','carried','reset'),('stock-loss','stock','carried'))
    roster=[]
    for kind,higher,lower in checks:
        for i,row in zip(p['final_indices'],rows,strict=True):
            x,y=row['by'][higher],row['by'][lower]
            if x['incoming'] and x['incoming']==y['incoming'] and x['opening_powered'] and not y['opening_paid']:
                roster.append((kind,i,row['id'],(higher,lower),x['incoming']));break
        else:raise ValueError(f'No exact original powered opening witness for {kind}')
    c.S.C.worker([core])
    audit=[]
    for kind,i,release,roles,fingerprint in roster:
        result={}
        for role in roles:
            src=c.path(role,i);z=_read(src);old=z['points'][0]
            new=c.point(p,old['card'],old['shot'],0,0,c.player.State(z['start']),p['noise_seeds'][i],role!='stock',False)
            fields=('actions','events','placements','even','windows')
            if any(digest_json(old[k])!=digest_json(new[k]) for k in fields):
                raise ValueError(f'TT557 witness {release}/{role} is not the original native point')
            if arrival(new['events'],new['placements']['delivered'][0])!=fingerprint:
                raise ValueError('Witness opening does not match the measured arrival')
            f=c.ROOT/f'witness-{kind}-{role}.json.gz'
            _write(f,dict(protocol_sha256=_hash(c.PLAN),source=str(src),source_sha256=_hash(src),role=role,
                state=z['start'],innovation_ticket=p['noise_seeds'][i],exact_fields=list(fields),point=new))
            result[role]=dict(path=str(f),sha256=_hash(f),count=new['closing_count'],
                first_outcome=rally_outcomes(new['events'])[0])
            print('TT557 witness',kind,release,role,new['closing_count'],result[role]['first_outcome'],flush=True)
        audit.append(dict(kind=kind,index=i,id=release,exact_opening_fingerprint=fingerprint,by=result))
    _write(c.ROOT/'opening-witness.json',dict(protocol_sha256=_hash(c.PLAN),reissues=audit,
        selection='First chronological final playable pair with an exact common incoming ball and physically '
                  'answered winner arm vs missed lower arm. Factually reissued original first point only. '
                  'No new enrollment, progression, model update, or inferred statistical effect.'))


if __name__=='__main__':
    v=argparse.ArgumentParser(description=__doc__)
    v.add_argument('--commission',type=int)
    v.add_argument('--retention-initial',type=int)
    v.add_argument('--opening-witness',type=int)
    v.add_argument('--seal-final',action='store_true')
    opt=v.parse_args()
    if opt.seal_final:final_barrier()
    elif opt.retention_initial is not None:initial_retention(opt.retention_initial)
    elif opt.opening_witness is not None:opening_witness(opt.opening_witness)
    else:run(opt.commission)
