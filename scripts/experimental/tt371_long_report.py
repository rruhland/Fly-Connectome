"""Verify TT371 chronological paid writes and grade frozen full points."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import tt356_surprise_report as physical, tt371_long_ordinary as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows

G,h=t.G,t.h


def retention(enter, out, new):
    a,b=load_rows(enter),load_rows(out)
    n=min(new,len(b)); exact=len(b)-n
    if len(a)!=len(b) or not all(identical(x,y) for x,y in zip(a[len(a)-exact:],b[:exact],strict=True)):
        raise ValueError('Suffix overlap does not match factual FIFO turnover')
    entrants={q[2] for q in a};other_age=sum(x[2] in entrants for x in b)
    if exact!=other_age:
        raise ValueError('Original reward labels were retained out of chronology')
    with np.load(G.weights(enter)) as w:
        serial=int(w['serial'])
    rows=_read(out)['rows']; newest=Counter(q[2] for q in b[exact:]); kept_new=sum(newest.values())
    for tag in newest:
        kind,i,own=tag
        if kind!='live' or not serial<i<=serial+len(rows) or not 0<own<=rows[i-serial-1]['score']['learner']:
            raise ValueError('New motion row does not descend from an actual legal return')
    return dict(capacity=len(a),total_new_earned=new,retained_entrance_exact=exact,retained_course_new=kept_new,
                old_archive_turned_over=not exact)


def sectors(doc):
    bins={}
    for r in doc['rows']:
        if len(r['tt278'])!=len(r['placements']['delivered']):raise ValueError('Native observation mismatch')
        for o,trace in zip(r['placements']['delivered'],r['tt278'],strict=True):
            line=o['receive_line']; hit=o['near_contact']; own=bool(o['near_landed'])
            reply=own and any(v['leg']==o['leg']+1 for v in r['placements']['delivered'])
            lane='unobserved'
            if line:
                x=line['xyz'][0]; lane='left' if x<-.25 else 'right' if x>.25 else 'middle'
            location='no_contact'
            if hit:
                z=hit['ball'][2];location='low_actual_z_lt_1m' if z<1. else 'high_actual_z_ge_1_25m' if z>=1.25 else 'intermediate_contact'
            keys=[f'receive_line_at_y_minus_1.10/{lane}',f'actual_contact/{location}',
                  f'phase/{"opening" if o["leg"]==0 else "later"}',f'actual_partner_option/{o["selected_sector"]}']
            if trace['all_independent_cells']:keys.append('native_reach_witness/attained_path_in_atlas')
            for k in keys:
                c=bins.setdefault(k,Counter());c.update(dict(offered=1,touched=bool(hit),paid=own,paid_answered=reply))
    return {k:dict(v) for k,v in bins.items()}


def physical_summary(doc):
    scope=physical.exposure([physical.receipts(c,r,'ordinary') for c,r in zip(doc['cards'][:len(doc['rows'])],doc['rows'],strict=True)])
    unresolved_far=[]
    for r in doc['rows']:
        pos=r['placements']; delivered={o['leg'] for o in pos['delivered']}; requested={o['leg'] for o in pos['requested']}
        for o in pos['delivered']:
            k=o['leg']+1
            if o['near_landed'] and k not in delivered:
                unresolved_far.append(dict(id=r['shot']['id'],leg=k,legitimate_preceding_own_landing=True,
                                           next_request_exists=k in requested,native_end=r['tt287']['physical_terminal'],
                                           safety_cap=r['tt287']['normal_cap'],event=r['events'][-1]))
    return dict(**scope,coverage=sectors(doc),unanswered_legal_near_returns=unresolved_far,
                legal_streaks=[legal_streak(r) for r in doc['rows']])


def legal_streak(r):
    track=r['score']['shots']; longest=0; now=0; side=0
    for q in track:
        current=q['side']; now=now+1 if current==-side else 1; side=current
        longest=max(longest,now)
    if len(track)!=r['score']['learner']+r['score']['opponent']:
        raise ValueError('Claimed rally is not the actual active ledger')
    return dict(release=r['shot']['id'],longest_native_alternating_legal=longest,own=r['score']['learner'],
                powered=r['score']['opponent'],actual_duration_s=r['tt243']['native_game_s'],
                real_end=r['tt287']['physical_terminal'],counted_cap=r['tt287']['normal_cap'])


def practice_report():
    p=t.seal();n=len(_read(t.LIVE)['rows']); data=t.validate_training(t.LIVE,n)
    by_phase=[];points=[]
    for j,r in enumerate(data['rows']):
        points.append(dict(index=j+1,id=r['shot']['id'],paid=r['score']['learner'],far=r['score']['opponent'],
                           state=r['memory'],fragments=r['planner'].get('credited_fragments',0),
                           steps=len(r['actions']),native_s=r['tt243']['native_game_s'],cpu_s=r['runtime_cpu_s']))
    for j in range(0,n,6):
        rows=data['rows'][j:j+6];cards=data['cards'][j:j+6]
        q=physical_summary(dict(rows=rows,cards=cards))
        by_phase.append(dict(scope=[j+1,j+len(rows)],ordinary_point_summary=q,
                             written=sum(r['planner'].get('credited_fragments',0) for r in rows)))
    out=dict(protocol=_hash(t.PLAN),practice_tape_sha256=_hash(t.LIVE),npz_sha256=_hash(G.weights(t.LIVE)),
             actual_points=n,all=physical_summary(data),segments=by_phase,points=points,
             retention=retention(t.SIX,t.LIVE,sum(r['fragments'] for r in points)))
    if n>=12:
        middle=t.validate_training(t.MID,12)
        if list(middle['rows'])!=data['rows'][:12]:raise ValueError('Half-course snapshot was not cut from the same stream')
        out['midpoint']=dict(tape_sha256=_hash(t.MID),npz_sha256=_hash(G.weights(t.MID)),
                             actual_point=12,bank=middle['rows'][-1]['memory']['after'],
                             retention=retention(t.SIX,t.MID,sum(r['fragments'] for r in points[:12])))
    dest=t.ROOT/('practice-results.json' if n==t.DOSE else 'practice-progress.json')
    _write(dest,out)
    print('TT371 practice',out['actual_points'],out['all']['total'],out['retention'],flush=True)
    return out


def frozen(path,source,deck,plan):
    data=physical.complete(path,deck['assessment'],source)
    want=_read(source)['rows'][-1]['memory']['after']
    with np.load(G.weights(source)) as a,np.load(G.weights(path)) as b:
        if (int(b['serial'])!=int(a['serial'])+len(deck['assessment']) or
            any(not np.array_equal(a[k],b[k]) for k in ('states','goals','tags'))):
            raise ValueError('Frozen model or serial changed')
    if (data['mode']!='frozen' or data['plan_sha256']!=_hash(plan) or data['cap']!=deck['cap'] or
        any(r['memory']!={'before':want,'after':want} or r['shot']!=deck['shots'][str(c['id'])] or
            any(q['portfolio']!=h.portfolio('ordinary',c,q['leg']) for q in r['placements']['requested'])
            for r,c in zip(data['rows'],data['cards'],strict=True))):
        raise ValueError('Wrong assessed release, attained bank, complete cap, or ordinary opponent')
    return data


def baseline():
    p=t.seal();role=t.ROOT/'fresh-six.json.gz'
    d=frozen(role,t.SIX,p['decks']['fresh'],t.subplan('fresh'))
    v=physical_summary(d)
    _write(t.ROOT/'fresh-six-results.json',dict(protocol=_hash(t.PLAN),tape=_hash(role),
                                               checkpoint=_hash(G.weights(role)),standalone_control=v))
    print('TT371 baseline',v['own'],v['far'],v['median'],v['native_counts'],flush=True)
    return v


def promotion(before, after, pairing):
    checks=dict(median_at_least_one_up=after['median']-before['median']>=1.,
                threshold_five_not_worse=after['five_or_more']>=before['five_or_more'],
                paired_more_wins_than_losses=pairing['score_delta']['better']>pairing['score_delta']['worse'],
                robust_total_without_largest_absolute_pair=pairing['total_delta_without_largest_absolute_pair']>0,
                no_exact_already_paid_and_answered_lost=not pairing['exact_loss'])
    return dict(criteria=checks,passed=all(checks.values()))


def report():
    p=t.seal();actual=practice_report()
    if actual['actual_points']!=t.DOSE:raise ValueError('Only complete practice is evaluated')
    plans={'fresh':t.subplan('fresh'),'reuse':t.subplan('reuse')}
    paths={'fresh-six':(t.ROOT/'fresh-six.json.gz',t.SIX,'fresh',plans['fresh']),
           'fresh-final':(t.ROOT/'fresh-final.json.gz',t.LIVE,'fresh',plans['fresh']),
           'reuse-entrance':(Path(p['base']['reuse']['fresh-entry']),t.ENTRANCE,'reuse',t.t.deck('fresh-ordinary')),
           'reuse-six':(Path(p['base']['reuse']['fresh-ordinary-trained']),t.SIX,'reuse',t.t.deck('fresh-ordinary')),
           'reuse-final':(t.ROOT/'reuse-final.json.gz',t.LIVE,'reuse',plans['reuse'])}
    if (t.ROOT/'fresh-middle.json.gz').exists():
        paths['fresh-middle']=(t.ROOT/'fresh-middle.json.gz',t.MID,'fresh',plans['fresh'])
    outcome={};raw={};seen={}
    for phase,(f,source,scope,plan) in paths.items():
        z=frozen(f,source,p['decks'][scope],plan);raw[phase]=z;outcome[phase]=physical_summary(z)
        seen[phase]=dict(tape=str(f),sha256=_hash(f),weights_sha256=_hash(G.weights(f)))
    def pair(a,b):return physical.pair(raw[a],raw[b],outcome[a],outcome[b])
    paired={f'{u}_to_{v}':pair(u,v) for u,v in [('reuse-entrance','reuse-six'),('reuse-entrance','reuse-final'),
                                                       ('reuse-six','reuse-final'),('fresh-six','fresh-final')]}
    if 'fresh-middle' in raw:
        paired.update(fresh_six_to_middle=pair('fresh-six','fresh-middle'),fresh_middle_to_final=pair('fresh-middle','fresh-final'))
    gate=promotion(outcome['fresh-six'],outcome['fresh-final'],paired['fresh-six_to_fresh-final'])
    out=dict(protocol=_hash(t.PLAN),practice_results_sha256=_hash(t.ROOT/'practice-results.json'),
             held_inputs=seen,held=outcome,paired=paired,promotion=gate)
    _write(t.ROOT/'results.json',out)
    for phase,row in outcome.items():print(phase,row['own'],row['far'],row['median'],row['five_or_more'])
    print('TT371 recommendation gate',gate,flush=True)
    return out


def witness():
    p=t.seal();d=t.validate_training(t.LIVE,t.DOSE)
    r=max(d['rows'],key=lambda z:(legal_streak(z)['longest_native_alternating_legal'],z['score']['learner']))
    actual=deepcopy(r)
    for label in actual['tt278']:label.pop('tt352')  # observer-only high field is not part of the old CAD runner
    with h.old.base.native.driver.enabled():verified=G.fresh.replay_record('ordinary-full-active-practice',d,actual)
    if verified['clearance']['penetration_samples']:
        raise ValueError('Actual movements collided with table or body')
    _write(t.ROOT/'longest-native-witness.json',dict(protocol=_hash(t.PLAN),source_tape=_hash(t.LIVE),
                                                  streak=legal_streak(r),verification=verified))
    return verified


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('phase',choices=('baseline','practice','report','witness'))
    {'baseline':baseline,'practice':practice_report,'report':report,'witness':witness}[p.parse_args().phase]()
