"""Resample real reactive futures after two retained, physically earned receives."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt556_relative_replication as D
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt560_conditional_future')
PLAN=ROOT/'protocol.json'
SEED=560201
S=D.S
ORIGINAL_DRAW=S.C.plan.DRAW
ORIGINAL_PLAYER=D.live.Player


def source(anchor,role):
    return _read(Path(anchor['sources'][role]))['points'][0]


def draw(card,leg,seed):
    # The evaluator's lottery is never a pupil observation. The normal TT478
    # request solver still sees the actual current outgoing ball and body.
    return ORIGINAL_DRAW(card if leg<2 else dict(card,reply_seed=seed),leg)


def retained(point):
    first=point['placements']['delivered'][:2]
    if len(first)!=2 or not all(r['near_landed'] and r['near_contact'] for r in first):
        raise ValueError('Two real paid source receives required')
    return [S.V.T.origin.arrival(point['events'],r) for r in first]


def seal():
    if PLAN.exists():return check()
    p=D.seal();r=_read(D.RESULT)
    compact=dict(id=3719,index=0,stage='retention',width='compact',reason='Known53versus2record; conditional question, not new start',
        sources=dict(stock=p['prior_sources'][0],learned=str(D.path('retention',0,'learned'))))
    # First prospective lateral row with both first two paid, exact shared
    # incoming, a changed second stroke, and no original learned score gain.
    eligible=[q for q in r['fresh']['rows'] if q['width']=='lateral' and q['scores'][0]==q['scores'][1]
        and min(q['scores'])>=2 and q['trajectory'][0]['prior_paid']==1
        and len(q['paired']['exact_receipts'])>=2
        and all(z['point']==0 and z['legal']==[True,True] for z in q['paired']['exact_receipts'][:2])]
    lateral=min(eligible,key=lambda q:q['index'])
    if lateral['id']!=5984:raise ValueError('Unexpected archive enrollment')
    anchors=[compact,dict(id=lateral['id'],index=lateral['index'],stage='fresh',width='lateral',
        reason='First eligible neutral lateral2versus2; both originally fail third, before new futures opened',
        sources={role:str(D.path('fresh',lateral['index'],role)) for role in ('stock','learned')})]
    used=set();rng=np.random.default_rng(SEED)
    for anchor in anchors:
        a,b=[source(anchor,role) for role in ('stock','learned')]
        if a['card']!=b['card'] or a['shot']!=b['shot'] or retained(a)!=retained(b):
            raise ValueError('Anchor does not share its real first two incoming balls')
        used.update((a['card']['seed'],a['card']['reply_seed']))
        anchor['original_scores']=[len(q['counted_times']) for q in (a,b)]
        anchor['card']=a['card'];anchor['shot']=a['shot'];anchor['first_two_arrival_sha256']=retained(a)
        anchor['streams']=[]
        for i in range(8):
            while (seed:=int(rng.integers(1,2**30))) in used:pass
            used.add(seed)
            targets=[list(draw(a['card'],leg,seed)) for leg in range(12)]
            if targets[:2]!=[list(ORIGINAL_DRAW(a['card'],leg)) for leg in range(2)]:raise ValueError('Opening request changed')
            anchor['streams'].append(dict(index=i,reply_seed=seed,first_twelve_requests=targets))
    files=[Path(__file__),D.PLAN,D.RESULT,D.F.TRAIN,Path(D.F.__file__),Path(D.live.__file__),
        Path(S.V.__file__),S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),
        Path(S.C.plan.__file__),Path(S.C.speed.__file__),Path(p['prior_assessment']),
        *[Path(f) for a in anchors for f in a['sources'].values()]]
    out=dict(schema='tt560_conditional_continuous_future_resampling_v1',seed=SEED,core=2,niceness=5,
        anchors=anchors,pins={str(f):_hash(f) for f in files},
        schedule='Two known anchors x eight independently preassigned continuous request streams x both whole frozen policies. '
            'Re-run each original legitimate serve with actual30Hz stereo/60Hzjoint; no snapshots, forced near actions, joining or policy selection. '
            'Stock/learned order alternates by stream and anchor. No extra seed after mixed or negative evidence.',
        boundary='Requests legs0and1 unchanged. From leg2 onward use the preassigned future reply_seed with original continuous compact/lateral law. '
            'Ordinary TT478 draws leg2 immediately after second own blade contact, before its later official legal far bounce. '
            'Preserve that timing; never force contact or delay the request until award. Require first two actual incoming hashes and each role signed/event prefix '
            'through second contact to match the original. Both second shots must subsequently earn official award; exceptions kept separately without resampling.',
        actor='Original TT503 or exact frozenTT553 reads current public ball fit, real encoders/reference and its own causal history only. '
            'No seed/width/leg/request/native geometry/reward or near simulator enters actor. Original full30Hz optical sensor, no TT546ROI in this pass.',
        endpoint='Primary: natural terminal of this same physical point, or unchanged native24kclock timeout. '
            'Count actual future paid and physically answered from third receive, first-next paid probability, reaches3and5, median, zeroafterprefix, '
            'no future offer, own loss and opponent fault separately. Common REQUESTS do not imply common physically realized incoming after second stroke. '
            'Separate secondary fullstreak: after any legal winner/let/no-feed use exact original assigned TT556 win-carry schedule, original subsequent '
            'serve cards and request seeds, without extra service credit. No ad hoc joined source; future seed changes point0only.',
        hypothesis='If changed second stroke plus later whole policy creates a broadly more returnable future,3719 should improve across most new futures rather '
            'than only its previously seen seed. Lateral5984 guards against interpreting one compact record as a universal afterstate benefit. '
            'This estimates combined whole-policy conditional performance, not the isolated causal effect of second stroke.',
        decision='Consider robust reward-trained afterstate targets only if3719 future paid median and first-next paid probability improve, with gains in>=6of8 '
            'paired streams and no lateral median/first-next reduction. Otherwise retain evidence but no new selection/seed/gate sweep. '
            '32 assigned original native streaks plus four source preflights. Any naturally attained>=100 untruncated actual point gets independent signed replay/clearance; '
            'it remains conditional physical evidence, never a fresh representative record or median claim.',
        estimated_cost='Expected5to10processCPUminutes for32firstpoints from current archived1to2CPUseconds/return plus openings, plus earned original-schedule carry. '
            'Each original point retains its native24kclock limit; all long or censored tails retained, not terminated based on score.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT560 frozen source changed:{f}')
    return p


def prefix_check(row,original):
    second=original['placements']['delivered'][1]['near_contact']
    n=int(second['step'])+1
    actual=row['placements']['delivered']
    if len(actual)<2:raise ValueError('Retained second delivery disappeared')
    criteria=dict(signed=digest_json(row['actions'][:n])==digest_json(original['actions'][:n]),
        events=digest_json([e for e in row['events'] if e['time']<=second['time']])==
            digest_json([e for e in original['events'] if e['time']<=second['time']]),
        arrivals=[S.V.T.origin.arrival(row['events'],r) for r in actual[:2]]==retained(original),
        contact=[r['near_contact'] for r in actual[:2]]==[r['near_contact'] for r in original['placements']['delivered'][:2]])
    if not all(criteria.values()):raise ValueError(f'Original retained prefix differs:{criteria}')
    return dict(checks=criteria,controls=n,second_contact_s=second['time'],
        second_award_paid=bool(actual[1]['near_landed']),
        third_request_s=next((r['time_s'] for r in row['placements']['requested'] if r['leg']==2),None))


def point(anchor,role,seed,*,preflight=False):
    public=[]
    def factory(_role):
        actor=D.F.Player('learned') if role=='learned' else ORIGINAL_PLAYER('stock')
        command=actor.command
        def observed(x,q,ref,*rails):
            u=command(x,q,ref,*rails)
            public.append(dict(t=len(public),x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist()))
            return u
        actor.command=observed
        return actor
    law=lambda card,leg:draw(card,leg,seed)
    base=source(anchor,role)
    # Scoped replacement changes only the evaluator's future lottery. The
    # normal point routine verifies every physically requested target.
    with patch.object(D.live,'Player',factory),patch.object(S.C.plan,'DRAW',law):
        row=D.live.point(base['card'],base['shot'],role,0,0)
    proof=prefix_check(row,base)
    if preflight:
        exact={k:digest_json(row[k])==digest_json(base[k]) for k in ('actions','events','placements','counted_times','terminal')}
        if not all(exact.values()):raise ValueError(f'Unchanged full role fails source parity:{exact}')
        proof['entire_original_point_exact']=exact
    outcomes=rally_outcomes(row['events']);future=outcomes[2:]
    row.update(public_demonstration=public,retained_prefix=proof,
        future=dict(offers=len(future),paid=sum(r['legal'] for r in future),answered=sum(r['powered'] for r in future),
            first_paid=None if not future else future[0]['legal'],
            no_future_offer=not future,zero_paid=not any(r['legal'] for r in future)),
        future_seed=seed,original_source=anchor['sources'][role],original_source_sha256=_hash(Path(anchor['sources'][role])))
    return row


def dest(anchor,index,role):return ROOT/f"{anchor['id']}-{index:02d}-{role}.json.gz"


def carry(anchor,role,tape,path):
    """Keep conditional point and legitimate assigned whole-streak endpoints apart."""
    plan=D.seal()
    deck=_read(Path(plan['prior_assessment'])) if anchor['stage']=='retention' else plan['decks']['fresh']
    points=tape.get('points',[tape['record']]);count=points[-1]['closing_count'];reason=points[-1]['reason']
    while reason not in ('arm_fault','timeout'):
        j=len(points);card,shot=S.match.serve(deck,anchor['index'],j)
        q=D.point(card,shot,role,j,count)
        points.append(q);count=q['closing_count'];reason=q['reason']
        tape.update(points=points,returns=count,complete=reason=='arm_fault')
        _write(path,tape)
    out=dict(points=points,returns=count,complete=reason=='arm_fault')
    if reason!='timeout':S.match.verify_stream(out,deck,anchor['index'])
    return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();S.C.worker([p['core']])
    # Current optical/actor actions fully reproduce both complete known points,
    # separately for stock and learned, before opening any new future stream.
    for anchor in p['anchors']:
        for role in ('stock','learned'):
            f=ROOT/f"parity-{anchor['id']}-{role}.json.gz"
            if not f.exists():
                q=point(anchor,role,anchor['card']['reply_seed'],preflight=True)
                _write(f,dict(protocol_sha256=_hash(PLAN),role=role,record=q))
            print('TT560 source parity',anchor['id'],role,flush=True)
    for i in range(8):
        for k,anchor in enumerate(p['anchors']):
            roles=('stock','learned') if (i+k)%2==0 else ('learned','stock')
            for role in roles:
                f=dest(anchor,i,role)
                if not f.exists():
                    row=point(anchor,role,anchor['streams'][i]['reply_seed'])
                    # Persist first point before any legitimate carry, so interruption
                    # cannot erase its primary conditional endpoint.
                    _write(f,dict(protocol_sha256=_hash(PLAN),role=role,index=i,record=row,carry_finished=False))
                q=_read(f)
                if q['protocol_sha256']!=_hash(PLAN):raise ValueError('Stale future receipt')
                if not q.get('carry_finished'):
                    q.update(carry(anchor,role,q,f),carry_finished=True)
                    _write(f,q)
                r=q['record']
                print('TT560 future',anchor['id'],i,role,r['closing_count'],r['reason'],r['future'],'streak',q['returns'],flush=True)
                report()
    _write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


def report():
    p=check();groups=[]
    for anchor in p['anchors']:
        rows=[]
        for i in range(8):
            files=[dest(anchor,i,r) for r in ('stock','learned')]
            if not all(f.exists() for f in files):continue
            tapes=[_read(f) for f in files];rec=[q['record'] for q in tapes]
            rows.append(dict(index=i,reply_seed=anchor['streams'][i]['reply_seed'],
                future=[r['future'] for r in rec],all_paid=[len(r['counted_times']) for r in rec],
                reason=[r['reason'] for r in rec],second_paid=[r['retained_prefix']['second_award_paid'] for r in rec],
                controls=[len(r['actions']) for r in rec],cpu_s=[r['point_cpu_s'] for r in rec],
                whole_streak=[q.get('returns') for q in tapes],carry_finished=[q.get('carry_finished',False) for q in tapes],
                whole_complete=[q.get('complete',False) for q in tapes]))
        roles={}
        for k,role in enumerate(('stock','learned')):
            a=[r['future'][k] for r in rows];counts=[r['paid'] for r in a]
            roles[role]=dict(paid=counts,median=float(np.median(counts)) if a else None,total=sum(counts),
                first_next_paid=sum(r['first_paid'] is True for r in a),
                zero_paid=sum(r['zero_paid'] for r in a),no_future_offer=sum(r['no_future_offer'] for r in a),
                reached3=sum(v>=3 for v in counts),reached5=sum(v>=5 for v in counts),
                answered=sum(r['answered'] for r in a),censored=sum(r['reason'][k]=='timeout' for r in rows),
                own_fault=sum(r['reason'][k]=='arm_fault' for r in rows),opponent_miss=sum(r['reason'][k]=='opponent_miss' for r in rows))
            whole=[r['whole_streak'][k] for r in rows if r['whole_complete'][k]]
            roles[role]['whole_streak_complete_scores']=whole
            roles[role]['whole_streak_median']=float(np.median(whole)) if whole else None
        groups.append(dict(id=anchor['id'],width=anchor['width'],pairs=len(rows),rows=rows,roles=roles,
            paired_wins=sum(r['future'][1]['paid']>r['future'][0]['paid'] for r in rows),
            paired_losses=sum(r['future'][1]['paid']<r['future'][0]['paid'] for r in rows),
            second_award_exceptions=[r['index'] for r in rows if not all(r['second_paid'])]))
    complete=all(g['pairs']==8 and all(all(r['carry_finished']) for r in g['rows']) for g in groups)
    decision=None
    if complete:
        compact,lateral=groups
        valid=all(not g['second_award_exceptions'] and not any(r['censored'] for r in g['roles'].values()) for g in groups)
        def improves(g):
            a,b=[g['roles'][r] for r in ('stock','learned')]
            return b['median']>a['median'] and b['first_next_paid']>a['first_next_paid']
        a,b=[lateral['roles'][r] for r in ('stock','learned')]
        decision=bool(valid and improves(compact) and compact['paired_wins']>=6 and b['median']>=a['median']
            and b['first_next_paid']>=a['first_next_paid'])
    out=dict(protocol_sha256=_hash(PLAN),complete=complete,afterstate_training_gate=decision,groups=groups,
        scope='Conditional whole-policy reactive futures on two known anchors. Original full30Hz pixels. No fresh-start, isolated-second-stroke or acquired-learning claim.')
    _write(ROOT/'results.json',out);return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'));q=a.parse_args()
    result=globals()[q.stage]()
    if q.stage=='seal':print(_hash(PLAN),[r['id'] for r in result['anchors']],flush=True)
