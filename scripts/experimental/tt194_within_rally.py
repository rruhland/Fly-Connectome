"""Depth-three native causal comparison of frozen, already-earned motor memory."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np
from hashlib import sha256

from . import tt187_continued_ordinary_skill as source
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent_audit import guarded
from .tt39_carry_joints import Carried
from .tt41_shallow_grip import GripClearance
from .tt49_cumulative_memory import load_rows
from .tt54_training_speedups import enabled
from .tt111_course_report import paired_delta, validate
from .tt120_native_continuation import ContinuePlayer
from .tt125_first_three import previous_states

ROOT=Path('artifacts/tt194_within_rally')
PLAN=ROOT/'protocol.json'
DATA={j:ROOT/f'paired-{j}.json.gz' for j in (1,2)}
REPORT={j:ROOT/f'result-{j}.json' for j in (1,2)}
WITNESSES=ROOT/'native-witnesses.json.gz'
TT=source.campaign.stream.learner
course,season=TT.course,TT.season
mpc=course.mpc
AT=3
N=8
CAP=240


def snapshot(n):
    return source.START if not n else source.ROOT/f'live-{n:02d}.json.gz'


def weights(p):
    return p.with_suffix('').with_suffix('.npz')


def legal_own(events):
    # Exactly one launch bounce precedes all intentional near racket returns.
    return [e for e in events if e['kind']=='legal_return' and e['side']==1][1:]


def seal():
    d=_read(snapshot(36))
    fixed=_read(source.PLAN)
    if d['cards']!=fixed['practice'] or len(d['rows'])!=36 or d['mode']!='live' or d['cap']!=CAP:
        raise ValueError('Expected an immutable completed TT187 practice interval')
    patients=[];order=[]
    for i,r in enumerate(d['rows']):
        paid=legal_own(r['events'])
        if len(paid)!=r['score']['learner']:
            raise ValueError('Point eligibility is not the actual referee count')
        c=d['cards'][i]
        third=paid[AT-1] if len(paid)>=AT else None
        order.append(dict(index=i,release=c['id'],third=third))
        if third is not None:
            end=(i//12+1)*12
            t=third['step']-1
            patients.append(dict(index=i,source_block=end,card=c,clock=t,third=third,
                                 actions=digest_json(r['actions'][:t+1]),
                                 events=digest_json([e for e in r['events'] if e['step']<=t+1]),
                                 point_start=r['memory']['before']))
            if len(patients)==2*N:break
    if len(patients)!=2*N or len({v['card']['id'] for v in patients})!=2*N:
        raise ValueError('Require two consecutive, release-disjoint blocks of actual depth-three eligibility')
    refs=[source.PLAN,mpc.BANK,course.PRACTICE,course.OPTIC,season.fresh.RISK]
    for n in (0,12,24,36):refs.extend((snapshot(n),weights(snapshot(n))))
    locked=dict(schema='tt194-native-frozen-at-third-depth-v1',files={str(p):_hash(p) for p in refs},
        scans=order,blocks=[patients[:N],patients[N:]],cap=CAP,ready=d['ready'],
        assignment='Use the first eight assigned TT187 original-active games whose factual native point actually '
                   'reaches three own scored returns. Do not filter based on what comes next. The repeat is the next '
                   'eight eligible assigned games, fixed independently of the first block result. No artificial draw '
                   'or ball state. Zero-length suffixes count.',
        branches='Both arms run the exact historical live learner/self-contained ordinary camera and encoder/control '
                 'history through the natural third paid update from the actual start bank. Then freeze both banks '
                 'until the ordinary physical point ends or at the preexisting 240-total-return cap. One branch '
                 'retains its actual in-point motor experience so far, one restores the exact entrance bank. '
                 'All prior choices, perception, posture, controller/RNG state, fresh-frame/search/draw cadence, '
                 'ongoing opponent stroke and every subsequent seed remain as they were.',
        replication_rule='Replicate if |paired sum of own suffix returns| >= 8, at least 3 games agree with that '
                         'direction, and directional wins exceed opposite wins by at least 2. No replacement games. '
                         'Independently replay any rescued/lost identical delivery and the largest absolute exemplar.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=locked:raise ValueError('Changed preregistered denominator or source')
    if not PLAN.exists():_write(PLAN,locked)
    return locked


def history(plan,block):
    cases=plan['blocks'][block-1]
    need={s['source_block'] for s in cases}
    initial={}
    for end in sorted(need):
        a,b=snapshot(end-12),snapshot(end)
        x,y=_read(a),_read(b)
        if end>12 and (x['cards']!=y['cards'] or x['rows']!=y['rows'][:end-12]):
            raise ValueError('Original ordinary snapshots disagree on historical prefix')
        if len(y['rows'])!=end:raise ValueError('Wrong immutable game-boundary archive')
        first,final=load_rows(a),load_rows(b)
        with np.load(weights(a)) as z:serial=int(z['serial'])
        offset=end-12
        rs=y['rows'][offset:end]
        ys=previous_states(first,final,rs,serial)
        for i,(r,entry) in enumerate(zip(rs,ys,strict=True)):
            key=offset+i
            if not any(v['index']==key for v in cases):continue
            initial[key]=dict(row=r,serial=serial+i,bank=entry)
    if len(initial)!=N:raise ValueError('Could not prove all actual point-start banks')
    return initial


def current_public(model):
    e=model.engine.latest
    return dict(rng=digest_json(model.rng.bit_generator.state),
                previous_encoder=None if model.engine.previous is None else model.engine.previous.tolist(),
                reference=model.engine.reference.tolist(),temporal_window=digest_json([s.tolist() for s in model.samples]),
                last_rgb=None if e is None else dict(t=float(e.time),p=np.asarray(e.position).tolist(),
                                                   v=np.asarray(e.velocity).tolist(),rms=float(e.rms),
                                                   depth_sigma=float(e.depth_sigma),bounced=bool(e.bounced)),
                warm=None if model.best is None else digest_json(model.best.tolist()),
                next=model.next,plan_tick=model.tick,lease=model.lease,bounced=model.engine.bounced,
                search_receipt=digest_json(model.notes))


def native_fingerprint(arena):
    kind=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.zeros(mujoco.mj_stateSize(arena.model,kind))
    mujoco.mj_getState(arena.model,arena.data,state,kind)
    return sha256(state.tobytes()).hexdigest()


def play(arena,res,model,raw,ready,spec,cfg,role,guard):
    old=cfg['row'];card=spec['card']
    model.priors.online.clear()
    model.priors.online.extend(cfg['bank'])
    model.serial=cfg['serial']
    if model.priors.digest()!=spec['point_start']:raise ValueError('Original point-start bank did not restore')
    arena.sample_clearance(False)
    take=model.priors.keep
    event={}
    first_change=None
    exchanges=0
    original_exchange=arena.exchange
    earned_counter=[]

    def exact_prefix(u,far):
        nonlocal exchanges,first_change
        if exchanges<=spec['clock']:
            if np.asarray(u).tolist()!=old['actions'][exchanges]:
                raise ValueError(f'Historical command mismatch before memory intervention on {card["id"]}/{exchanges}')
        elif first_change is None and (exchanges>=len(old['actions']) or np.asarray(u).tolist()!=old['actions'][exchanges]):
            first_change=exchanges
        result=original_exchange(u,far)
        exchanges+=1
        if event and arena.clearance_result()['penetration_samples']:
            raise ValueError(f'Native CAD intrusion on {card["id"]}/{role}')
        return result

    def keep(tape,label):
        if event:return 0
        if int(label[-1]) != len(earned_counter)+1:
            raise ValueError('Earned motor lessons are not at consecutive own scores')
        new=take(tape,label)
        earned_counter.append(new)
        if label[-1]==AT:
            t=tape[-1][0]
            if t!=spec['clock'] or digest_json(arena.events)!=spec['events']:
                raise ValueError('Physical prefix and score boundary do not reproduce the ordinary point')
            earned=model.priors.digest()
            expected=audit(arena.events,opening_side=1)
            if expected['learner']!=AT:raise ValueError('Simultaneous event changed the eligibility depth')
            event.update(tick=t,time=float(arena.data.time),actual_legal_score=spec['third'],
                         placement_requests=deepcopy(arena.partner.requests),opponent=expected['opponent'],
                         fresh_at_own_returns=earned_counter.copy(),start=spec['point_start'],earned=earned,
                         actions=spec['actions'],events=spec['events'],
                         attained_integration_sha256=native_fingerprint(arena),
                         arrived_q=arena.joints.tolist(),public=current_public(model))
            if role=='restore':
                model.priors.online.clear()
                model.priors.online.extend(cfg['bank'])
            guarded(arena,guard)
        return new

    with patch.object(model.priors,'keep',keep),patch.object(arena,'exchange',exact_prefix):
        row=mpc.play(arena,*res,ready,card,old['shot'],raw,model,course.OPTIC,'live',CAP)
    if not event or event['actions']!=digest_json(row['actions'][:spec['clock']+1]):
        raise ValueError('No exact online third-return acquisition')
    final=validate(card,row)
    if row['memory']['before']!=event['start'] or row['memory']['after']!=event['earned' if role=='retain' else 'start']:
        raise ValueError('A frozen branch made unexpected additional writes')
    if row['planner'].get('credited_fragments',0)!=sum(event['fresh_at_own_returns']):
        raise ValueError('Unobserved post-fork lesson')
    tnow=float(arena.data.time)
    samples=arena.clearance_result()
    if samples['samples']!=round((tnow-event['time'])/arena.model.opt.timestep):
        raise ValueError('Unaudited native suffix integration')
    terminal=next((e for e in reversed(row['events']) if e['kind'] in ('point','timeout','let')),
                  row['events'][-1])
    row.update(role=role,landmark=event,remainder=dict(own=final['learner']-AT,
              opponent=final['opponent']-event['opponent'],seconds=tnow-event['time'],
              ticks=len(row['actions'])-event['tick']-1),first_vs_factual=first_change,
              clearance=samples,terminal=terminal,
              termination='native' if terminal['kind']=='point' else 'cap_or_timeout')
    return row


def run(block):
    if block==2 and not _read(REPORT[1])['replicate']:
        raise ValueError('The first eight did not meet the frozen repeat criterion')
    plan=seal()
    expected=_hash(PLAN)
    out=_read(DATA[block]) if DATA[block].exists() else dict(protocol=expected,block=block,rows=[],cpu_s=0.)
    if out['protocol']!=expected or out['block']!=block:raise ValueError('Different preassigned trial')
    before=process_time();old=out['cpu_s']
    ready=plan['ready']
    histories=history(plan,block)
    ranking=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    held={c['id'] for c in _read(source.PLAN)['practice']}
    with np.load(mpc.BANK) as f:raw=mpc.DeepField(f,'local')
    with enabled(),mpc.centered(ready):
        arena=mpc.arena();resources=mpc.resources(arena)
        guard=GripClearance(arena.model,stock=True)
        with patch.object(mpc,'Fragments',lambda f,e:Carried(f,e,practice=[course.PRACTICE],held=held)):
            model=ContinuePlayer(mpc.BANK,raw,coverage=ranking,variant='elastic',budget=28)
        try:
            for spec in plan['blocks'][block-1][len(out['rows']):]:
                row={'spec':spec}
                try:
                    for mode in ('retain','restore'):
                        row[mode]=play(arena,resources,model,raw,ready,spec,histories[spec['index']],mode,guard)
                    if row['retain']['landmark']!=row['restore']['landmark']:
                        raise ValueError('Exact native and public/RNG histories differed at the matched fork')
                except ValueError as exc:
                    row=dict(spec=spec,invalid=str(exc))
                out['rows'].append(row)
                out.update(cpu_s=old+process_time()-before,complete=len(out['rows'])==N)
                _write(DATA[block],out)
                if 'invalid' in row:print(spec['index']+1,spec['card']['id'],'INVALID',row['invalid'],flush=True)
                else:print(spec['index']+1,spec['card']['id'],
                           [row[mode]['remainder']['own'] for mode in ('retain','restore')],flush=True)
        finally:
            model.close()
            resources[0].close()
            arena.close()


def common(row):
    got=[]
    a,b=(row[k] for k in ('restore','retain'))
    for x,y in zip(a['placements']['delivered'][AT:],b['placements']['delivered'][AT:]):
        if x['leg']!=y['leg'] or not x['near_bounce']:continue
        if any(x[k]!=y[k] for k in ('far_contact','near_bounce')):continue
        t=x['far_contact']['step']-1
        n=min(o['near_contact']['step'] if o['near_contact'] else len(r['actions'])
              for r,o in ((a,x),(b,y)))
        got.append(dict(leg=x['leg'],restore=x['near_landed'],retain=y['near_landed'],
                         changed_commands=a['actions'][t:n]!=b['actions'][t:n],
                         incoming_sha256=digest_json([x['far_contact'],x['near_bounce']]),
                         actual_opponent_answered=[bool(o['near_landed'] and len(r['placements']['delivered'])>o['leg']+1)
                                                  for r,o in ((a,x),(b,y))]))
    return got


def distribution(vals):
    return dict(sum=sum(vals),mean=float(np.mean(vals)),median=float(np.median(vals)),
                minimum=min(vals),maximum=max(vals),zero=sum(v==0 for v in vals),values=vals)


def qualify(delta):
    up=sum(v>0 for v in delta);down=sum(v<0 for v in delta);n=sum(delta)
    return len(delta)==N and ((n>=8 and up>=3 and up-down>=2) or (n<=-8 and down>=3 and down-up>=2))


def report(block):
    raw=_read(DATA[block]);valid=[x for x in raw['rows'] if 'invalid' not in x]
    if not valid:raise ValueError('No valid causal pairs to summarize')
    lines=[];meas=Counter();by_scope={}
    for row in valid:
        v,z=(row[k] for k in ('retain','restore'))
        t=v['landmark']
        ok=common(row)
        for q in ok:meas[f"{int(q['restore'])}_to_{int(q['retain'])}"]+=1
        if v['actions']==z['actions']:div=None
        else:div=next((i for i,(a,b) in enumerate(zip(v['actions'],z['actions'])) if a!=b),
                      min(len(v['actions']),len(z['actions'])))
        lines.append(dict(slot=row['spec']['index']+1,release=row['spec']['card']['id'],
                          windows=t['fresh_at_own_returns'],same_incoming=ok,first_different_command=div,
                          retain=v['remainder'],restore=z['remainder'],own_delta=v['remainder']['own']-z['remainder']['own'],
                          terminal=[v['terminal'].get('reason',v['terminal']['kind']),z['terminal'].get('reason',z['terminal']['kind'])]))
    d=[v['own_delta'] for v in lines]
    agg=paired_delta(d)
    for name in ('retain','restore'):
        by_scope[name]={f:distribution([r[name][f] for r in lines]) for f in ('own','opponent','seconds','ticks')}
        by_scope[name]['non_native']=sum(r[name]['termination']!='native' for r in valid)
    result=dict(block=block,source=_hash(DATA[block]),observed=len(raw['rows']),valid=len(valid),
                invalid=[dict(spec=r['spec'],reason=r['invalid']) for r in raw['rows'] if 'invalid' in r],
                own_delta=agg,own_pair_distribution=distribution(d),arms=by_scope,shared_exact_arrivals=dict(meas),
                same_arrival_rescues=sum(not r['restore'] and r['retain'] for v in lines for r in v['same_incoming']),
                same_arrival_losses=sum(r['restore'] and not r['retain'] for v in lines for r in v['same_incoming']),
                prefix_elapsed_s=sum(r['retain']['landmark']['time'] for r in valid),
                cpu_s=raw['cpu_s'],rows=lines,complete=raw['complete'],
                replicate=raw['complete'] and qualify(d))
    _write(REPORT[block],result)
    print('block',block,'valid',len(valid),'paired own suffix delta',agg,'exact arrivals',dict(meas),
          'replicate',result['replicate'],flush=True)
    return result


def verify(block):
    q=_read(REPORT[block])
    p=_read(DATA[block]);plan=_read(PLAN)
    if q['source']!=_hash(DATA[block]):raise ValueError('Summary is not for these saved branches')
    cases=[line['slot']-1 for line in q['rows'] if any(
                  z['retain']!=z['restore'] for z in line['same_incoming'])]
    strongest=max(q['rows'],key=lambda r:abs(r['own_delta']))
    if strongest['own_delta']:cases.append(strongest['slot']-1)
    out=_read(WITNESSES) if WITNESSES.exists() else dict(rows=[])
    known={(v['block'],v['slot'],v['mode']) for v in out['rows']}
    with enabled(),mpc.centered(plan['ready']):
        a=mpc.arena(width=64,height=48)
        g=GripClearance(a.model,stock=True)
        try:
            for row in p['rows']:
                spec=row['spec']
                if spec['index'] not in cases:continue
                for tag in ('restore','retain'):
                    clock=(block,spec['index']+1,tag)
                    if clock in known:continue
                    v=row[tag]
                    a.sample_clearance(False)
                    a.launch(v['shot'],card=spec['card']);a.partner.reset(seed=spec['card']['seed'])
                    for t,u in enumerate(v['actions']):
                        if t==spec['clock']+1:guarded(a,g)
                        a.exchange(u,mpc.FAR_COMMAND)
                    if (digest_json(a.events)!=digest_json(v['events']) or
                        digest_json(a.point_placements())!=digest_json(v['placements']) or
                        a.clearance_result()!=v['clearance']):
                        raise ValueError('Independent witnessed native action/referee trace drifted')
                    out['rows'].append(dict(block=block,slot=clock[1],mode=tag,source=q['source'],
                         event_sha256=digest_json(a.events),actual_score=v['score'],clearance=a.clearance_result()))
                    _write(WITNESSES,out)
        finally:a.close()


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','run','report','verify'))
    a.add_argument('--block',type=int,choices=(1,2),default=1)
    args=a.parse_args()
    if args.stage=='seal':seal()
    else:{'run':run,'report':report,'verify':verify}[args.stage](args.block)
