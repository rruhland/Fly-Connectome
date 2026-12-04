"""Independently replay every regulation point and verify the carried legal-return streak."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing,contextmanager
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt452_dyna_course as motor
from .tt19_view_full_game import digest_json
from .tt29_partner import CARRIAGE
from .tt29_rally_physics import mujoco
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt462_return_streaks')
SCHEMA='tt462-independent-native-point-streak-replay-v1'
NATIVE_END=('point','let','timeout')


def terminal_event(events,*,truncated=False):
    end=next((i for i,e in enumerate(events) if e['kind'] in NATIVE_END),None)
    if end is None and truncated:return {'kind':'timeout'}
    if end is None:raise ValueError('No independent native point/let or actual timeout')
    terminal=events[end]
    if any(e['kind']!='separation' or abs(e['time']-terminal['time'])>=1e-9 for e in events[end+1:]):
        raise ValueError('A second terminal, score or later event followed the native point')
    return {k:terminal[k] for k in ('kind','winner','reason','time','step') if k in terminal}


def native_stats(events,*,truncated=False):
    """Scalar referee count independent of the match implementation and learned credit."""
    terminal=terminal_event(events,truncated=truncated);kind=terminal['kind']
    if any(a['time']>b['time'] for a,b in zip(events,events[1:])):
        raise ValueError('Nonchronological native point')
    owner=0; near=0; far=0; answered=0; initial_serve=False; stamps=[]
    for e in events:
        if e['kind']!='legal_return':continue
        side=e['side']
        if side not in (-1,1) or side==owner:
            raise ValueError('A legal return sequence does not alternate')
        if not owner and side!=1:
            raise ValueError('No original ordinary legal opening feed preceded the first far reply')
        if side==1:
            if not initial_serve:initial_serve=True
            else:
                near+=1;stamps.append(float(e['time']))
        else:
            if far:answered+=1
            far+=1
        owner=side
    winner=terminal.get('winner') if kind=='point' else None
    if kind=='point' and winner not in (-1,1):raise ValueError('Native point did not designate a winner')
    reason=terminal.get('reason')
    return dict(near=near,far=far,answered=answered,legal_serve=initial_serve,opening_delivered=bool(far),
                last_legal_side=owner,winner=winner,reason=reason,terminal=kind,official_terminal=terminal,near_score_times=stamps)


def update_count(opening,s):
    """No valid receive means no charge; an actual near fault ends the streak."""
    if not isinstance(opening,int) or isinstance(opening,bool) or opening<0:
        raise ValueError('Initial count is not a nonnegative integer')
    peak=opening+s['near']; loss=s['winner']==-1 and s['opening_delivered']
    carry=s['winner']==1 and s['legal_serve'];unresolved=s['terminal']=='timeout' and s['opening_delivered']
    if s['terminal']=='let' and s['opening_delivered']:raise ValueError('A pre-play let already had a playable far delivery')
    if s['terminal']=='let':reason='let'
    elif unresolved:reason='timeout'
    elif not s['opening_delivered']:reason='no_playable_feed'
    elif carry:reason='opponent_miss'
    elif loss:reason='arm_fault'
    else:raise ValueError('A playable offer did not resolve to an independently classifiable point ending')
    return dict(opening=opening,peak=peak,closing=None if unresolved else peak,
                next_opening=None if loss or unresolved else peak,
                own_received_fault=loss,legitimate_opponent_miss=carry,no_delivery=not s['opening_delivered'],
                unresolved=unresolved,reason=reason)


def verify_draws(card,placements):
    if digest_json(placements['card'])!=digest_json(card):raise ValueError('Physical arena used a different serve card')
    for i,req in enumerate(placements['requested']):
        if req['leg']!=i or req['target']!=list(motor.draw(card,i)):
            raise ValueError(f"Native opponent request changed at leg {i}")
    for i,got in enumerate(placements['delivered']):
        if got['leg']!=i or got['far_contact'] is None:
            raise ValueError('A returned ball lacked its own actual powered far strike')
        own=got.get('near_contact')
        if got['near_landed'] and (own is None or own['side']!=1):
            raise ValueError('A near award did not follow real near paddle contact')


def replay_point(arena,clearance,row,role):
    """Apply the signed command tape only. No near actor, optical sensors or policy runs."""
    c=row['card'];shot=row['shot'];start=process_time();contacts=[];n=arena.launches
    if c['id']!=shot['id'] or shot['pos_y']>=0. or shot['vel_y']<=0.:
        raise ValueError('Not an original normal measured opening')
    cmd=np.asarray(row['actions'],dtype=float)
    if cmd.ndim!=2 or cmd.shape[1]!=len(arena.joints) or not len(cmd) or not np.all(np.isfinite(cmd)):
        raise ValueError('Invalid signed action tape')
    arena.launch(shot,card=c); arena.partner.reset(seed=c['seed']); guarded(arena,clearance)
    truncated=False
    with contact_observer(arena,contacts):
        for i,action in enumerate(cmd):
            before=len(arena.events)
            z=arena.exchange(action,motor.MP.FAR_COMMAND)
            at_end=any(e['kind'] in NATIVE_END for e in arena.events[before:])
            truncated=bool(z[3])
            if (at_end or z[2] or truncated) and i+1!=len(cmd):
                raise ValueError('Recorded commands continue beyond the native point')
    verify_clearance(arena);report=arena.clearance_result();physical_s=float(arena.data.time)
    if report['samples']<=0:raise ValueError('Native clearance monitor had no physical samples')
    end=mujoco.MjData(clearance.model);end.qpos[:]=arena.data.qpos
    final=min(clearance.distances(end,horizon=.025),default=None,key=lambda x:x[2]);
    final=dict(first=final[0],second=final[1],signed_m=final[2]) if final is not None else None
    clear=not (report['penetration_samples'] or final is not None and final['signed_m'] < -clearance.tolerance)
    if arena.launches!=n+1:raise ValueError('Hidden relaunch during signed control replay')
    events=arena.events;placements=arena.point_placements();score=native_stats(events,truncated=truncated)
    if score['near']!=sum(bool(r['near_landed']) for r in placements['delivered']) or score['far']!=len(placements['delivered']):
        raise ValueError('Physical placement/payout ledger disagrees with the standalone legal count')
    if ({k:digest_json(v) for k,v in [('events',events),('placements',placements)]}
            !={k:digest_json(row[k]) for k in ('events','placements')}):
        raise ValueError(f"Exact native reissue changed ball events or received placements for {role}/{c['id']}")
    if len(contacts)!=sum(e['kind']=='contact' for e in events) or any((p['side']==-1)!=(p['player']==CARRIAGE) for p in contacts):
        raise ValueError('A native racket strike did not come from its marked physical body')
    verify_draws(c,placements)
    return dict(id=c['id'],index=c['index'],role=role,controls=len(cmd),simulated_s=physical_s,stats=score,
                clearance=dict(**report,terminal_state=final,native_steps_and_final=report['samples']+1,clear=bool(clear)),
                events_sha256=digest_json(events),placements_sha256=digest_json(placements),
                actions_sha256=digest_json(row['actions']),measured_shot_sha256=digest_json(shot),contacts=contacts,
                court_reissue_cpu_s=process_time()-start)


@contextmanager
def court(ready):
    C=motor.C;MP=motor.MP
    with (C.speed.enabled(),MP.centered(ready),patch.object(C.core,'draw',motor.draw),
          closing(C.core.arena()) as arena,closing(C.core.arena(detail='cad')) as cad):
        yield arena,CourtClearance(cad.model,articulated=True)


@lru_cache(maxsize=1)
def measured():
    pool=motor.C.mixed.h.old.base.low.pool
    return pool,pool.measured_launches(motor.G.FEEDS)


def required_serve(plan,stream,index):
    """Independently reconstruct the sealed draw without match or near-policy code."""
    first=plan['fixture']['card'] if stream=='witness' else plan['assessment'][int(stream)]
    if index==0:
        shot=plan['fixture']['shot'] if stream=='witness' else plan['shots'][str(first['id'])]
        return first,shot
    domain=0 if stream=='witness' else int(stream)+1
    r=np.random.default_rng([plan['seed'],domain,index]);i=int(r.choice(plan['continuation_ids']))
    pool,raw=measured();seed=int(r.integers(1,2**30));reply=int(r.integers(1,2**30))
    c=dict(pool.card(i,'full',index,seed),opening='random',profile='reach',exposure=first['exposure'],
           reply_seed=reply,index=index)
    return c,pool.rotate(raw[i])


def validate_record(proof,row,opening):
    s=proof['stats'];c=update_count(opening,s)
    if (row['opening_count']!=opening or row['closing_count']!=c['closing'] or row['reason']!=c['reason']
            or row['counted_times']!=s['near_score_times'] or row['offers']!=s['far']
            or row['terminal']!=s['official_terminal']):
        raise ValueError(f"Live counter and standalone native adjudication disagree at point {row['point_index']}")
    return c


def replay_stream(source,ours=None,planpath=ROOT/'protocol.json'):
    original=_read(source);plan=_read(planpath)
    if (original['plan_sha256']!=_hash(planpath) or plan['feeds_sha256']!=_hash(motor.G.FEEDS)
            or plan['checkpoints'][original['role']]!=original['checkpoint_sha256']
            or not original['points']):raise ValueError('Streak/serve/checkpoint provenance is incomplete or inconsistent')
    role=original['role'];stream=original['stream'];ready=_read(motor.T.b.SOURCE)['ready']
    if role!=('g5' if stream=='witness' else 'carried'):raise ValueError('Unexpected incumbent/candidate role in sealed stream')
    ckpt=motor.T.b.BASE if role=='g5' else Path('artifacts/tt458_opening_practice/model.json')
    if _hash(ckpt)!=original['checkpoint_sha256']:raise ValueError('Actual carried checkpoint differs from the sealed role')
    ours=ours or ROOT/f'native-{source.name.removesuffix(".json.gz")}.json'
    pins=dict(schema=SCHEMA,source_sha256=_hash(source),plan_sha256=_hash(planpath),script_sha256=_hash(Path(__file__)),
              checkpoint_sha256=original['checkpoint_sha256'],role=role,stream=stream)
    ans=_read(ours) if ours.exists() else dict(**pins,points=[],complete=False)
    if any(ans[k]!=v for k,v in pins.items()):raise ValueError('Unrelated physical replays cannot be resumed')
    opening=0; source_rows=original['points'];completed=ans['points'];seeds=set()
    for i,row in enumerate(source_rows):
        found=required_serve(plan,stream,i)
        if row['point_index']!=i or row['card']!=found[0] or row['shot']!=found[1]:
            raise ValueError(f'Assigned measured serve was skipped, reused or changed at index {i}')
        c=row['card'];q=(c['seed'],c['reply_seed'])
        if q in seeds:raise ValueError('Reused entire independently assigned far random stream')
        seeds.add(q)
    def consume(proof,row):
        nonlocal opening
        if opening is None:raise ValueError('A new serve started after a playable near fault or unfinished point')
        pay=validate_record(proof,row,opening);opening=pay['next_opening'];return pay
    for n,proof in enumerate(completed):
        row=source_rows[n];pay=consume(proof,row)
        if proof['adjudication']!=pay:raise ValueError('Cached physical count disagrees with native events')
    if len(completed)<len(source_rows):
        with court(ready) as (a,clearance):
            for row in source_rows[len(completed):]:
                proof=replay_point(a,clearance,row,role);proof['adjudication']=consume(proof,row)
                proof['point_index']=row['point_index'];completed.append(proof);_write(ours,ans)
                print('TT462 native',stream,row['point_index'],proof['id'],proof['adjudication'],
                      proof['clearance']['clear'],flush=True)
    last=completed[-1]['adjudication'];done=bool(last['own_received_fault']);n=sum(p['stats']['near'] for p in completed)
    if done!=original['complete'] or original['returns']!=n or (done and last['closing']!=n):
        raise ValueError('Terminal completion or published total disagrees with the replayed legal returns')
    counts=Counter(p['adjudication']['reason'] for p in completed)
    clearance_ok=all(x['clearance']['clear'] for x in completed)
    ans.update(complete=done,certified=done and clearance_ok,returns=n,clear=clearance_ok,
               ending_counts=dict(counts),physical_seconds=sum(x['simulated_s'] for x in completed),
               cpu_seconds=sum(x['court_reissue_cpu_s'] for x in completed),
               native_samples=sum(x['clearance']['native_steps_and_final'] for x in completed),
               own_returns_per_point=[x['stats']['near'] for x in completed],
               actual_far_deliveries=sum(x['stats']['far'] for x in completed),
               carry_across_serves=[dict(from_id=a['id'],to_id=b['id'],streak=b['adjudication']['opening'])
                    for a,b in zip(completed,completed[1:]) if a['adjudication']['reason']=='opponent_miss'])
    _write(ours,ans);return ans


def cli():
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('witness','panel'))
    p.add_argument('--core',type=int,default=2)
    k=p.parse_args()
    import os
    os.sched_setaffinity(0,{k.core})
    if k.mode=='witness':replay_stream(ROOT/'witness.json.gz')
    else:
        plan=_read(ROOT/'protocol.json');done=[]
        for i,c in enumerate(plan['assessment']):
            p=ROOT/f'streak-{i:02d}.json.gz'
            if not p.exists() or not _read(p)['complete']:continue
            q=replay_stream(p);done.append(dict(stream=i,id=c['id'],count=q['returns'],certified=q['certified']))
        proof=dict(plan_sha256=_hash(ROOT/'protocol.json'),done=done,scheduled=len(plan['assessment']),
                   complete=len(done)==len(plan['assessment']),all_checked_clear=bool(done and all(r['certified'] for r in done)))
        _write(ROOT/'native-panel.json',proof)


if __name__=='__main__':cli()
