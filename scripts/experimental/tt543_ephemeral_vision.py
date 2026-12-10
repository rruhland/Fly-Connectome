"""Test one-clock use of measured odd stereo without contaminating stock motor history."""
from argparse import ArgumentParser
from collections import Counter
from copy import copy
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch
import numpy as np

from . import tt537_dense_streaks as S, tt542_shutter_retention as T
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt462_streak_witness import native_stats, update_count
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt543_ephemeral_vision')
PLAN=ROOT/'protocol.json'
REPORT=ROOT/'results.json'
ORDINARY=Path('artifacts/tt532_protected_selector')
ROLES=('stock','shutter','ephemeral')


def fork_motor(actor):
    """Current-state scratch readout. Heads, weights, k-d trees and home are read-only.

    TT503 assigns tree pointers, histories, clocks and counters on each object.
    TT483's observation replaces, never edits, its q and last-x arrays. Existing
    7-frame rows are read-only to TT43's feature function.
    """
    b=copy(actor)
    b.observed=copy(actor.observed)
    b.observed.sensor=copy(actor.observed.sensor)
    b.prior=copy(actor.prior)
    b.prior.samples=actor.prior.samples.copy()
    return b


def command(actor, base, extra, used, q, ref, stride, lo, hi):
    args=(q,ref,stride,lo,hi)
    alternative=fork_motor(actor).command(extra,*args) if used else None
    original=actor.command(base,*args)
    return (alternative if used else original), original


def first_point(path):
    d=_read(Path(path))
    return next(p for p in d['points'] if p['offers'])


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError('Changed camera, motor or archive assignment')
        return p
    rows=[]
    saved=(7525,6725)
    lost=(9908,8535,4416)
    for kind, ids, assignment, paths in (
            ('known_shutter_save',saved,S.PLAN,lambda i:(S.dest(i,'stock'),S.dest(i,'shutter'))),
            ('known_shutter_loss',lost,T.PLAN,lambda i:(T.stock(i),T.output(i)))):
        for i,c in enumerate(_read(assignment)['assessment']):
            if c['id'] in ids:
                stock,shutter=paths(i)
                a,b=map(first_point,(stock,shutter))
                a_legal,b_legal=[rally_outcomes(q['events'])[0]['legal'] for q in (a,b)]
                if [a_legal,b_legal]!=([False,True] if kind=='known_shutter_save' else [True,False]):
                    raise ValueError('Original known physical anchor absent')
                rows.append(dict(id=c['id'],kind=kind,width=c['exposure'],stock=str(stock),shutter=str(shutter)))
    for width in ('compact','lateral'):
        count=0
        for path in sorted(ORDINARY.glob('fresh-*-stock.json.gz')):
            a=first_point(path)
            n=len(a['counted_times'])
            if a['card']['exposure']!=width or not 2<=n<=6:continue
            cut=a['placements']['delivered'][1]['far_contact']['step']+1
            rows.append(dict(id=a['card']['id'],width=width,kind='independent_ordinary_paid',
                stock=str(path),protected_second_signed_controls=cut))
            count+=1
            if count==2:break
        if count!=2:raise ValueError('Missing independent paid controls')
    if len(rows)!=9 or len({r['id'] for r in rows})!=9:raise ValueError('Preassigned course changed')
    p=dict(schema='tt543-ephemeral-odd-optical-update',cases=rows,
        fixed_tape_case=saved[0],
        method='TT537 sensor and scheduling unchanged; TT503 receives stock x every clock into its only retained motor history. If odd fresh observation is accepted, evaluate its immediate signed command on disposable pre-clock motor state. Real q and servo ref are always used by both evaluations. Neither optical estimator, motion memory nor nominal reference is recomputed from native hidden state. No training or gate tuning.',
        scope='Retrospective two known rescued and three known lost TT537/542 openings. Independent original TT532 ordinary controls are the first two archived stock points per width within 2–6 paid returns with both opening and second paid. They are new to this comparison, not fresh measured starts. All roles run complete natural points, not win-carry streaks. Additional shorter causal task forces archived stock actuation through the second physical far strike, then plays full unassisted to actual termination. This prefix is evaluator-only and never an actor input.',
        advance='Restore at least two of the three known paid opening losses; retain at least one of the two known shutter saves with a real powered reply; preserve all four independent paid openings plus all four exactly matched protected second returns; median first complete point on the four controls no lower than stock. No threshold retuning.',
        pins={str(f):_hash(f) for f in (Path(__file__),Path(S.__file__),Path(S.V.__file__),S.PLAN,T.PLAN,
            S.C.servo.phase.WEIGHTS,S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),
            *(Path(r[k]) for r in rows for k in ('stock','shutter') if k in r))})
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def run_point(source, role, *, force=0, fixed=False):
    a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    card,shot=source['card'],source['shot']
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    sense=(S.V.Interleaved(rig,a.control_dt,False) if role=='stock'
           else S.Shutter(rig,a.control_dt))
    actor=S.C.servo.phase.Player('phased')
    reference=S.C.servo.phase.Player('phased') if fixed else None
    contaminated=S.C.servo.phase.Player('phased') if fixed else None
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    actions=[];timings=[];trace=[];D=Counter()
    wall,cpu=perf_counter(),process_time()
    with patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            st,wt=process_time(),perf_counter()
            q=a.joints.copy()
            base,x,used,_,_=sense.step(t,camera,q)
            if used and not t%2:raise ValueError('Can only act on a measured odd addition')
            start_actor=process_time()
            if role=='ephemeral':
                u,old=command(actor,base,x,used,q,ref,stride,lo,hi)
            else:
                u=actor.command(x,q,ref,stride,lo,hi)
                old=u
            actor_cpu=process_time()-start_actor
            if fixed:
                signed=np.asarray(source['actions'][t])
                ref_u=reference.command(base,q,ref,stride,lo,hi)
                drift_u=contaminated.command(x,q,ref,stride,lo,hi)
                if not (np.array_equal(ref_u,signed) and np.array_equal(ref_u,old)):
                    raise ValueError(f'Stock history changed on fixed body/camera tape at {t}')
                D['stock_history_exact']+=1
                if not t%2:
                    D['even_exact']+=int(np.array_equal(ref_u,u))
                    D['coupled_even_changed']+=not np.array_equal(ref_u,drift_u)
                u_physical=signed
            else:
                u_physical=np.asarray(source['actions'][t]) if t<force else u
            delta=float(np.max(abs(u-old)))
            if used:
                D['odd_used']+=1
                D['odd_changed']+=delta>1e-10
                D['odd_material']+=delta>=.02
            if fixed or t<force or used:
                trace.append(dict(t=t,used=used,max_motor_delta=delta,forced=t<force or fixed,
                    candidate=u.tolist(),inherited=old.tolist()))
            read_cpu,read_wall=process_time()-st,perf_counter()-wt
            _,_,done,cap,_=a.exchange(u_physical,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u_physical,lo,hi)
            actions.append(u_physical.tolist())
            timings.append([process_time()-st,perf_counter()-wt,read_cpu,read_wall,actor_cpu])
            if done or cap:break
    timing_note='CPU/wall include loop timing, actual renders and native physics; on the fixed tape two verification actors are additional.'
    pl=a.point_placements();stats=native_stats(a.events)
    reason=update_count(0,stats)['reason']
    if any(list(S.C.plan.DRAW(card,e['leg']))!=e['target'] for e in pl['requested']):
        raise ValueError('Opponent lottery changed')
    if fixed:
        for name,x in (('actions',actions),('events',a.events),('placements',pl)):
            if digest_json(x)!=digest_json(source[name]):raise ValueError(f'Fixed native tape differs at {name}')
        if 'even' in source and sense.K.hexdigest()!=source['even'][-1]['rgb_cumulative']:
            raise ValueError('Added photos changed original even images')
    return S.C.servo.util.normalize(dict(card=card,shot=shot,role=role,actions=actions,events=a.events,placements=pl,
        counted_times=stats['near_score_times'],offers=stats['far'],terminal=stats['official_terminal'],reason=reason,
        forced_stock_prefix=force,physical_s=float(a.data.time),point_cpu_s=process_time()-cpu,point_wall_s=perf_counter()-wall,
        captures=dict(sense.count),motor_counts=dict(D),readout_trace=trace,timing=timings,timing_note=timing_note,
        fixed_native_exact=fixed,even_rgb_cumulative=sense.K.hexdigest()))


def path(c,role,protected=False):
    return ROOT/f"{c['id']}-{'second-' if protected else ''}{role}.json.gz"


def play(core,part,parts):
    p=seal();S.C.worker([core])
    for j,c in enumerate(p['cases']):
        if j%parts!=part:continue
        a=first_point(c['stock'])
        if c['id']==p['fixed_tape_case']:
            f=ROOT/'fixed-physical-tape.json.gz'
            if not f.exists():
                r=run_point(a,'ephemeral',fixed=True)
                _write(f,dict(r,protocol_sha256=_hash(PLAN),source_sha256=_hash(Path(c['stock']))))
                print('TT543 fixed tape',r['motor_counts'],flush=True)
        # Retrospective control roles are immutable measured outcomes. Their age does
        # not determine the motor choice. Keep every complete new native point.
        todo=[('ephemeral',0)]
        if c['kind']=='independent_ordinary_paid':
            cut=c['protected_second_signed_controls']
            todo.extend((('stock',0),('shutter',0),('ephemeral',cut),('shutter',cut)))
        for role,force in todo:
            f=path(c,role,bool(force))
            if f.exists():
                if _read(f)['protocol_sha256']!=_hash(PLAN):raise ValueError('Cannot resume from another test')
                continue
            r=run_point(a,role,force=force)
            if role=='stock':
                for name in ('actions','events','placements'):
                    if digest_json(r[name])!=digest_json(a[name]):
                        raise ValueError(f'Ordinary stock {c["id"]} does not match archived physical {name}')
            _write(f,dict(r,protocol_sha256=_hash(PLAN)))
            print('TT543',c['id'],role,'protected second' if force else 'free',len(r['counted_times']),flush=True)


def pair(a,b,i):
    left,right=[q['placements']['delivered'] for q in (a,b)]
    L,R=[rally_outcomes(q['events']) for q in (a,b)]
    objs=[left[i] if i<len(left) else None,right[i] if i<len(right) else None]
    good=[u[i] if i<len(u) else None for u in (L,R)]
    Z=all(o is not None for o in objs)
    if Z:
        f=S.V.T.origin.arrival
        exact=f(a['events'],objs[0])==f(b['events'],objs[1])
        clocks=[q['far_contact']['step']+1 for q in objs]
        signed=clocks[0]==clocks[1] and a['actions'][:clocks[0]]==b['actions'][:clocks[1]]
    else:exact=signed=False
    return dict(receipt=i+1,exact_flight=exact,exact_signed_through_far_strike=exact and signed,
            offered=[o is not None for o in objs],legal=[u['legal'] if u else None for u in good],
            powered=[u['powered'] if u else None for u in good],
            touched=[bool(o and o['near_contact']) for o in objs],
            next_legal=[s[i+1]['legal'] if len(s)>i+1 else None for s in (L,R)])


def report():
    p=seal();points=[];timings={r:[] for r in ROLES};O=[]
    for c in p['cases']:
        a=first_point(c['stock'])
        b=_read(path(c,'shutter')) if 'shutter' not in c else first_point(c['shutter'])
        x=_read(path(c,'ephemeral'))
        new=path(c,'stock');live=_read(new) if new.exists() else a
        for role,q in zip(ROLES,(live,b,x)):
            if 'timing' in q:timings[role].extend(q['timing'])
        second=None
        if 'protected_second_signed_controls' in c:
            second={role:pair(a,_read(path(c,role,True)),1) for role in ROLES[1:]}
            if not all(z['exact_signed_through_far_strike'] for z in second.values()):
                raise ValueError('Protected comparison failed to produce original second flight on exact signed prefix')
        free={role:pair(a,q,0) for role,q in zip(ROLES[1:],(b,x))}
        if not all(z['exact_signed_through_far_strike'] for z in free.values()):
            raise ValueError('Opening no longer compared on identical incoming and signed prefix')
        pts=dict(id=c['id'],kind=c['kind'],width=c['width'],alive_first=free,
            second_free={role:pair(a,q,1) for role,q in zip(ROLES[1:],(b,x))},second_protected=second,
            totals={role:len(q['counted_times']) for role,q in zip(ROLES,(a,b,x))},
            reasons={role:[q['reason'],q['terminal'].get('reason')] for role,q in zip(ROLES,(a,b,x))})
        points.append(pts)
        if c['kind']=='independent_ordinary_paid':O.append(pts)
    stats=lambda label:[u['totals'][label] for u in O]
    protocol_checks=dict(
        restore_two_paid=sum(q['alive_first']['ephemeral']['legal'][1] for q in points if q['kind']=='known_shutter_loss')>=2,
        retain_one_answered=any(q['alive_first']['ephemeral']['powered'][1] for q in points if q['kind']=='known_shutter_save'),
        no_independent_paid_opening_lost=all(q['alive_first']['ephemeral']['legal'][1] for q in O),
        no_independent_paid_second_lost=all(q['second_protected']['ephemeral']['legal'][1] for q in O),
        whole_ordinary_median_retention=median(stats('ephemeral'))>=median(stats('stock')))
    speed={}
    for k,r in timings.items():
        if not r:continue
        z=np.array([rr[:4] for rr in r])
        speed[k]=dict(controls=len(r),mean_cpu_ms=float(np.mean(z[:,0])*1000),
            mean_wall_ms=float(np.mean(z[:,1])*1000),cpu_fraction_over_16_67=float(np.mean(z[:,0]>1/60)))
    D=_read(ROOT/'fixed-physical-tape.json.gz')['motor_counts']
    out=dict(protocol_sha256=_hash(PLAN),fixed_tape_motor_counts=D,rows=points,gate=protocol_checks,
        advance=all(protocol_checks.values()),controls_medians={r:median(stats(r)) for r in ROLES},available_complete_point_timing=speed,
        timing_note='Prefer same-cohort match for CPU; archival role averages can include different source subsets and trajectories.')
    _write(REPORT,out);print('TT543 completed',protocol_checks,flush=True);return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','play','report'))
    a.add_argument('--core',type=int,default=0);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=1)
    q=a.parse_args()
    if q.stage=='play':play(q.core,q.part,q.parts)
    elif q.stage=='report':report()
    else:seal()
