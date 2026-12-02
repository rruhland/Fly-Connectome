"""Teach receiver phase by physically varying paddle strokes at a fixed bounce target."""

from argparse import ArgumentParser, Namespace
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt243_full_table as bench
from . import tt249_rebound_dynamics as audit
from .tt29_partner import _air, _clears_table, _short_trajectory, _trajectory
from .tt31_curriculum_opponent import FIXED
from .tt4_arena import TABLE_HEIGHT, mujoco
from .tt4_transfer_trial import _hash, _read, _write

ROOT = audit.ROOT
PLAN = ROOT/'scaffold-protocol.json'
TT243 = bench.ROOT/'full.json.gz'
DEPTH = -1.42
CASES = (4869, 10339, 13641, 14645)
GOAL = np.array([1.155, .48])  # Intermediate between old bank and fresh high/rising flights.
INITIAL_XY_LIMIT = .055
SPEED_BINS = np.unique(bench.full.COARSE[:,0])


def offer(flight, departure, half_width, half_length):
    loc = bench.full.native_bounce(flight, departure, half_width=half_width, half_length=half_length)
    if loc is None:
        return None
    m,d=flight.model,flight.data
    x = d.qpos[:3].copy()
    spin=np.empty(3)
    touching = True
    for _ in range(round(.95/flight.dt)):
        mujoco.mju_rotVecQuat(spin,d.qvel[3:],d.qpos[3:7])
        _air(d.xfrc_applied[1],d.qvel[:3],spin)
        mujoco.mj_step(m,d)
        p=d.qpos[:3]
        surface = any(c.efc_address>=0 and (int(c.geom[0]) in flight.surface or int(c.geom[1]) in flight.surface)
                      for c in d.contact)
        if (surface and not touching) or p[2]<TABLE_HEIGHT-.04 or d.qvel[1]>-.25:
            return None
        if x[1]>DEPTH>=p[1]:
            mujoco.mju_rotVecQuat(spin,d.qvel[3:],d.qpos[3:7])
            return dict(bounce=loc, x=float(p[0]), z=float(p[2]), vx=float(d.qvel[0]),
                        vy=float(d.qvel[1]), vz=float(d.qvel[2]), spin=spin.copy(), time_s=float(d.time))
        touching=surface
        x=p.copy()
    return None


def objective(measured, target, *, receiver):
    offset = float(np.linalg.norm(measured['bounce'][:2]-target[:2]))
    if offset > INITIAL_XY_LIMIT or abs(measured['x']) > .30 or measured['z'] > 1.28:
        return np.inf
    if not receiver:
        return offset
    phase = np.linalg.norm((np.array([measured['z'], measured['vz']])-GOAL)/[.085,1.15])
    return float(phase) + 5.*offset


class PhasePartner(bench.full.FullTablePartner):
    """Only the far teacher uses privileged flight; every offer is physically struck."""

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        a = self.arena
        if self.reception != 0:
            return super()._plan(target, position, velocity, now, short_ball=short_ball)
        path = self.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=.95)
        near_depth=.23 if short_ball else .45
        valid=((path[:,0]>=.12)&(path[:,2]>near_depth)&(path[:,2]<a.table_half_length+.35)
               &(abs(path[:,1])<.81)&(path[:,3]>.856)&(path[:,3]<1.58))
        options=path[valid]
        meta=dict(target=target.tolist(),windows=len(options),tested=0,verified=0,phase_goal=GOAL.tolist())
        if len(options):
            take=np.unique(np.linspace(0,len(options)-1,min(8,len(options))).round().astype(int))
            rows=np.repeat(options[take],len(bench.full.COARSE),axis=0)
            settings=np.tile(bench.full.COARSE,(len(take),1))
            scores, drive, centers, quats, p, v, w = self._variants(rows,settings,target)
            traj=_short_trajectory if short_ball else _trajectory
            accepted=[]
            # Physical candidate diversity matters. Keep a fixed budget for every coarse speed,
            # even if the nominal landing-only rank discarded that speed globally.
            for speed in SPEED_BINS:
                bucket=np.flatnonzero(settings[:,0]==speed)
                tested=0
                for i in bucket[np.argsort(scores[bucket],kind='stable')]:
                    if not np.isfinite(scores[i]) or tested>=9:
                        break
                    eta=rows[i,0]
                    if np.linalg.norm(centers[i]-position)>bench.full.LINEAR_SPEED*eta:
                        continue
                    stroke=traj(now,eta,position,velocity,centers[i],drive[i],quats[i],target)
                    if (stroke is None or not _clears_table(stroke,a.table_half_length,a.table_half_width) or
                        min(stroke.center[1],stroke.center[1]+.083*stroke.velocity[1])<.10):
                        continue
                    tested+=1
                    measured=offer(self.flight,(p[i],v[i],w[i]),a.table_half_width,a.table_half_length)
                    if measured is not None and np.isfinite(score:=objective(measured,target,receiver=True)):
                        accepted.append((score,i,stroke))
                meta['tested']+=tested
            proven=[]
            for _,i,stroke in sorted(accepted,key=lambda v:v[0])[:12]:
                begin=np.searchsorted(path[:,0],stroke.eta-.035)
                departure=self.impact.verify_approach(path[begin],stroke)
                if departure is None:
                    continue
                meta['verified']+=1
                measured=offer(self.flight,departure,a.table_half_width,a.table_half_length)
                if measured is not None and np.isfinite(score:=objective(measured,target,receiver=True)):
                    proven.append((score,i,stroke,measured,departure))
            if proven:
                cost,i,stroke,measured,dep=min(proven,key=lambda a:a[0])
                meta.update(eta_s=float(stroke.eta),strike_xyz=rows[i,1:4].tolist(),
                            blade_velocity=stroke.velocity.tolist(), predicted_bounce=measured['bounce'].tolist(),
                            requested_receiver_zh_vz=GOAL.tolist(),predicted_receiver={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in measured.items()},
                            predicted_departure=dep[1].tolist(),predicted_departure_spin=dep[2].tolist(),phase_cost=cost,
                            feasible_candidates=len(accepted),phase_adjusted=True)
                return stroke, meta
        # Keep the exact aim and standard response if the scaffold cannot attain its plane.
        # The receipt makes fallback separate and failure is retained in the full-game result.
        stroke, normal = super()._plan(target,position,velocity,now,short_ball=short_ball)
        return stroke, normal | dict(phase_adjusted=False,phase_trials=meta)


@contextmanager
def teacher():
    with patch.object(bench.full, 'FullTablePartner', PhasePartner):
        yield


def seal():
    d = _read(TT243)
    cards = [next(c for c in d['cards'] if c['id']==ident) for ident in CASES]
    if any(d['rows'][c['index']]['score']['learner'] for c in cards):
        raise ValueError('Bounded teaching confounds a paid target')
    geometry = _read(audit.ROOT/'dynamics.json')
    if set(CASES)&{11886,12257} or any(c['id'] not in {r['id'] for r in geometry['offers']['full']} for c in cards):
        raise ValueError('Wrong designated exploratory targets')
    design = dict(practice=cards, inputs={str(p):_hash(p) for p in (TT243,bench.SOURCE,bench.PLAN,ROOT/'dynamics.json')},
                  cap=bench.CAP, target_receiver_plane=DEPTH, target_height_m=float(GOAL[0]),
                  target_vertical_mps=float(GOAL[1]), allowed_bounce_error_m=INITIAL_XY_LIMIT,
                  rule='An engineering mechanism test on four known misses, not a prospective held result. Keep all exact TT243 bounce targets and full-point rules. Only the practice far carriage may choose between different legal strokes to the same intended first landing. Prefer the fixed intermediate receiver-plane height and rise while preserving the landing within 5.5 cm. Later far returns and the actual near controller are ordinary; the near player gets stereo RGB and encoders, not target, true trajectories, teacher settings or any private state. A fallback is explicit. Freeze the same near bank for the control and scaffold demonstration; no legal success is yet evidence of learning or widening generalization. Do not fit or choose these conditions against the 24 TT247 fresh examinations.',
                  advance='Further learned transfer is authorized for research only if at least one native/independently replayed case changes from an untouched fair offer to a legal return, with received bounce kept within 5.5 cm. If physical candidate search cannot make that separation from this bounded test, stop and report the actual phase and control evidence.')
    if PLAN.exists() and design != _read(PLAN):
        raise ValueError('Changed dynamics teaching assignment')
    if not PLAN.exists():
        _write(PLAN,design)


def demo(feeds):
    p=_read(PLAN)
    if any(_hash(Path(x))!=h for x,h in p['inputs'].items()):
        raise ValueError('Changed study inputs')
    dst=ROOT/'scaffold-demo.json.gz'
    a=Namespace(n=len(p['practice']),mode='frozen',deck='practice',cap=p['cap'],feeds=feeds,resume=dst.exists())
    with teacher():
        bench.evaluate(a,bench.SOURCE,PLAN,dst)


def result():
    p=_read(PLAN)
    actual=_read(ROOT/'scaffold-demo.json.gz')
    baseline=_read(TT243)
    if p['practice']!=actual['cards'] or len(actual['rows'])!=len(actual['cards']):
        raise ValueError('Incomplete dynamics teaching fixture')
    cases=[]
    from .tt244_fixed_stock_reach import StockReach
    from contextlib import closing
    with bench.centered(actual['ready']),closing(bench.full.arena()) as a:
        reach=StockReach(a.model)
        for c,r in zip(actual['cards'],actual['rows'],strict=True):
            old=baseline['rows'][c['index']]
            before,after=[list(audit.sample(a.partner.flight,reach,c,e)) for e in (old,r)]
            hits= [dict(arm=z['score']['learner'],far=z['score']['opponent'],reason=z['events'][-1].get('reason'),
                        plan=[q for q in z['tt243']['far_plan'] if q['target']==z['placements']['requested'][0]['target']]) for z in (old,r)]
            b,s=before[0] if before else None,after[0] if after else None
            cases.append(dict(c=c,before=b,after=s,
                              bounce_difference_m=float(np.linalg.norm(np.asarray(b['bounce'][:2])-s['bounce'][:2])) if b and s else None,
                              baseline=hits[0],phase=hits[1]))
    _write(ROOT/'scaffold-result.json',dict(plan_sha256=_hash(PLAN), tape_sha256=_hash(ROOT/'scaffold-demo.json.gz'),cases=cases))



def replay():
    from . import tt37_joint_report as witness
    file=ROOT/'scaffold-demo.json.gz'
    d=_read(file)
    c,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==10339)
    if not (r['score']['learner']==1 and r['score']['opponent']>=2 and len(d['rows'])==len(d['cards'])):
        raise ValueError('There is no actual answered demonstration to verify')
    with teacher(), patch.object(witness,'arena',bench.full.arena):
        proof=witness.replay_case(d['ready'],'random',c,r)
    if proof['event_sha256']!=r['tt243']['event_sha256'] or proof['clearance']['penetration_samples']:
        raise ValueError('Demonstrated lesson clearance or native score did not reproduce')
    _write(ROOT/'scaffold-replay.json',dict(tape_sha256=_hash(file),**proof))


TRANSFER=ROOT/'transfer-protocol.json'
TRAINED=ROOT/'live.json.gz'


def lock_transfer():
    first = _read(ROOT/'scaffold-result.json')
    r=next(a for a in first['cases'] if a['c']['id']==10339)
    if (r['before']['touch'] or not r['after']['paid'] or r['phase']['far']<2 or
        r['bounce_difference_m']>.055 or _read(ROOT/'scaffold-replay.json')['clearance']['penetration_samples']):
        raise ValueError('No qualified physical motor lesson')
    compare=_read(audit.PRIOR/'prior.json.gz')
    ordinary=_read(bench.ROOT/'reach.json.gz')
    p = _read(PLAN)
    # The neighboring examples use exactly the already committed TT247 random streams.
    # Different measured flights and seeds; all are disjoint from the teaching games.
    neighbors=(12387,8599,4563,5212)
    ordinary_ids=(4267,7398)
    neighbors_cards=[next(c for c in compare['cards'] if c['id']==ident) for ident in neighbors]
    ordinary_cards=[next(c for c in ordinary['cards'] if c['id']==ident) for ident in ordinary_ids]
    if set(neighbors)&{c['id'] for c in p['practice']}:
        raise ValueError('Neighbor flight was used in development or teaching')
    proof_files=(PLAN,ROOT/'scaffold-result.json',ROOT/'scaffold-replay.json',audit.PRIOR/'prior.json.gz',
                 bench.ROOT/'reach.json.gz',TT243,bench.SOURCE)
    design=dict(practice=p['practice'],assessment=neighbors_cards,ordinary=ordinary_cards,inputs={str(p):_hash(p) for p in proof_files},
                rule='Start from the exact factual TT211 32-game motor bank. Play the same four dynamics-scaffold games in order with only ordinary real reward updates. Compare the attained learner under the unchanged full-table opponent on all four now-unscaffolded training releases and on four different unfiltered TT247 pairs. Neighboring diagnostics were chosen from the earlier panel based on reachable center flight shape before training, two high misses, one deep low miss, one paid rising control. Those four are not a new random panel. Run two original ordinary TT37 controls on opposing center geometry. Seal all comparisons and checkpoints before additional rewarded training, keep all outcomes, and do not substitute any scene or add random search after a negative result. No teacher action, target, native state or source identifier enters the deployed evaluator.')
    if TRANSFER.exists() and _read(TRANSFER)!=design:
        raise ValueError('Changed bounded follow-up games')
    if not TRANSFER.exists():
        _write(TRANSFER,design)


def advance(where, feeds):
    p=_read(TRANSFER)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Transfer input changed')
    train=where=='live'
    profile='reach' if where=='ordinary' else 'full'
    if where not in ('live','neighbors','ordinary','repeat'):
        raise ValueError('Unknown bounded transfer test')
    if where=='ordinary':
        deck='ordinary'
    elif where=='neighbors':
        deck='assessment'
    else:
        deck='practice'
    if not train:
        prior=_read(TRAINED)
        if prior['cards']!=p['practice'] or len(prior['rows'])!=len(p['practice']):
            raise ValueError('Training must be complete before evaluating')
        if not sum(r['planner'].get('credited_fragments',0) for r in prior['rows']):
            raise ValueError('The actual branch earned no new movements')
    out=ROOT/(where+'.json.gz')
    args=Namespace(n=len(p[deck]),mode='live' if train else 'frozen',deck=deck,cap=bench.CAP,
                   feeds=feeds,resume=out.exists())
    with ExitStack() as stack:
        if train:
            stack.enter_context(teacher())
        if where=='repeat':
            ordinary=bench.prior.course.check_carried_releases
            def check(previous,cards,**kw):
                if previous!=p['practice'] or cards!=p['practice']:
                    return ordinary(previous,cards,**kw)
            # This receipt is explicitly a same-release practice-repeat diagnostic,
            # never a held result. Do not relax the checker for any other mode.
            stack.enter_context(patch.object(bench.prior.course,'check_carried_releases',check))
        bench.evaluate(args,bench.SOURCE if train else TRAINED,TRANSFER,out,profile=profile)


def summarize_transfer():
    p=_read(TRANSFER)
    source=_read(TRAINED)
    records = {}
    for name,deck,old in [('neighbors','assessment',audit.PRIOR/'prior.json.gz'),('ordinary','ordinary',bench.ROOT/'reach.json.gz'),
                          ('repeat','practice',TT243)]:
        fp=ROOT/(name+'.json.gz')
        now=_read(fp)
        before={c['id']:(c,r) for c,r in zip(_read(old)['cards'],_read(old)['rows'],strict=True)}
        examples=[]
        if len(now['rows'])!=len(p[deck]) or now['cards']!=p[deck] or now['carry_sha256']!=_hash(TRAINED):
            raise ValueError('Incomplete or changed follow-up')
        for c,r in zip(now['cards'],now['rows'],strict=True):
            prev,b=before[c['id']]
            if prev!=c or r['memory']['before']!=source['rows'][-1]['memory']['after'] or r['memory']['after']!=r['memory']['before']:
                raise ValueError('Unmatched full point')
            def arr(z):
                offers=z['placements']['delivered']
                return [offers[0][k] for k in ('far_contact','near_bounce','receive_line')] if offers else None
            examples.append(dict(id=c['id'], arm=[b['score']['learner'],r['score']['learner']],
                                 far=[b['score']['opponent'],r['score']['opponent']],same_opening=arr(b)==arr(r),
                                 paid_opening=[bool(z['placements']['delivered'] and z['placements']['delivered'][0]['near_landed'])
                                               for z in (b,r)], same_commands=b['actions']==r['actions']))
        records[name]=dict(rows=examples, source_sha256=_hash(fp))
    _write(ROOT/'transfer-result.json',dict(plan_sha256=_hash(TRANSFER),training_sha256=_hash(TRAINED),
           training_rewards=[r['score']['learner'] for r in source['rows']],
           uploaded_fragments=[r['planner'].get('credited_fragments',0) for r in source['rows']], comparisons=records))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('seal','demo','result','replay','lock-transfer','live','neighbors','ordinary','repeat','summarize-transfer'))
    ap.add_argument('--feeds',type=Path,default=bench.FEEDS)
    args=ap.parse_args()
    if args.stage=='seal':
        seal()
    elif args.stage=='demo':
        demo(args.feeds)
    elif args.stage=='result':
        result()
    elif args.stage=='replay':
        replay()
    elif args.stage=='lock-transfer':
        lock_transfer()
    elif args.stage=='summarize-transfer':
        summarize_transfer()
    else:
        advance(args.stage,args.feeds)
