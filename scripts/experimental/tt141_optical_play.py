"""Audit same-clock optical fusion, then play a sealed set of full physical games."""

import argparse
from collections import Counter

from pathlib import Path
from time import monotonic, process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt75_factorial_optics as factorial
from . import tt75_forward_install as forward
from . import tt75_ordinary_play as tt75
from . import tt141_optical_fusion as fusion
from .tt31_curriculum import card, opening_candidates
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt141_optical_fusion')
PLAN = ROOT/'protocol.json'
OPTICAL = ROOT/'same-action-optics.json'
FACTORS = factorial.ROOT/'factorial.json'
T80 = tt75.tt80
COURSE = T80.course
MP = COURSE.mpc
SEASON = T80.season
ARM_MODES = ('stock','dense','fixed','adaptive')


def ids_from(path, key):
    return {r['id'] if 'id' in r else r['card']['id'] for r in _read(path)[key]}


def freeze(feeds):
    if PLAN.exists():
        raise FileExistsError('Official assessment already fixed')
    opt = _read(FACTORS)
    if not opt['complete'] or opt['protocol_sha256']!=_hash(factorial.PLAN):
        raise ValueError('Original four-component optical audit is not sealed')
    forbidden = [(T80.PLAN,'practice'),(SEASON.CARRY,'cards'),(MP.BANK.with_suffix('.json'),'practice'),
                 (COURSE.PRACTICE.with_suffix('.json'),'practice'),(SEASON.fresh.RISK,'rows'),
                 (factorial.SOURCE,'cards')]
    excluded = set().union(*(ids_from(p,k) for p,k in forbidden))
    rng = np.random.default_rng(141750626)
    ids = [r['id'] for r in opening_candidates(MP.measured_launches(feeds)) if r['id'] not in excluded]
    if len(ids)<6:
        raise ValueError('Shared release pool has too few novel measured recordings')
    cards = [dict(card(int(c),'full',int(i),int(rng.integers(1,2**30))),profile='reach',opening='random',
                  reply_seed=int(rng.integers(1,2**30))) for i,c in enumerate(rng.permutation(ids)[:6])]
    pin = [feeds,FACTORS,factorial.PLAN,*[p for p,k in forbidden],COURSE.OPTIC,MP.BANK,COURSE.PRACTICE,
           SEASON.CARRY.with_suffix('').with_suffix('.npz'),Path(fusion.__file__),Path(forward.__file__),
           Path(factorial.__file__),Path(__file__)]
    _write(PLAN,dict(schema='tt141-one-clock-optical-fusion-1',practice=cards,excluded=sorted(excluded),
          settings=_read(factorial.PLAN)['settings'],sources={str(p):_hash(p) for p in pin},
          gate=dict(minimum_fused_common=14,minimum_covered_common=22,minimum_horizontal_relative_gain=.1,
                    maximum_vertical_regression_mm=1.),
          whole='Six new measured source releases sampled without opening performance selection. Whole normal stock, TT75 full dense and fixed hybrid arms start at original frozen carry. Same sole original fixture, photographed input, signed motor bounds, standard continuous live draws and cap240, no phase-reset play. Evaluate all preassigned releases. Existing TT75 first32 and extensions untouched. Adaptive arm is an optional separate trial only after its own optical gate.'))
    print('whole fixed',[c['id'] for c in cards],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['sources'].items()):
        raise ValueError('Immutable source or code changed')
    return p


def pending_snapshot(mode, now, a, b, learner):
    w = fusion.FIXED if mode=='fixed' else learner.weights
    return fusion.Current(now,fusion.combine(a,b,w),True)


def evaluate():
    p=checked(); source=_read(factorial.SOURCE); original=_read(FACTORS)
    windows={(r['game'],r['tick']):r for r in original['rows']}
    if len(windows)!=len(original['rows']):
        raise ValueError('Duplicated optical decision clock')
    rows=[]
    start=process_time()
    modes=('fixed','adaptive')
    for gi,(c,r) in enumerate(zip(source['cards'][:len(source['rows'])],source['rows'],strict=True)):
        history=r['forward_observer']; notes=history['decisions']; exposures=history['public_points']; k=0
        points={round(s['time']*120):np.asarray(s['point']) for s in exposures if s['point'] is not None}
        refs=np.asarray([s['reference'] for s in notes])
        models=factorial.OpticalClinic(body=True)
        learn=fusion.DelayedCovariance(); nwin=0
        try:
            axes=models.actuators
            strides=models.twin._joint_increments[axes]*models.predict.micro
            terminal=np.clip(refs[-1]+strides*np.asarray(r['actions'][-1]),models.twin._joint_low[axes],models.twin._joint_high[axes])
            refs=np.vstack([refs,terminal])
            for note in notes:
                tick=note['tick']; now=tick/60
                while k<len(exposures) and exposures[k]['time']<=now+1.e-8:
                    px=exposures[k]; k+=1
                    learn.ingest(px['time'],px['point'],delivered_by=now)
                old=None if note['prior'] is None else np.asarray(note['prior'])
                dense=np.asarray(note['belief']) if note['forward_source']=='upgraded' else None
                inbound=fusion.compatibility(old,dense)
                if inbound=='joint_inbound':
                    learn.plan(now,old,dense)
                current=None if old is None else fusion.Current(now,old,True)
                models.observe(tick,fusion.Tracker(current,None) if current is not None else SimpleNamespace(latest=None),
                               np.asarray(note['encoders']),np.asarray(note['reference']))
                w=windows.get((gi,tick))
                if w is None:
                    continue
                if (old is None or dense is None or not np.allclose(old,w['original_pv'],atol=1.e-12,rtol=0.) or
                        not np.allclose(dense,w['dense_pv'],atol=1.e-12,rtol=0.)):
                    raise ValueError('Immutable native optical windows no longer have the same two observations')
                o=w['reception_label_time']; out={}
                if inbound=='joint_inbound':
                    nxt=refs[tick+1:tick+1+factorial.FRAMES]
                    goals=np.pad(nxt,((0,factorial.FRAMES-len(nxt)),(0,0)),mode='edge')[None]
                    for mode in modes:
                        state=pending_snapshot(mode,now,old,dense,learn)
                        models.latest=state;models.tracker=fusion.Tracker(state,None);models.bounced=True
                        if not models.sync():
                            raise ValueError('Joint optical snapshot missing at the same clock')
                        trace=np.full((1,factorial.FRAMES,17),np.nan)
                        fb=np.zeros((1,9))
                        _,y=models.predict.trajectories(goals,MP.AIM,MP.HORIZON*MP.DT,traces=trace,feedback=fb)
                        error=None
                        if o is not None:
                            q=points[round(o*120)]; off=(o-now)*60; lo=int(np.floor(off)); f=off-lo
                            if 0<=lo<factorial.FRAMES-1:
                                estimate=(1-f)*trace[0,lo,:3]+f*trace[0,lo+1,:3]
                                if np.isfinite(estimate).all():error=(estimate-q).tolist()
                        out[mode]=dict(reception_error_xyz_m=error,legal=bool(np.isfinite(y[0,0])),
                                       separation=bool(fb[0,1]),pv=state.pv.tolist())
                else:
                    out={m:w['modes']['original_pv_zero'] for m in modes}
                nwin+=1
                rows.append(dict(game=gi,release=c['id'],leg=w['leg'],tick=tick,gate=inbound,
                                 adaptive_weights=learn.weights.tolist(),labels_before_choice=learn.n,
                                 old=w['modes']['original_pv_zero'],dense=w['modes']['dense_pv_dense_spin'],
                                 all_baselines_measurable=all(m['reception_error_xyz_m'] is not None for m in w['modes'].values()),
                                 **out))
        finally:
            models.twin.close()
        print('optical game',gi,c['id'],nwin,flush=True)
    summary={}
    common=[r for r in rows if r['all_baselines_measurable']]
    for mode in modes:
        paired=[r for r in common if r[mode]['reception_error_xyz_m'] is not None]
        errors={m:1000*np.mean(np.abs([r[m]['reception_error_xyz_m'] for r in paired]),axis=0)
                for m in ('old','dense',mode)}
        gain=1-errors[mode][:2].mean()/errors['old'][:2].mean()
        z_error=errors[mode][2]-errors['old'][2]
        g=p['gate']; eligible=sum(r['gate']=='joint_inbound' for r in paired)
        summary[mode]=dict(covered=len(paired),eligible=eligible,errors_xyz_mm={k:v.tolist() for k,v in errors.items()},
                           horizontal_gain=float(gain),vertical_delta_mm=float(z_error),
                           passed=bool(eligible>=g['minimum_fused_common'] and len(paired)>=g['minimum_covered_common'] and
                                       gain>=g['minimum_horizontal_relative_gain'] and z_error<=g['maximum_vertical_regression_mm']))
    _write(OPTICAL,dict(plan=_hash(PLAN),source=_hash(FACTORS),common_baselines=len(common),rows=rows,summary=summary,
                        actual_plant_steps=0,compute_cpu_s=process_time()-start))
    print(summary,flush=True)


def play(feeds, mode, *, limit, resume):
    p=checked(); start=monotonic(); cpu=process_time()
    if mode!='stock':
        gate=_read(OPTICAL)
        if gate['plan']!=_hash(PLAN) or not gate['summary']['fixed' if mode=='dense' else mode]['passed']:
            raise ValueError('Do not run a hybrid without its sealed optical gate')
    out=ROOT/f'{mode}.json.gz'
    if out.exists() and not resume:
        raise FileExistsError('Use --resume to append to this assigned course')
    past=_read(out) if resume else None
    start_n=len(past['rows']) if past is not None else 0
    count=[start_n]
    if start_n>=len(p['practice']):
        return
    old_play=MP.play
    coverage=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))

    class StopBoundary(Exception):
        pass

    def wrapper(*pos,**kw):
        if count[0]>=limit:
            raise StopBoundary()
        actor=pos[10]; original_step=getattr(actor.step,'__func__',actor.step); priors=actor.priors
        if mode=='stock':
            row=old_play(*pos,**kw)
        else:
            a=MP.arena(); wide,rig,stride,lo,hi=MP.resources(a); session=None
            try:
                if not all(np.array_equal(a,b) for a,b in zip((stride,lo,hi),pos[3:6],strict=True)):
                    raise ValueError('Optical adapter changed the physical installation or limits')
                session=forward.Session(a,rig,wide,p['settings'])
                cm=forward.attach(actor,session) if mode=='dense' else fusion.attach(actor,session,adaptive=mode=='adaptive')
                with cm as audit:
                    row=old_play(a,wide,rig,stride,lo,hi,*pos[6:],**kw)
                row['hybrid_observation']=dict(session.stats(),**audit,public_points=session.points,
                                                same_motor_step=original_step is getattr(actor.step,'__func__',actor.step),
                                                same_prior_memory=priors is actor.priors,
                                                counts=dict(Counter(n['source'] for n in audit['decisions'])))
            finally:
                if session is not None:session.close()
                if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
                wide.close();a.close()
        count[0]+=1
        print(mode,'game',count[0],'score',row['score']['learner'],flush=True)
        return row

    args=SimpleNamespace(feeds=feeds,mode='frozen',deck='practice',cap=240,carry=SEASON.CARRY,n=len(p['practice']),
                         resume=resume,out=out)
    with T80.enabled(),patch.object(COURSE,'PLAN',PLAN),patch.object(MP,'play',wrapper), \
            patch.object(MP,'MPC',lambda *a,**kw:SEASON.Player(*a,coverage=coverage,**kw)):
        try:
            COURSE.run(args)
        except StopBoundary:
            pass
    data=_read(out)
    data.update(fusion_mode=mode,elapsed_segments=data.get('elapsed_segments',[])+[dict(begin=start_n,end=count[0],
                cpu_s=process_time()-cpu,wall_s=monotonic()-start)],complete=count[0]==len(p['practice']))
    _write(out,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','optical',*ARM_MODES))
    parser.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    parser.add_argument('--limit',type=int,default=6)
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if a.stage=='plan':freeze(a.feeds)
    elif a.stage=='optical':evaluate()
    else:play(a.feeds,a.stage,limit=a.limit,resume=a.resume)
