"""Recover the TT305 counterfactual forecast at two actual choices and a fixed sham."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt305_random_weak_slate as source, tt305_weak_slate_report as report
from . import tt38_joint_mpc as mpc
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled

ROOT = Path('artifacts/tt310_issued_forecast')
PLAN = ROOT/'protocol.json'
CASE = ((9046,'incumbent'),(9046,'random_alternative'),(12756,'incumbent'),(12756,'random_alternative'),(8858,'incumbent'))
DT = mpc.DT
LOOK = mpc.HORIZON+mpc.TAIL
NORMAL = source.normal
COURSE = NORMAL.COURSE
LEARNER = NORMAL.GAME.prior.drill.history.learner


def seal():
    if PLAN.exists():
        s=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in s['inputs'].items()):
            raise ValueError('A sealed source or assay changed')
        return s
    s=source.seal(); docs={role:_read(source.tape(role)) for role in source.ROLES}
    cases=[]
    for i,role in CASE:
        idx=next(j for j,c in enumerate(s['assessment']) if c['id']==i)
        a=docs[role]['rows'][idx]
        sham=i==8858
        fork=a['tt305']['choice']['tick'] if not sham else 60
        selected=next(v for v in a['searches'] if v['tick']==fork and v['chosen'] is not None)
        o=report.offer(a,fork)
        if not o or not (o['physical_paid'] and o['far_answer'] and o['physical_touch']):
            raise ValueError('Sealed originally legal contrast or sham missing')
        # Use the last full original control before contact, not a hand-tuned clock.
        impact_tick=int(np.ceil(o['hit']/DT-1e-9))-1
        separation=next(v for v in a['events'] if v.get('collider')=='learner_racket' and v['time']>=o['hit'])
        cases.append(dict(id=i,role=role,index=idx,fork=fork,impact_tick=impact_tick,leg=o['leg'],sham=sham,
                          capture_end=int(np.ceil(separation['time']/DT))+3,selected=selected))
    pinned=(Path(__file__),source.PLAN,*(source.tape(role) for role in source.ROLES),source.SOURCE,
            NORMAL.weights(source.SOURCE),COURSE.OPTIC,COURSE.PRACTICE,mpc.BANK,
            Path(mpc.__file__),Path(source.__file__),Path(NORMAL.opponent.__file__))
    p=dict(schema='tt310-issued-v-planned-public-twin-v1',cases=cases,
           inputs={str(f):_hash(f) for f in pinned},
           acquisition='One unchanged native prefix per five role/case entries, stopping three controls after observed blade separation; check every issued action, public search note, RGB-derived chosen component packet and encoder trace against TT305. Snapshot entire public nominal twin at the original selected candidate and the native achieved state at those evaluator clocks separately. No native state feeds any policy.',
           contrasts='Planned open-loop versus actual issued references from the same public twin. Diagnostic crossed translation, ball angular, and achieved-arm substitutions into isolated twins with the same issued action. A final local contact check starts at the last whole precontact control with evaluator attained ball and paddle state. No parameter changes or search; no hypothetical stroke issued to the native game.',
           scope='Two original exploratory pairs and one fixed successful first paid sham, not generalization or a new learner. Keep bit-exact versus roundoff-level pairing as previously sealed in TT305.')
    ROOT.mkdir(parents=True,exist_ok=True); _write(PLAN,p)
    return p


class Probe(source.Player):
    def robust(self,goals,rank,nominal):
        picked=super().robust(goals,rank,nominal)
        if self.search_tick==self.fork:
            a=self.engine.twin
            self.public=mujoco.MjData(a.model)
            mujoco.mj_copyData(self.public,a.model,a.data)
            self.bounced=bool(a._received_bounce)
            i=int(np.flatnonzero(rank==picked[0])[0]); g=np.asarray(goals[i]).copy()
            self.choice_plan=dict(goals=g,feedback=self.nominal_receipts[g.tobytes()][1].copy(),
                                  scores=self.nominal_receipts[g.tobytes()][0].copy(),
                                  in_robust_batch=self.controls(g))
        return picked


def body_names(a):
    model=a.model; xs=a._arm_ids[1][2]
    return [model.joint(int(model.actuator_trnid[j,0])).name for j in xs]


def ranges(model,names):
    for name,wq,wv in names:
        j=model.joint(name)
        yield name, slice(int(j.qposadr[0]),int(j.qposadr[0])+wq),slice(int(j.dofadr[0]),int(j.dofadr[0])+wv)


def shot_state(a,reference):
    d=a.data; m=a.model; bp,bv=a._ball_joint,a._ball_dof
    own={n:(d.qpos[q].copy(),d.qvel[v].copy(),d.qacc_warmstart[v].copy()) for n,q,v in ranges(m,
         [*( (n,1,1) for n in body_names(a)),('learner_paddle_free',7,6)])}
    gi=a._racket_ids[1]
    return dict(time=float(d.time),qball=d.qpos[bp:bp+7].copy(),vball=d.qvel[bv:bv+6].copy(),
                ball_warm=d.qacc_warmstart[bv:bv+6].copy(),spin=a.spin.copy(),arm=own,
                reference=np.asarray(reference).copy(),actual_ctrl=d.ctrl[a._arm_ids[1][2]].copy(),
                bounced=bool(a._received_bounce),blade=d.geom_xpos[gi].copy(),normal=d.geom_xmat[gi].reshape(3,3)[:,2].copy())


def transplant(a,ss,ball,body):
    d=a.data; m=a.model;bp,bv=a._ball_joint,a._ball_dof
    if ball:
        d.qpos[bp:bp+3]=ss['qball'][:3];d.qvel[bv:bv+3]=ss['vball'][:3]
    if ball=='full':
        d.qpos[bp+3:bp+7]=ss['qball'][3:];d.qvel[bv+3:bv+6]=ss['vball'][3:]
        d.qacc_warmstart[bv:bv+6]=ss['ball_warm']
    if body:
        for n,q,v in ranges(m,[*((z,1,1) for z in body_names(a)),('learner_paddle_free',7,6)]):
            d.qpos[q],d.qvel[v],d.qacc_warmstart[v]=ss['arm'][n]
        d.ctrl[a._arm_ids[1][2]]=ss['actual_ctrl']
    if ball or body:
        mujoco.mj_forward(m,d)


def schedules(start,actions,stride,low,high):
    q=np.asarray(start).copy();out=[]
    for u in actions:
        q=np.clip(q+np.asarray(u)*stride,low,high)
        out.append(q)
    if not out:
        raise ValueError('No issued actuator suffix')
    return mpc.tail(np.asarray(out),LOOK)


def output(actor,d0,bounced,goals,ss=None,ball=None,body=False,phase=None):
    e=actor.engine;a=e.twin
    mujoco.mj_copyData(a.data,a.model,d0)
    if ss is not None:
        if phase=='native_contact_clock':
            a.data.time=ss['time']
        transplant(a,ss,ball,body)
    a._received_bounce=bounced
    memo=np.zeros((1,9));path=np.full((1,LOOK,17),np.nan);closest=np.empty((1,19))
    rates,score=e.predict.trajectories(goals[None],mpc.AIM,mpc.HORIZON*DT,
                                       feedback=memo,traces=path,approaches=closest)
    reach=[]
    for j,r in enumerate(path[0]):
        if not np.isfinite(r).all():
            break
        c,n=actor.geometry.pose(r[6:11]);reach.append(dict(step=j,p=r[:3].tolist(),v=r[3:6].tolist(),
             paddle=c.tolist(),normal=n.tolist(),q=r[6:11].tolist(),issued_rate=rates[0,j].tolist()))
    c=closest[0]
    signed_radial=None
    if np.isfinite(c).all():
        d=c[1:4]-c[4:7];signed_radial=float(np.linalg.norm(d-np.dot(d,c[7:10])*c[7:10]))
    return dict(closest_m=float(memo[0,0]),touched=bool(memo[0,1]),
                outgoing=memo[0,2:5].tolist() if memo[0,1] else None,
                separation_xyz=memo[0,5:8].tolist() if memo[0,1] else None,
                virtual_patch_m=float(memo[0,8]) if memo[0,1] else None,
                legal=bool(np.isfinite(score[0,0])),score=score[0].tolist() if np.isfinite(score[0]).all() else None,
                closest_approach_at_s=None if not np.isfinite(c).all() else float(c[0]),
                approach=c.tolist() if np.isfinite(c).all() else None,
                approach_radial_m=signed_radial,trace=reach)


def xyz_delta(a,b):
    return {k:float(np.linalg.norm(np.subtract(a[k],b[k]))) for k in ('p','v','paddle','normal')}


def trace_errors(result,actual,start,limit):
    values=[]
    for row in result['trace']:
        tick=row['step']+start
        if tick not in actual or tick>limit:
            break
        z=actual[tick]; lat=dict(p=z['qball'][:3],v=z['vball'][:3],paddle=z['blade'],normal=z['normal'])
        if np.dot(lat['normal'],row['normal'])<0:
            lat['normal']=-lat['normal']
        values.append(dict(tick=tick,**xyz_delta(row,lat)))
    return values


def capture(case,doc,roster):
    row=doc['rows'][case['index']];look=case['fork']; impact=case['impact_tick'];stop=case['capture_end']
    c=doc['cards'][case['index']];ready=np.asarray(doc['ready'])
    model_bank=source.SOURCE;carry=_read(model_bank); cp=NORMAL.weights(model_bank)
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,'local')
    with np.load(cp) as f:
        serial=int(f['serial'])
    with enabled(),centered(ready),closing(NORMAL.opponent.arena()) as a:
        cam,rig,stride,lo,hi=mpc.resources(a)
        with patch.object(mpc,'Fragments',lambda f,e:COURSE.Carried(
                       f,e,practice=[COURSE.PRACTICE],held={z['id'] for z in roster['assessment']})):
            cover=LEARNER.season.fresh.shot.Coverage(_read(LEARNER.season.fresh.RISK))
            actor=Probe(mpc.BANK,raw,variant=doc['variant'],budget=doc['budget'],coverage=cover)
        try:
            COURSE.resume(actor,cp,dict(carry,rows=[None]*(serial-len(carry['rows']))+carry['rows']))
            actor.serial+=case['index'];actor.fork=look
            actor.assigned_alternative=case['role']=='random_alternative'
            actor.opaque_token=roster['opaque_random_tokens'][str(c['id'])]
            actor.begin()
            if actor.priors.digest()!=row['memory']['before']:
                raise ValueError('Frozen memory was not reproduced')
            a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed'])
            vision=mpc.Vision(rig,a.control_dt,raw=True)
            vision.eye=mpc.LearnedOptics(vision.eye,COURSE.OPTIC)
            ref=ready.copy(); x_seen=False; physical={};generated=[]
            for k in range(stop):
                q=a.joints
                if look<=k:
                    physical[k]=shot_state(a,ref)
                x=mpc.observed(vision,k,cam.capture() if k%2==0 else None,q)
                if x is not None and x[4]<-.9 and x[1]<-.90:
                    x_seen=True
                desired=ready
                if x is not None and (x[4]<-.9 or (x_seen and x[1]<.50)):
                    d,confidence=raw.get(x,q)
                    if d is not None:
                        desired=ready+confidence*(d-ready)
                desired=actor.step(k,vision.eye,x,q,ref,desired)
                u=np.clip((np.clip(desired,lo,hi)-ref)/stride,-.8,.8)
                if u.tolist()!=row['actions'][k]:
                    raise ValueError(f'Original motor diverged at {c["id"]} {case["role"]} tick {k}')
                generated.append(u.tolist())
                ref=np.clip(ref+u*stride,lo,hi); a.exchange(u,mpc.FAR_COMMAND)
            if digest_json(a.events)!=digest_json(row['events'][:len(a.events)]):
                raise ValueError('Original physical prefix changed')
            archived=row['tt305']; base_notes=[s for s in row['searches'] if s['tick']<stop]
            if (base_notes!=actor.notes or archived['encoder_blade'][:stop]!=actor.enc or
                [x for x in archived['stereo_exposures'] if x['tick']<stop]!=actor.exposures or
                 not case['sham'] and actor.choice!=archived['choice']):
                raise ValueError('Original decision, stereo or own encoder prefix changed')
            if not hasattr(actor,'public'):
                raise ValueError('Missing original full public candidate')
            twin=actor.engine.twin;k0=physical[look];k1=physical[impact];g=actor.choice_plan
            rs=schedules(k0['reference'],row['actions'][look:],stride,lo,hi)
            near=schedules(k1['reference'],row['actions'][impact:],stride,lo,hi)
            planned=output(actor,actor.public,actor.bounced,mpc.tail(g['goals'],LOOK))
            if not np.allclose(planned['outgoing'],g['feedback'][2:5],atol=1e-10,rtol=0) or \
               not np.allclose(np.asarray([r['issued_rate'] for r in planned['trace'][:5]]),g['in_robust_batch'],atol=1e-10,rtol=0):
                raise ValueError('Public reforecast did not reproduce selected candidate and first five issued rates')
            issued=output(actor,actor.public,actor.bounced,rs)
            trans=output(actor,actor.public,actor.bounced,rs,k0,'translation')
            ball=output(actor,actor.public,actor.bounced,rs,k0,'full')
            arm=output(actor,actor.public,actor.bounced,rs,k0,None,True)
            both=output(actor,actor.public,k0['bounced'],rs,k0,'full',True)
            local=output(actor,actor.public,k1['bounced'],near,k1,'full',True,phase='native_contact_clock')
            variants=dict(planned=planned,issued=issued,issued_native_translation=trans,
                          issued_native_ball=ball,issued_native_arm=arm,issued_native_ball_arm=both,near_contact_check=local)
            err={key:trace_errors(value,physical,impact if key=='near_contact_check' else look,impact) for key,value in variants.items()}
            naive=np.asarray([t['issued_rate'] for t in planned['trace'][:impact-look+1]])
            actual_u=np.asarray(row['actions'][look:look+len(naive)])
            gaps=np.linalg.norm(naive-actual_u,axis=1)
            x0=actor.public; bp,bv=twin._ball_joint,twin._ball_dof
            doc=dict(**case,prefix_controls=len(generated),prefix_events_sha=digest_json(a.events),
                     both_plan_notes=[s for s in actor.notes if look<=s['tick']<=impact],
                     true_in_world_only=dict(fork_state=digest_json(np.r_[k0['qball'],k0['vball'],k0['actual_ctrl']].tolist()),
                         optical_position_error_m=(x0.qpos[bp:bp+3]-k0['qball'][:3]).tolist(),
                         optical_velocity_error_mps=(x0.qvel[bv:bv+3]-k0['vball'][:3]).tolist(),
                         public_spin_local=x0.qvel[bv+3:bv+6].tolist(),actual_spin_world=k0['spin'].tolist(),
                         actual_bounce=k0['bounced'],public_bounce=actor.bounced),
                     plan_goals=g['goals'].tolist(),actual_references=rs.tolist(),
                     future_command_first_diff_tick=None if not np.any(gaps>1e-8) else look+int(np.flatnonzero(gaps>1e-8)[0]),
                     future_command_distances=gaps.tolist(),future_command_rms=float(np.sqrt(np.mean((naive-actual_u)**2))),
                     public_and_native_receipt=report.offer(row,look),models=variants,clock_aligned_trace_error=err)
            return doc
        finally:
            actor.close()
            cam.close()


def run():
    p=seal(); s=source.seal(); docs={role:_read(source.tape(role)) for role in source.ROLES}
    for case in p['cases']:
        f=ROOT/f'{case["id"]}-{case["role"]}.json.gz'
        if f.exists():
            if _read(f)['plan_sha256']!=_hash(PLAN):
                raise ValueError('Cannot resume a different retrace')
            continue
        d=capture(case,docs[case['role']],s)
        _write(f,dict(plan_sha256=_hash(PLAN),**d))
        print(case['id'],case['role'],d['future_command_first_diff_tick'],
              {k:r['outgoing'] for k,r in d['models'].items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('command',choices=('seal','run'));q=p.parse_args()
    seal() if q.command=='seal' else run()
