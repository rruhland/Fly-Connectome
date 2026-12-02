"""One staged causal gain-versus-uncertainty check for reversible geometric preparation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import (tt323_partial_feedback as partial, tt328_continuous_feedback as course,
               tt329_partial_runtime as speed, tt330_tracking_preparation as geometry,
               tt332_rejoin_diagnostic as audit, tt332_reversible_plan as reserved)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=audit.ROOT/'guarded'
PLAN=ROOT/'stage-plan.json'
RESULT=ROOT/'stage-results.json'
DT=partial.DT
SHORT=3
LEASE=course.STOCK.MP.LEASE
# At most one synchronized-camera period's absolute reference debt. The stock solver lease
# above supplies the independent moving-target rejoin horizon. Neither comes from case scores.
DEBT_TICKS=2
RAIL=.8
EPS=1e-9
STAGED=((8751,partial.ROOT/'control.json.gz'),(4083,course.ROOT/'stock.json.gz'),(11066,course.ROOT/'stock.json.gz'))


def safe_reference(ref,shadow,stock_u,des,step,lo,hi):
    """Intersect the proposed reference segment with signed reserve, without imposing a correction."""
    stock=np.clip(ref+stock_u*step,lo,hi)
    virtual=np.clip(shadow+stock_u*step,lo,hi)
    deadline=np.clip(shadow+LEASE*stock_u*step,lo,hi)
    one=RAIL*step
    left=np.maximum(deadline-(LEASE-1)*one,virtual-DEBT_TICKS*one)
    right=np.minimum(deadline+(LEASE-1)*one,virtual+DEBT_TICKS*one)
    can_keep_old=(stock>=left-EPS)&(stock<=right+EPS)
    # Holding current measured stock intent fixed is hypothetical. Never force a catch-up
    # override when the currently updated stock controller changed that hypothesis.
    v=np.where(can_keep_old,np.clip(des,left,right),stock)
    v=np.where(abs(stock_u)>=RAIL-EPS,stock,v)
    return np.clip(v,lo,hi),virtual


class Guarded(geometry.Tracking):
    def __init__(self,*args):
        super().__init__(*args)
        self.flight=speed.attach(self.flight)
        self.reset_guard()
        a,b,c=self.body; aa=np.sqrt(a)
        self.short_body=np.vstack((aa,b/(1+aa),c/(1+aa)))

    def reset_guard(self):
        self.shadow=None;self.guard_notes=[];self.guard_counts=Counter()

    def propose(self,t,path,previous,q,dq,center,normal,J,Jn):
        ans=super().propose(t,path,previous,q,dq,center,normal,J,Jn)
        if ans is not None:
            eta=ans['eta']; tp,pp=previous
            now=partial.motion.flight_at(path,eta);old=partial.motion.flight_at(pp,eta+(t-tp)*DT)
            ans['paired_camera_aims']=[now[:3].tolist(),old[:3].tolist()]
        return ans

    def command(self,q,v,ref,shadow,stock_u,goal_rate):
        A,B,C=self.body
        correction=partial.step_bound(goal_rate,v,self.rate,self.acc)
        des=np.clip(q+np.clip((correction-A*v-C)/B,-.34,.34),self.lo,self.hi)
        old=np.clip(ref+self.stride*stock_u,self.lo,self.hi)
        raw=np.clip((des-ref)/self.stride,-RAIL,RAIL)
        u=np.clip(stock_u+np.clip(.62*(raw-stock_u),-partial.DELTA_LIMIT,partial.DELTA_LIMIT),-RAIL,RAIL)
        want=np.clip(ref+self.stride*u,self.lo,self.hi)
        allowed,virtual=safe_reference(ref,shadow,stock_u,want,self.stride,self.lo,self.hi)
        return old,want,allowed,virtual

    def predict_pair(self,q,dq,ref,stock_u,J,center,goal):
        # Compare the same attained current pose under both short closed-loop hypotheses.
        # Each hypothetical alternative step is guarded too. No fictitious prolonged command lease.
        A,B,C=self.short_body
        aims=np.asarray(self.sel['paired_camera_aims']); span=min(.18,self.sel['clock']-self.t*DT)
        steps=int(np.floor(span/DT+EPS))
        if steps<1:return None
        x0=q.copy();x1=q.copy();d0=dq.copy();d1=dq.copy();r0=ref.copy();r1=ref.copy();v1=self.shadow.copy()
        for k in range(steps):
            r0=np.clip(r0+stock_u*self.stride,self.lo,self.hi)
            _,_,r1,v1=self.command(x1,d1,r1,v1,stock_u,goal)
            d0=partial.step_bound(A*d0+B*(r0-x0)+C,d0,self.rate,self.acc)
            d1=partial.step_bound(A*d1+B*(r1-x1)+C,d1,self.rate,self.acc)
            x0=np.clip(x0+DT*d0,self.lo,self.hi);x1=np.clip(x1+DT*d1,self.lo,self.hi)
        stock=center+J@(x0-q);alt=center+J@(x1-q)
        gain=np.linalg.norm(aims-stock,axis=1)-np.linalg.norm(aims-alt,axis=1)
        uncertainty=float(np.linalg.norm(aims[0]-aims[1]))
        return dict(horizon_ticks=steps,two_fit_gains_m=gain.tolist(),directional_gain_lower_m=float(min(gain)),
                    camera_disagreement_m=uncertainty,net_margin_m=float(min(gain)-uncertainty),
                    incremental_projected_m=float(np.linalg.norm(alt-stock)))

    def action(self,t,eye,x,joints,reference,base,notes):
        started=perf_counter();self.t=t
        q=np.asarray(joints)[:5];ref=np.asarray(reference)[:5];before=self.old;self.old=q.copy()
        if before is None:return base
        self.shadow=ref.copy() if self.shadow is None else self.shadow
        dq=(q-before)/DT; center,n,J,Jn=self.ik.pose(q,jacobian=True);ans=np.asarray(base).copy()
        if self.end is not None:return ans
        if any(map(course.origin.evidence.strong,notes)):
            self.end=dict(tick=t,reason='ordinary_robust_two');return ans
        e=eye.latest
        if self.cue is not None and (t>self.cue['tick']+32 or t*DT>self.sel['clock']+.042 or x is not None and x[4]>.9):
            self.end=dict(tick=t,reason='cue_window_done_or_outgoing');return ans
        if (t%2==0 and x is not None and e is not None and abs(e.time-t*DT)<.002 and x[4]<-.9):
            spin=getattr(eye.filter,'rotation',lambda ts:np.zeros(3))(t*DT)
            path=self.flight.path(x[:3],x[3:6],spin,1,bounced=bool(e.bounced),horizon=.49)
            last=self.old_frame;self.old_frame=(t,path)
            if last is not None:
                pick=self.propose(t,path,last,q,dq,center,n,J,Jn)
                if pick is not None:
                    self.sel=pick
                    if self.cue is None:
                        self.cue={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in pick.items()}
                        self.cue.update(q=q.tolist(),blade=center.tolist(),normal=n.tolist(),bounced=bool(e.bounced),
                                        preceding_stock_searches=len(notes))
        stock_u=np.clip((np.clip(ans[:5],self.lo,self.hi)-ref)/self.stride,-RAIL,RAIL)
        virtual=np.clip(self.shadow+stock_u*self.stride,self.lo,self.hi)
        if self.sel is not None and t-self.sel['tick']<=4:
            goal=self.sel['desired'];old,want,new,virtual=self.command(q,dq,ref,self.shadow,stock_u,goal)
            changed=float(np.max(abs(new-old)))>EPS
            receipt=self.predict_pair(q,dq,ref,stock_u,J,center,goal) if changed else None
            go=bool(receipt and receipt['net_margin_m']>0)
            key='issued' if go else 'slew_or_rail' if not changed else 'below_optical_disagreement'
            self.guard_counts[key]+=1
            self.guard_notes.append(dict(tick=t,accepted=go,reason=key,model=receipt,
                existing_slew_debt_rad=(ref-self.shadow).tolist(),unprojected_rad=(want-old).tolist(),
                permitted_rad=(new-old).tolist(),stock_saturated_axes=np.flatnonzero(abs(stock_u)>=RAIL-EPS).tolist()))
            if go:
                ans[:5]=new;u=np.clip((new-ref)/self.stride,-RAIL,RAIL)
                self.changes.append(dict(tick=t,q=q.tolist(),body_rate=dq.tolist(),stock_u=stock_u.tolist(),
                                         issued=u.tolist(),estimated_echo_risk_mps=None))
        self.shadow=virtual
        self.timings.append(perf_counter()-started)
        return ans


class Participant(course.EpisodeParticipant):
    def __init__(self,*a,**k):
        super().__init__(*a,**k,controller=Guarded)

    def episode(self,closed=None):
        d=super().episode(closed)
        return dict(d,guard_decisions=dict(self.active.guard_counts),first_episode_guard_audit=self.active.guard_notes)

    def own_paid(self,tick,notes):
        old=self.active
        super().own_paid(tick,notes)
        if self.active is not old:self.active.reset_guard()


def source(f,i):
    d=_read(f); k=next(k for k,c in enumerate(d['cards']) if c['id']==i)
    return d['cards'][k],d['rows'][k]


def first(row):
    arr=row['placements']['delivered']; o=arr[0] if arr else None
    return dict(physical_input=arrival(row['events'],o) if o else None,
                touch=bool(o and o['near_contact']),contact=o['near_contact'] if o else None,
                paid=bool(o and o['near_landed']),answered=bool(o and o['near_landed'] and len(arr)>1))


def seal():
    if PLAN.exists():return course.checked(PLAN)
    reserved.seal(); rows=[];pins={}
    for i,f in STAGED:
        card,r=source(f,i); rows.append(dict(id=i,card=card,shot=r['shot'],tape=str(f),before=first(r)))
        pins[str(f)]=_hash(f)
    if [x['before']['answered'] for x in rows]!=[False,False,True] or not all(x['before']['physical_input'] for x in rows):
        raise ValueError('Required two known misses and one known paid-and-answered reference changed')
    pins|={str(f):_hash(f) for f in (course.SOURCE,course.STOCK.weights(course.SOURCE),reserved.PLAN,partial.PLAN,
                             Path(__file__),Path(geometry.__file__),Path(course.__file__))}
    p=dict(assessment=[r['card'] for r in rows],shots={str(r['id']):r['shot'] for r in rows},rows=rows,inputs=pins,cap=SHORT,
           method='One non-swept geometry-only preparation. Preserve saturated same-clock stock axes, and project the pending '
                  'reference into the exact slew box to rejoin the frozen-current-intent shadow in the native stock lease. '
                  'Limit cumulative model reference debt to one camera frame. Do not force catch-up after intent changes. '
                  'Compare signed-encoder-model progress on the two fresh public forecasts against the same attained body and '
                  'stock intent. Act only when the smaller incremental gain exceeds their distance. No saved future command or '
                  'grade enters any runtime decision. Same public rearm and ordinary strong handoff. Original stock tapes reused.',
           advance='All three first actual physical arrivals match. At least one of the two prior misses physically enacts a '
                   'changed command and legally returns with an actual powered answer. The original paid control remains paid '
                   'and answered. Otherwise keep all eight separately sealed independent invitations unopened.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


def stage():
    p=seal()
    with patch.object(course,'CAP',SHORT),patch.object(course.STOCK,'CAP',SHORT):
        d=course.run('feedback',plan=PLAN,folder=ROOT,participant=Participant)
    from .tt278_fresh_cell_transfer import replay_record
    out=[]
    for s,row in zip(p['rows'],d['rows'],strict=True):
        _,a=source(Path(s['tape']),s['id']); b=first(row); ep=row['tt328']['episodes'][0];w=ep['changed']
        n=w[0]['tick'] if w else min(len(row['actions']),len(a['actions']))
        if row['actions'][:n]!=a['actions'][:n]:raise ValueError('Prefix differs before a randomized or changed action')
        tt=n*DT+EPS
        if digest_json([e for e in row['events'] if e['time']<=tt])!=digest_json([e for e in a['events'] if e['time']<=tt]):
            raise ValueError('Initial unchanged command/event prefix drifted')
        native=replay_record('guarded',d,row)
        out.append(dict(id=s['id'],original=s['before'],guarded=b,same_input=b['physical_input']==s['before']['physical_input'],
                        changed=len(w),candidate_counts=ep['guard_decisions'],first_actual_change=w[0]['tick'] if w else None,
                        maximum_net_gain_margin_m=max((x['model']['net_margin_m'] for x in ep['first_episode_guard_audit'] if x['model']),default=None),
                        observed_clock=ep['cue'],timing=ep['p95_extra_active_ms'],native=native))
    ok=all(x['same_input'] and not x['native']['clearance']['penetration_samples'] for x in out) and out[-1]['guarded']['answered']
    ok=bool(ok and any(x['guarded']['answered'] and x['changed'] for x in out[:-1]))
    _write(RESULT,dict(stage_plan_sha256=_hash(PLAN),native_tape_sha256=_hash(ROOT/'feedback.json.gz'),rows=out,advance=ok))
    print([(x['id'],x['changed'],x['guarded']['answered'],x['maximum_net_gain_margin_m']) for x in out],ok,flush=True)
    return ok


def held():
    if not RESULT.exists() or not _read(RESULT)['advance']:
        raise ValueError('Do not open the independently assigned eight without a real physical stage pass')
    p=reserved.seal(); folder=ROOT/'held'; plan=folder/'plan.json'; folder.mkdir(parents=True,exist_ok=True)
    want={k:p[k] for k in ('assessment','shots','cap')}|dict(inputs=p['source_pins']|{str(reserved.PLAN):_hash(reserved.PLAN),
                                  str(RESULT):_hash(RESULT),str(Path(__file__)):_hash(Path(__file__))})
    if plan.exists() and _read(plan)!=want:raise ValueError('Independent ordinary assignment changed')
    if not plan.exists():_write(plan,want)
    for role in ('stock','feedback'):course.run(role,plan=plan,folder=folder,participant=Participant)
    with patch.object(course,'ROOT',folder),patch.object(course,'PLAN',plan),patch.object(course,'checked',lambda *_:want), \
         patch.object(course,'finished',lambda role:read_held(role,plan,folder)):
        course.report()


FINISHED=course.finished


def read_held(role,plan,folder):
    return FINISHED(role,plan=plan,folder=folder)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('action',choices=('seal','stage','held'));a=cli.parse_args().action
    if a=='seal':seal()
    elif a=='stage':stage()
    else:held()
