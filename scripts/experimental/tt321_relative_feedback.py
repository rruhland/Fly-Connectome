"""Falsify a public relative-effect feedback stroke on four known ordinary openings."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import (tt287_ordinary_cell_learning as stock, tt295_moving_capture as motion,
               tt302_original_stereo_replay as optical, tt314_low_course as earlier,
               tt316_native_driver as fast, tt321_wide_leverage as evidence)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=evidence.ROOT
PLAN=ROOT/'protocol.json'
DAT=ROOT/'effect-support.json'
PILOT=ROOT/'paired-results.json'
BASE=Path('artifacts/tt307_carried_transfer')
EXCLUDE=Path('artifacts/tt318_paired_reward_search/protocol.json')
LABELS=Path('artifacts/tt305_weak_choice_calibration/optical-fit-receipts.json.gz')
DT=1/60.
CAP=3
DOCKET=(('frozen',7333,'untouched_right'),('frozen',8751,'touched_left'),
        ('before',9983,'late_paid_right'),('before',12055,'late_paid_center'))
EPS=1e-8


def frame(velocity):
    """Transpose converts a world vector to approach, up, and transverse components."""
    v=np.asarray(velocity,float); l=np.linalg.norm(v)
    if l<.65:
        return None
    a=v/l; z=np.array([0.,0.,1.]); b=z-a[2]*a; nb=np.linalg.norm(b)
    if nb<.20:
        return None
    b=b/nb
    return np.column_stack((a,b,np.cross(a,b)))


def context(velocity):
    return np.array([np.linalg.norm(velocity)/1.15,velocity[2]/.85])


def effects(deny):
    """No true ball, joint target, geometry, or sign prescription in the fitted action labels."""
    physical={r['shot']['id']:r for k,f in optical.SOURCES.items() if k.endswith('-live') for r in _read(f)['rows']}
    per_win={};bad=Counter()
    for r in _read(LABELS)['rows']:
        if r['release'] in deny:
            bad['excluded_release']+=1;continue
        score=physical[r['release']]['score']['shots']; t=r['image_time_s']
        # Only the ordinary scoring clock associates a public echo with a reward. Never read a native
        # hit clock, touch, ball position, or velocity. The next physical far score confirms answered.
        q=[j for j in range(1,len(score)-1) if [a['side'] for a in score[j-1:j+2]]==[-1,1,-1]
              and score[j-1]['landing']<t<score[j]['landing'] and t+.07<score[j]['landing']<t+2.2]
        if len(q)!=1:
            bad['no_unique_reward_then_answer_window']+=1;continue
        v=np.asarray(r['incoming']);normal=np.asarray(r['normal']);tangent=np.asarray(r['tangent']);out=np.asarray(r['outgoing'])
        f=frame(v); ln=np.linalg.norm(normal)
        if f is None or ln<.65 or r['radius_m']>.055:
            bad['unresolved_interior_projection_or_approach']+=1;continue
        n=-normal/ln
        per_win.setdefault((r['release'],q[0]),[]).append(dict(release=r['release'],score_index=q[0],
                           split=r['split'],features=context(v).tolist(),
                           normal=(f.T@n).tolist(),patch_velocity=(f.T@(v-normal-tangent)).tolist(),
                           delta_ball=(f.T@(out-v)).tolist(),radius_m=r['radius_m']))
    bad['ambiguous_multiple_public_echoes']=sum(len(z) for z in per_win.values() if len(z)!=1)
    return [z[0] for z in per_win.values() if len(z)==1],dict(bad)


def neighbors(rows, feature, n):
    k=np.array([a['features'] for a in rows]);d=np.linalg.norm(k-feature,axis=1)
    out=[];used=set()
    for j in np.argsort(d,kind='stable'):
        r=rows[j]
        if r['release'] not in used:
            out.append((float(d[j]),r));used.add(r['release'])
            if len(out)==n:break
    return out


def support(rows):
    train=[q for q in rows if q['split']=='train'];test=[q for q in rows if q['split']=='held']
    # These are public achieved outgoing effects, not alternative-action or policy-value predictions.
    if len({q['release'] for q in train})<5 or len({q['release'] for q in test})<4:
        raise ValueError('Independent public signed support too sparse for the physical pilot')
    mean=np.mean([q['delta_ball'] for q in train],axis=0); by_group={}
    for x in test:
        n=neighbors(train,np.asarray(x['features']),3);d=np.asarray([r['delta_ball'] for _,r in n]);y=x['delta_ball']
        by_group.setdefault(x['release'],[]).append([n[0][0],np.linalg.norm(np.mean(d,axis=0)-y),
                                          min(np.linalg.norm(d-y,axis=1)),np.linalg.norm(mean-y)])
    m=np.mean([np.mean(v,axis=0) for v in by_group.values()],axis=0)
    return dict(train_labels=len(train),held_labels=len(test),train_releases=sorted({q['release'] for q in train}),
                held_releases=sorted(by_group),equal_release_mean_nearest_context=float(m[0]),
                equal_release_mean_over_three_donor_error_mps=float(m[1]),
                equal_release_mean_oracle_best_three_error_mps=float(m[2]),
                equal_release_mean_grand_mean_error_mps=float(m[3]))


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('A fixed physical source or learned effect set changed')
    return p


def seal():
    if PLAN.exists():return checked()
    denied=_read(EXCLUDE)
    exclusions={q['card']['id'] for q in denied['initial_cases']}|{
        c['id'] for r in denied['invites'].values() for c in r}
    source=_read(earlier.SOURCE); state=source['rows'][-1]['memory']['after']; frames=[];files=set()
    for role,i,tag in DOCKET:
        f=BASE/(role+'.json.gz'); d=_read(f); files.add(f)
        k=next(k for k,c in enumerate(d['cards']) if c['id']==i); row=d['rows'][k]; of=row['placements']['delivered'][0]
        if (i in exclusions or row['memory']['before']!=state or bool(of['near_landed'])!=tag.startswith('late_paid')
                or tag.startswith('untouched') and of['near_contact'] or len(evidence.slates(row,0))<2
                or any(evidence.strong(v) for v in evidence.slates(row,0)[:2])):
            raise ValueError('Wrong fixed no-plan or late-recovering ordinary source')
        frames.append(dict(source=str(f),source_index=k,case=tag,card=d['cards'][k],shot=row['shot'],
                           exact_input=arrival(row['events'],of)))
    eligible,notes=effects(exclusions|{x['card']['id'] for x in frames}); diag=support(eligible)
    body,bfit=motion.body_fit()
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(DAT,dict(support=diag,omitted=notes,labels=eligible,body=bfit))
    files.update((earlier.SOURCE,stock.weights(earlier.SOURCE),LABELS,EXCLUDE,DAT,*optical.SOURCES.values(),
                  stock.COURSE.OPTIC,*motion.BODY_SOURCES,Path(stock.opponent.__file__)))
    p=dict(cards=frames,cap=CAP,pins={str(f):_hash(f) for f in sorted(files)},
           formulation='One ordinary TT273 round per role per preserved release. No imposed outgoing direction, mirror, fixed strike depths or donor q path. '
             'Two consecutive weak original-camera decisions permit a bounded blend toward the common first step of two viable feedback effects; '
             'third weak permits commit. A recovered strong plan immediately protects the paid incumbent before commit. '
             'Fresh pictures and actual joint state retarget the selected effect; thereafter normal ordinary control resumes. '
             'Archive known-place work is a physical falsifier, not a new held population. Donors use the prior immutable whole-launch train/held partition.',
           advance='Both named no-plan misses must actually be paid and legally answered on the same incoming, '
             'including the untouched case. Both late paid controls must be preserved. Actual changed commands, physical scores and all abstentions count.')
    _write(PLAN,p)
    print('TT321 sealed',diag,flush=True)
    return p


class Feedback:
    def __init__(self,arena,rows,model,stride,lo,hi):
        self.ik=motion.BladeIK(arena); self.flight=motion.BallFlight(arena)
        self.rows=rows;self.model=model;self.path=None;self.plan=None; self.donor=None
        self.stride,self.lo,self.hi=(np.asarray(x)[:5] for x in (stride,lo,hi))
        self.opened=False; self.finished=False;self.committed=False;self.channels=[];self.calls=[];self.changed=[]
        self.prev_joint=None; self.clocks=[]; self.latencies=[]

    def options(self,t,path,old,q,dq):
        ta,prev=old; dt=(t-ta)*DT
        if dt>4*DT or dt<2*DT-EPS or len(path)<2 or len(prev)<2:
            return []
        A,B,C=self.model; rates=np.minimum(5.0,np.maximum(1.2,B*self.stride*5))
        out=[]; spent=set()
        # Contact time is allowed to move continuously with observations. Here sample the forecast's clock,
        # not hand-chosen court depths. After committing keep the family's allowed time window local.
        sweep=(np.arange(.075,.46,.046) if not self.committed else
               self.plan['clock']-t*DT+np.array([-.032,0.,.032]))
        for req in sweep:
            if req<.035 or req>path[-1,0] or req<path[0,0]:continue
            k=int(np.argmin(abs(path[:,0]-req)))
            if k in spent:continue
            spent.add(k); time=float(path[k,0]);old_v=motion.flight_at(prev,time+dt); v=path[k,1:7]
            if old_v is None or np.linalg.norm(v[:3]-old_v[:3])>.036:continue
            pos,vin=np.split((v+old_v)*.5,2); F=frame(vin)
            if F is None:continue
            D=(neighbors(self.rows,context(vin),2) if not self.committed else [(0.,self.donor)])
            for dist,d in D:
                if dist>1.6:continue
                n=F@d['normal']; surface=F@d['patch_velocity']; target_out=vin+F@d['delta_ball']
                goal=pos-motion.CONTACT*n; qt, (center,face,J,Jn)=self.ik.fit(goal,n,q)
                if face@n<0: face,Jn=-face,-Jn
                jac=np.r_[J,.10*Jn]; aim=np.r_[surface,np.zeros(3)]
                qd=np.linalg.solve(jac.T@jac+.028**2*np.eye(5),jac.T@aim)
                qd=np.clip(qd,-rates,rates); body=J@qd
                travel=max(abs(qt-q-np.clip(dq*.025,-.035,.035))/rates)+.018
                fit_gap=max(np.linalg.norm(center-a[:3]+motion.CONTACT*face) for a in (v,old_v))
                orientation=np.linalg.norm(face-n)
                echo=max(np.linalg.norm(motion.impulse(a[3:6],body,face)-target_out) for a in (v,old_v))
                toward=min(float((body-a[3:6])@face) for a in (v,old_v))
                good=bool(fit_gap<.040 and orientation<.36 and echo<1.45 and travel<time+.008 and toward>.65)
                merit=fit_gap+.08*orientation+.018*echo+.32*max(0.,travel-time)+.003*dist
                out.append(dict(clock=t*DT+time, q=qt,qdot=qd, donor=d, fit_gap_m=float(fit_gap),
                                echo_error_mps=float(echo), inward_relative_mps=toward,slack_s=float(time-travel),
                                orientation_error=float(orientation), valid=good, merit=float(merit),
                                intended_relative_out_change=(target_out-vin).tolist(),goal=goal.tolist()))
        out.sort(key=lambda v:v['merit'])
        return out

    def servo(self,plan,t,q,dq):
        tleft=plan['clock']-t*DT; qt,vel=plan['q'],plan['qdot']
        error=qt-q
        desired=(np.clip(1.45*error/max(.060,tleft)-.42*vel,-4.7,4.7) if tleft>.087
                 else vel+np.clip((error-max(0.,tleft)*vel)*10.,-3.3,3.3))
        A,B,C=self.model
        return np.clip(q+np.clip((desired-A*dq-C)/B,-.36,.36),self.lo,self.hi)

    def action(self,t,eye,x,joints,reference,base,notes):
        start=perf_counter(); oldq=self.prev_joint
        q=np.asarray(joints)[:5]; self.prev_joint=q.copy(); ref=np.asarray(reference)[:5]
        if self.finished or oldq is None:return base
        self.opened|=bool(notes)
        if not self.opened:return base
        e=eye.latest
        if x is not None and x[4]>.9 and (self.committed or len(notes)>=3):
            self.finished=True;return base
        if not self.committed and any(map(evidence.strong,notes)):
            self.finished=True;return base
        if self.plan is not None and t*DT-self.plan['clock']>.055:
            self.finished=True;return base
        dq=(q-oldq)/DT;selected=[]
        if (t%2==0 and x is not None and e is not None and abs(e.time-t*DT)<.002 and x[4]<-.9):
            spin=getattr(eye.filter,'rotation',lambda ts:np.zeros(3))(t*DT)
            path=self.flight.path(x[:3],x[3:6],spin,1,bounced=bool(e.bounced),horizon=.52)
            if self.path is not None and len(notes)>=2:
                candidates=self.options(t,path,self.path,q,dq)
                selected=[a for a in candidates if a['valid']]
                brief=lambda a:{k:v for k,v in a.items() if k not in ('q','qdot','donor')}|{'donor_release':a['donor']['release']}
                self.calls.append(dict(tick=t,weak_searches=len(notes),eligible=len(selected),tested=len(candidates),
                                       best=brief(candidates[0]) if candidates else None))
                if selected and (not self.committed or abs(selected[0]['clock']-self.plan['clock'])<.065):
                    if len(notes)>=3 or self.committed:
                        self.committed=True;self.plan=selected[0];self.donor=self.plan['donor']
                        self.clocks.append(t)
            self.path=(t,path)
        ans=np.array(base,float)
        normal=np.clip((np.clip(ans[:5],self.lo,self.hi)-ref)/self.stride,-.8,.8)
        if self.committed and self.plan is not None:
            req=self.servo(self.plan,t,q,dq);ans[:5]=req
        elif len(notes)==2 and len(selected)>1:
            a=selected[0]
            b=next((z for z in selected[1:] if z['donor']['release']!=a['donor']['release']),None)
            if b is not None:
                rates=[np.clip((self.servo(s,t,q,dq)-ref)/self.stride,-.8,.8) for s in (a,b)]
                if np.max(abs(rates[0]-rates[1]))<.34:
                    ans[:5]=ref+self.stride*(normal+np.clip(.35*(np.mean(rates,axis=0)-normal),-.18,.18))
        realized=np.clip((np.clip(ans[:5],self.lo,self.hi)-ref)/self.stride,-.8,.8)
        if np.max(abs(realized-normal))>1e-9:
            self.changed.append(dict(tick=t,phase='commit' if self.committed else 'prepare',q=q.tolist(),
                                     joint_request=realized.tolist(),stock_request=normal.tolist()))
        self.latencies.append(perf_counter()-start)
        return ans


def source_row(case):
    return _read(Path(case['source']))['rows'][case['source_index']]


def run(role):
    p=seal(); ds=_read(DAT);d=ROOT/(role+'.json.gz'); deck=ROOT/'short-plan.json'
    roster=p['cards']; original=stock.MP.play
    setup=dict(assessment=[c['card'] for c in roster],cap=CAP,parent=_hash(PLAN))
    if not deck.exists():_write(deck,setup)
    if _read(deck)!=setup:raise ValueError('Trial roster changed')
    i=len(_read(d)['rows']) if d.exists() else 0
    def rows(path):
        if Path(path)!=stock.FEEDS:raise ValueError('Incorrect launch source')
        return {x['card']['id']:x['shot'] for x in roster}
    def hook(*args,**kw):
        nonlocal i
        a,stride,lo,hi,card,x,pl=(args[k] for k in (0,3,4,5,7,8,10)); spec=roster[i]
        if card!=spec['card'] or x!=spec['shot']:raise ValueError('A selected exact opening changed')
        obj=Feedback(a,[q for q in ds['labels'] if q['split']=='train'],
                     np.asarray(ds['body']['coefficients']),stride,lo,hi)
        old=pl.step
        def step(t,eye,visual,q,ref,base):
            u=old(t,eye,visual,q,ref,base)
            return obj.action(t,eye,visual,q,ref,u,pl.notes) if role=='feedback' else u
        with patch.object(pl,'step',step):row=original(*args,**kw)
        o=row['placements']['delivered']; same=arrival(row['events'],o[0]) if o else None
        nominal=source_row(spec); z=min(len(row['actions']),len(nominal['actions']))
        first=obj.changed[0]['tick'] if obj.changed else z
        if row['actions'][:first]!=nominal['actions'][:first]:raise ValueError('Original command prefix changed before authority')
        if role=='stock' and row['actions'][:z]!=nominal['actions'][:z]:raise ValueError('Short ordinary reference did not replay')
        if not obj.changed and row['actions']!=nominal['actions'][:len(row['actions'])]:
            raise ValueError('An abstained controller changed ordinary action')
        old_prefix=[e for e in nominal['events'] if e['time']<=first*DT+EPS]
        new_prefix=[e for e in row['events'] if e['time']<=first*DT+EPS]
        if digest_json(old_prefix)!=digest_json(new_prefix):raise ValueError('Native prefix diverged prior to changed command')
        row['tt321']=dict(role=role,case=spec['case'],same_opening=same==spec['exact_input'],exact_input=same,
             original_input=spec['exact_input'],changed_actions=obj.changed,chosen_refresh_clocks=obj.clocks,
             candidate_audit=obj.calls,own_paid=bool(o and o[0]['near_landed']),
             actual_powered_answer=bool(len(o)>1),native_contact=o[0]['near_contact'] if o else None,
             local_p95_ms=float(np.quantile(obj.latencies,.95))*1000 if obj.latencies else None)
        i+=1; print(role,card['id'],row['score']['learner'],row['score']['opponent'],len(obj.changed),flush=True)
        return row
    with (patch.object(stock.MP,'play',hook),patch.object(stock.MP,'measured_launches',rows),
          patch.object(stock,'checked',lambda:setup),patch.object(stock,'CAP',CAP),fast.enabled()):
        stock.evaluate(role=role,plan=deck,path=d,source=earlier.SOURCE,draw_count=len(roster))


def report():
    p=checked(); versions={k:_read(ROOT/(k+'.json.gz')) for k in ('stock','feedback')}; rows=[]
    inputs={}
    for role,d in versions.items():
        f=ROOT/(role+'.json.gz'); w=stock.weights(f)
        if (d['cards']!=[q['card'] for q in p['cards']] or d['mode']!='frozen' or d['cap']!=CAP or
            d['carry_sha256']!=_hash(earlier.SOURCE) or d['plan_sha256']!=_hash(ROOT/'short-plan.json') or
            d['checkpoint_sha256']!=_hash(w)):
            raise ValueError('Tapes did not share the exact frozen source, assigned scope and hold state')
        with np.load(w) as x,np.load(stock.weights(earlier.SOURCE)) as y:
            if not all(np.array_equal(x[k],y[k]) for k in ('states','goals','tags')):
                raise ValueError('A trial mutated the ordinary comparator')
        inputs[role]=_hash(f)
    for ref,a,b in zip(p['cards'],versions['stock']['rows'],versions['feedback']['rows'],strict=True):
        rec=[r['tt321'] for r in (a,b)]; stages=Counter(q['phase'] for q in rec[1]['changed_actions'])
        exact_events=digest_json(a['events'])==digest_json(b['events'])
        if not stages and not (exact_events and a['actions']==b['actions']):
            raise ValueError('An abstention changed stock actions or native events')
        rows.append(dict(id=ref['card']['id'],case=ref['case'],control_probe_actions=dict(stages),
                 same_actual_input=[x['same_opening'] for x in rec],legal_and_answered=[
                     x['own_paid'] and x['actual_powered_answer'] for x in rec],
                 touch=[x['native_contact'] for x in rec],same_entire_short_native_events=exact_events,
                 native_own_far_scores=[[r['score']['learner'],r['score']['opponent']] for r in (a,b)],
                 local_p95_ms=rec[1]['local_p95_ms'],candidate_calls=len(rec[1]['candidate_audit']),
                 eligible_candidate_count=sum(q['eligible'] for q in rec[1]['candidate_audit'])))
    counts=dict(paid_and_answered=[sum(x['legal_and_answered'][j] for x in rows) for j in range(2)],
                absent_or_changed_first=sum(not all(x['same_actual_input']) for x in rows),
                advanced=all(all(x['same_actual_input']) and x['legal_and_answered'][1] for x in rows))
    _write(PILOT,dict(plan_sha256=_hash(PLAN),tape_sha256=inputs,
         scope='Four preassigned short already observed mechanism checks, not a held panel',rows=rows,counts=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','stock','feedback','report'))
    stage=cli.parse_args().stage
    if stage=='seal':seal()
    elif stage=='report':report()
    else:run(stage)
