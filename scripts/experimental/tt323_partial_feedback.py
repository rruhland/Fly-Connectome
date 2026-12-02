"""One early bounded relative-motion contrast on all four exact TT321 first balls."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt321_relative_feedback as prior
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt323_partial_feedback')
PLAN=ROOT/'protocol.json'
DECK=ROOT/'short-plan.json'
RESULT=ROOT/'results.json'
stock, motion, DT, CAP=prior.stock,prior.motion,prior.DT,prior.CAP
HORIZONS=np.array([.125,.175,.225,.275,.325,.375,.425])
DELTA_LIMIT=.35


def calibrated(d):
    """Use directions seen in the encoders, not nominal rail speeds or fitted reward."""
    train=set(d['support']['train_releases']); count=Counter(); paths={}; rv=[];acc=[]
    for s in _read(prior.optical.PLAN)['roster']:
        if s['id'] not in train or not s['source'].endswith('-live'):continue
        f=prior.optical.ROOT/(prior.optical.key(s)+'.json.gz'); receipt=_read(f)
        if receipt['original_search_clocks']!=receipt['exact_original_search_outputs']:
            raise ValueError('Encoder envelope does not come from the exact public replay')
        q=np.asarray(receipt['encoder_blade'],float)[:,1:6]; v=np.diff(q,axis=0)/DT
        a=np.diff(v,axis=0)/DT; keep=np.max(abs(v[1:]),axis=1)>.25
        rv.extend(v[1:][keep]);acc.extend(a[keep]);count[s['id']]+=int(np.count_nonzero(keep)); paths[str(f)]=_hash(f)
    if len(count)<8 or len(rv)<200:raise ValueError('Unreliable public stock motor envelope')
    def signed(rows):
        x=np.asarray(rows); vals=np.quantile(x,[.025,.975],axis=0)
        if np.any(vals[0]>=0) or np.any(vals[1]<=0):raise ValueError('Missing signed stock muscle authority')
        return vals.tolist()
    return dict(velocity_rad_s=signed(rv),acceleration_rad_s2=signed(acc),moving_transitions_by_release=dict(count),sources=paths)


def seal():
    if PLAN.exists():return checked()
    plan=prior.checked(); data=_read(prior.DAT); envelope=calibrated(data)
    pins={str(f):_hash(f) for f in (prior.PLAN,prior.DAT,prior.PILOT,prior.ROOT/'stock.json.gz',
                       prior.ROOT/'stock.npz',prior.earlier.SOURCE,stock.weights(prior.earlier.SOURCE),
                       Path(prior.__file__),Path(stock.opponent.__file__))}|envelope['sources']
    p=dict(cards=plan['cards'],cap=CAP,source_pins=pins,physical_envelope=envelope,delta_bound=DELTA_LIMIT,
           horizon_samples_s=HORIZONS.tolist(),primary='Same first actual far strike, separation and near bounce on all four '
             'already inspected ordinary shots. At the first pair of coherent fresh visual flight forecasts, in a stock-limited '
             'observation-only policy take one bounded relative-feedback action; keep retargeting with real RGB and encoders. '
             'No ideal terminal inverse pose, reranking, synthetic reset, coach input or waiting for first stock search. '
             'Use independently attained signed rate and acceleration envelopes for desired motion. Yield to stock if it has '
             'an accepted robust-two plan, or vision expires. Preserve control harms, abstention and changed opening.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);_write(DECK,dict(assessment=[x['card'] for x in p['cards']],cap=CAP,parent=_hash(PLAN)))
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['source_pins'].items()):raise ValueError('Prospective source changed')
    return p


def step_bound(request,dq,velocity,acceleration):
    lo,hi=velocity; gross=np.clip(request,lo,hi)
    # If initially outside the observed range, do not demand an unobserved instantaneous jump back.
    return dq+np.clip(gross-dq,acceleration[0]*DT,acceleration[1]*DT)


class Partial:
    def __init__(self,a,d,env,stride,lo,hi,control):
        self.training=[x for x in d['labels'] if x['split']=='train']
        self.body=np.asarray(d['body']['coefficients']);self.ik=motion.BladeIK(a)
        self.flight=motion.BallFlight(a);self.control=control
        self.rate=np.asarray(env['velocity_rad_s']);self.acc=np.asarray(env['acceleration_rad_s2'])
        self.stride,self.lo,self.hi=(np.asarray(x)[:5] for x in (stride,lo,hi))
        self.old=None;self.old_frame=None;self.cue=None;self.sel=None;self.end=None;self.reasons=Counter()
        self.trace=[];self.changes=[];self.timings=[];self.dry_full=None

    def propose(self,t,path,prev,q,dq,c,n,J,Jn):
        clock,old=prev; delta=(t-clock)*DT
        if delta<2*DT-1e-9 or delta>4*DT+1e-9 or len(path)<2 or len(old)<2:return None
        lookup=np.r_[J,.12*Jn]; solve=np.linalg.solve(lookup.T@lookup+.06**2*np.eye(5),lookup.T)
        options=[]
        for time in HORIZONS:
            a,b=motion.flight_at(path,time),motion.flight_at(old,time+delta)
            if a is None or b is None or np.linalg.norm(a[:3]-b[:3])>.034 or np.linalg.norm(a[3:6]-b[3:6])>.70:continue
            p,v=np.split((a+b)*.5,2); F=prior.frame(v)
            if F is None or np.linalg.norm(p-c)>.64:continue
            for dist,d in prior.neighbors(self.training,prior.context(v),2):
                if dist>1.6:continue
                face=F@d['normal']; w=F@d['patch_velocity']; sign=1. if face@n>=0 else -1.
                gap=p-motion.CONTACT*face-c
                # Steering uses joint motion that the current state can plausibly obtain, not a demand
                # that the fitted donor pose be completed by this ball. Rate is feedback, not a tape.
                twist=np.r_[1.18*gap/max(.11,time)+.30*w, .12*sign*(face-sign*n)/max(.11,time)]
                req=solve@twist; step=step_bound(req,dq,self.rate,self.acc)
                vlim=np.clip(req,self.rate[0],self.rate[1]); horizon=min(.18,time)
                # Cheap local reachable movement estimate. Report it as a risk proxy, not a certificate.
                avg=.53*vlim+.47*step
                avg=np.clip(avg,(self.lo-q)/horizon,(self.hi-q)/horizon)
                moved=J@avg*horizon; ang=(Jn@avg)*horizon
                remains=np.linalg.norm(gap-moved); heading=np.linalg.norm(face-sign*(n+ang))
                after=motion.impulse(v,J@avg,face); wants=v+F@d['delta_ball']
                contact_risk=np.linalg.norm(after-wants)
                progress=np.linalg.norm(gap)-remains
                score=remains+.055*heading+.009*contact_risk+.006*dist-.13*progress
                options.append(dict(tick=t,clock=t*DT+time,eta=float(time),desired=req,limited=step,
                      aim=p,donor_release=d['release'],donor=d,remaining_from_partial_m=float(remains),
                      achieved_linear_proxy_m=float(np.linalg.norm(moved)),echo_risk_proxy_mps=float(contact_risk),
                      two_frame_ball_disagreement_m=float(np.linalg.norm(a[:3]-b[:3])),score=float(score)))
        return min(options,key=lambda alt:alt['score']) if options else None

    def action(self,t,eye,x,joints,reference,base,notes):
        st=perf_counter();q=np.asarray(joints)[:5]; ref=np.asarray(reference)[:5]; before=self.old;self.old=q.copy()
        if before is None:return base
        dq=(q-before)/DT;c,n,J,Jn=self.ik.pose(q,jacobian=True)
        self.trace.append([t,*q.tolist(),*c.tolist(),*n.tolist(),*dq.tolist()]);ans=np.asarray(base).copy()
        if self.end is not None:return ans
        if any(map(prior.evidence.strong,notes)):
            self.end=dict(tick=t,reason='ordinary_robust_two');return ans
        e=eye.latest
        if self.cue is not None and (t>self.cue['tick']+32 or t*DT>self.sel['clock']+.042 or x is not None and x[4]>.9):
            self.end=dict(tick=t,reason='cue_window_done_or_outgoing');return ans
        if (t%2==0 and x is not None and e is not None and abs(e.time-t*DT)<.002 and x[4]<-.9):
            spin=getattr(eye.filter,'rotation',lambda ts:np.zeros(3))(t*DT)
            path=self.flight.path(x[:3],x[3:6],spin,1,bounced=bool(e.bounced),horizon=.49)
            previous=self.old_frame;self.old_frame=(t,path)
            if previous is not None:
                pick=self.propose(t,path,previous,q,dq,c,n,J,Jn)
                if pick is not None:
                    self.sel=pick
                    if self.cue is None:
                        self.cue={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in pick.items() if k!='donor'}
                        self.cue.update(q=q.tolist(),blade=c.tolist(),normal=n.tolist(),bounced=bool(e.bounced),
                                        preceding_stock_searches=len(notes))
                        if self.control:
                            # One evaluator-only full pose fit on the same named early packet. Never reaches the actor.
                            shadow=prior.Feedback.__new__(prior.Feedback); shadow.model=self.body;shadow.committed=False
                            shadow.ik,shadow.rows,shadow.stride=self.ik,self.training,self.stride
                            full=shadow.options(t,path,previous,q,dq)
                            self.dry_full=dict(tested=len(full),valid=sum(x['valid'] for x in full),best=(None if not full else
                                {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in full[0].items() if k!='donor'}))
        if self.sel is not None and t-self.sel['tick']<=4 and not self.control:
            A,B,C=self.body
            v=step_bound(self.sel['desired'],dq,self.rate,self.acc)
            proposed=np.clip(q+np.clip((v-A*dq-C)/B,-.34,.34),self.lo,self.hi)
            old_u=np.clip((np.clip(ans[:5],self.lo,self.hi)-ref)/self.stride,-.8,.8)
            raw=np.clip((proposed-ref)/self.stride,-.8,.8)
            u=np.clip(old_u+np.clip(.62*(raw-old_u),-DELTA_LIMIT,DELTA_LIMIT),-.8,.8)
            if np.max(abs(u-old_u))>1e-8:
                ans[:5]=ref+u*self.stride
                self.changes.append(dict(tick=t,q=q.tolist(),body_rate=dq.tolist(),stock_u=old_u.tolist(),issued=u.tolist(),
                                           desired_attained_rate=v.tolist(),estimated_echo_risk_mps=self.sel['echo_risk_proxy_mps']))
        self.timings.append(perf_counter()-st)
        return ans


def run(role):
    p=seal(); d=_read(prior.DAT); result=ROOT/(role+'.json.gz'); stock_tape=_read(prior.ROOT/'stock.json.gz')
    roster=p['cards'];original=stock.MP.play;i=len(_read(result)['rows']) if result.exists() else 0
    def loads(f):
        if Path(f)!=stock.FEEDS:raise ValueError('Wrong measured source')
        return {x['card']['id']:x['shot'] for x in roster}
    def wrap(*args,**kwargs):
        nonlocal i
        a,stride,lo,hi,card,shot,player=(args[k] for k in (0,3,4,5,7,8,10)); r=roster[i]
        if r['card']!=card or r['shot']!=shot:raise ValueError('Exact archived case changed')
        servo=Partial(a,d,p['physical_envelope'],stride,lo,hi,role=='control'); orig=player.step
        def step(t,eye,x,q,ref,base):
            current=orig(t,eye,x,q,ref,base)
            return servo.action(t,eye,x,q,ref,current,player.notes)
        with patch.object(player,'step',step):row=original(*args,**kwargs)
        o=row['placements']['delivered']; orig_row=stock_tape['rows'][i]; exact=arrival(row['events'],o[0]) if o else None
        stop=servo.changes[0]['tick'] if servo.changes else len(row['actions'])
        if row['actions'][:stop]!=orig_row['actions'][:stop]:raise ValueError('Prefix changed before an issued command')
        ea=[e for e in row['events'] if e['time']<=stop*DT+1e-9];eb=[e for e in orig_row['events'] if e['time']<=stop*DT+1e-9]
        if digest_json(ea)!=digest_json(eb):raise ValueError('Native prefix changed before physical authority')
        for c in servo.changes:
            u=np.asarray(row['actions'][c['tick']][:5]);c['actual_issued']=u.tolist()
            if np.max(abs(u-c['issued']))>1e-7:raise ValueError('Desired correction is not the command that was issued')
        row['tt323']=dict(case=r['case'],cue=servo.cue,end=servo.end,trace=servo.trace,changed=servo.changes,first_full_pose_shadow=servo.dry_full,
                         same_first=exact==r['exact_input'],incoming=exact,actual_touch=o[0]['near_contact'] if o else None,
                         answered=bool(len(o)>1 and o[0]['near_landed']),own_return=bool(o and o[0]['near_landed']),
                         feedback_p95_ms=float(np.quantile(servo.timings,.95))*1000 if servo.timings else None)
        i+=1
        print(role,card['id'],row['score']['learner'],row['score']['opponent'],len(servo.changes),
              servo.cue['tick'] if servo.cue else None,servo.end,flush=True)
        return row
    with (patch.object(stock.MP,'play',wrap),patch.object(stock.MP,'measured_launches',loads),
          patch.object(stock,'checked',lambda:_read(DECK)),patch.object(stock,'CAP',CAP),prior.fast.enabled()):
        stock.evaluate(role=role,plan=DECK,path=result,source=prior.earlier.SOURCE,draw_count=len(roster))


def report():
    p=checked(); t={r:_read(ROOT/(r+'.json.gz')) for r in ('control','partial')}; out=[]
    for role,d in t.items():
        tape=ROOT/(role+'.json.gz'); weights=stock.weights(tape)
        if (d['cards']!=[q['card'] for q in p['cards']] or d['mode']!='frozen' or d['cap']!=CAP or
            d['carry_sha256']!=_hash(prior.earlier.SOURCE) or d['plan_sha256']!=_hash(DECK) or
            d['checkpoint_sha256']!=_hash(weights)):
            raise ValueError('Wrong commissioned or observer-only scope')
        with np.load(weights) as a,np.load(stock.weights(prior.earlier.SOURCE)) as b:
            if not all(np.array_equal(a[k],b[k]) for k in ('states','goals','tags')):
                raise ValueError('The feedback action mutated the base movement archive')
    for s,a,b in zip(p['cards'],t['control']['rows'],t['partial']['rows'],strict=True):
        x,y=a['tt323'],b['tt323']; aq,bq=np.asarray(x['trace']),np.asarray(y['trace']);ticks=min(len(aq),len(bq))
        ca=x['cue']['tick'] if x['cue'] else None; hit=x['actual_touch']; after_hit=None
        travel=None; reference_stop=None
        if ca is not None:
            after_hit=int(np.floor(hit['time']/DT)) if hit else int(np.floor(x['cue']['clock']/DT))
            ref=aq[np.searchsorted(aq[:,0],ca)]; end=aq[min(len(aq)-1,np.searchsorted(aq[:,0],after_hit))]
            travel=dict(from_tick=ca,through_tick=int(end[0]),stock_joint_delta_rad=(end[1:6]-ref[1:6]).tolist(),
               stock_blade_delta_mm=(1000*(end[6:9]-ref[6:9])).tolist(),
               stock_face_rotation_deg=float(np.degrees(np.arccos(np.clip(end[9:12]@ref[9:12],-1.,1.)))))
            reference_stop=min(ticks,int(np.searchsorted(aq[:,0],after_hit,side='right')))
        paired=slice(0,reference_stop if reference_stop else ticks)
        dxyz=np.linalg.norm(aq[:ticks,6:9][paired]-bq[:ticks,6:9][paired],axis=1)
        dangle=np.degrees(np.arccos(np.clip(np.sum(aq[:ticks,9:12][paired]*bq[:ticks,9:12][paired],axis=1),-1.,1.)))
        actual_qdiff=np.linalg.norm(aq[:ticks,1:6][paired]-bq[:ticks,1:6][paired],axis=1)
        out.append(dict(id=s['card']['id'],case=s['case'],same_first=[x['same_first'],y['same_first']],
          cue_ticks=[ca,y['cue']['tick'] if y['cue'] else None],changed_commands=len(y['changed']),
          actual_both_scored=[[r['score']['learner'],r['score']['opponent']] for r in (a,b)],
          actual_touch=[x['actual_touch'],y['actual_touch']],answered=[x['answered'],y['answered']],
          stock_travel_through_touch_or_early_appointment=travel,stock_early_full_pose_shadow=x['first_full_pose_shadow'],
          max_actual_blade_delta_mm=float(1000*np.max(dxyz)),max_actual_orientation_delta_deg=float(np.max(dangle)),
          max_actual_joint_delta_norm_rad=float(np.max(actual_qdiff)),risk_estimate_at_first=y['cue'],
          partial_policy_p95_ms=y['feedback_p95_ms'],plant_motor_audit=b['motor_audit']))
    _write(RESULT,dict(protocol=_hash(PLAN),summary=out,tape_sha256={r:_hash(ROOT/(r+'.json.gz')) for r in t}))
    for r in out:print(r['id'],r['same_first'],r['changed_commands'],r['answered'],r['max_actual_blade_delta_mm'],flush=True)


def witness():
    from .tt278_fresh_cell_transfer import replay_record
    checked(); rows={}
    for role in ('control','partial'):
        f=ROOT/(role+'.json.gz'); doc=_read(f)
        rows[role]=dict(tape_sha256=_hash(f),record=[replay_record(role,doc,r) for r in doc['rows']])
    _write(ROOT/'native-replay.json',dict(protocol_sha256=_hash(PLAN),roles=rows))
    print({role:sum(x['clearance']['samples'] for x in d['record']) for role,d in rows.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','control','partial','report','witness'));s=p.parse_args().stage
    if s=='seal':seal()
    elif s=='report':report()
    elif s=='witness':witness()
    else:run(s)
