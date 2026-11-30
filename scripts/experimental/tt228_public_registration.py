"""Can a physically earned early stock stroke be selected from public observations?"""

import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt228_early_real_striker as early, tt228_stock_depth_teacher as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt32_opponent import stereo
from .tt33_joint import flight_at_plane
from .tt37_joint_capture import observed
from .tt37_opponent_audit import CourtClearance, guarded
from .tt72_retarget_trajectory import FullPose
from .tt225_transition_curriculum import flight

STATION=t.timing.station
PLAN,MODEL,OUT=(t.ROOT/k for k in ('camera-protocol.json','camera-lesson.json.gz','camera-held.json.gz'))
FOLD=Path('artifacts/tt97_return_to_center/live.json.gz')
BOARD=(('lesson',t.SOURCE,43,12968),('routine',t.SOURCE,36,15253),('routine',t.SOURCE,86,11127),
       ('boundary',t.SOURCE,183,3395),('strict low',FOLD,105,2721),('strict low',FOLD,121,2707))
CAM_MODES=('ordinary','cue-independent','public-warp')
FEED=.64
CAP=3


def winning_lesson():
    d=_read(early.O)
    if not d['complete']:raise ValueError('Need actual independently repeated parent qualification')
    return next(v for r in d['rows'] if r['case']['id']==12968 for v in r['nominated'] if v['actual']['qualified'])


def seal():
    win=winning_lesson(); cases=[]; srcs={f:_read(f) for f in (t.SOURCE,FOLD)}
    for role,source,i,id in BOARD:
        d=srcs[source];c,r=d['cards'][i],d['rows'][i]; o=r['placements']['delivered'][0]
        f=flight(o['receive_line']);x,h=f[:2]
        if c['id']!=id or c['opening']!='random' or not o['near_bounce']:
            raise ValueError('Unexpected archived independent regulation trial')
        if (role=='routine')!=bool(o['near_landed']) or (role=='strict low' and not (abs(x)<=.10 and h<1.00)):
            raise ValueError('Wrong archived control role')
        cases.append(dict(role=role,source=str(source),index=i,card=c,deep_x_m=x,deep_h_m=h))
    d=dict(cases=cases,inputs={str(f):_hash(f) for f in (t.PLAN,t.SOURCE,FOLD,early.O,STATION.PLAN,STATION.START,
           STATION.START_BANK,STATION.COURSE.OPTIC,Path(__file__).resolve().relative_to(Path.cwd()))},
       pupil=dict(inherited_from=str(STATION.START),source_answer=win['actual']['event_sha256'],own_legal_cap=1,cap_after_opponent_answer=CAP),
       design='Reacquire the single native paid lesson in the exact actual centered world with the standard public camera and encoder trace. Distill the original issued sequence, the time from the first optical outward feed-plane crossing to the beginning of preparation, the first eligible public optical incoming forecast, and the encoder precontact pose from the source public outgoing reversal. The early movement is a universal preparation on every fixed treatment episode, scheduled by the outgoing feed image only, never predicted opponent intent, release ID or seed. Ordinary starts with the same frozen TT180 actually carried memory on every branch. Public warp and cue-independent branch use identical early preparation and make their switch at the same feed cue. After the first coherent actual visual incoming forecast within depth+.0<=y<1.05, public actor can use the forecast difference from the donor to rephase time and shift the corresponding encoder-centered approach. The blind registration arm retains the same acquired sequence but no future optical differences. Both are bounded in absolute q offset and arrival timing. Same-release late-only test denies all preparation until the first allowable camera forecast, starts from the actual ordinary body, and then joins the same registered motor movement at its current phase. No actual native ball state, exact contact event, archived future action or source ID is read from held world by the selected control.',
       gates='Same actual incoming digest as ordinary before outcome on all physical starts. Advance from source only if the blind/registered public cue independently reproduces a new clean actual paid+answered lesson. Only a strictly independent new low with a clean actual paid+powered answer beyond ordinary and blind and no routine loss supports registration; count all fixed attempts and absent gates. No motor credit, diagnosis not full games. Native physical replay of every new legitimate paid success if one occurs.',
       priority='At most one worker at nice at least 5; no active ordinary process restarts.')
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Changed camera assignment')
    _write(PLAN,d)


def fp(x):
    return digest_json([x['far_contact'],x['near_bounce'],x['receive_line']])


def recording(spec):
    d=_read(Path(spec['source']));i=spec['index'];return d['rows'][i]


class Cues:
    def __init__(self):
        self.stereo=[];self.feed=None;self.forecast=None;self.early=None;self.turn=None

    def see(self,tick,p,view):
        now=tick*t.MP.DT
        if p is not None and np.isfinite(p).all() and -1.96<p[1]<1.98 and .52<p[2]<1.68:
            if self.stereo:
                prev,p0=self.stereo[-1]; s=(p[1]-p0[1])/max(1.e-6,(tick-prev)*t.MP.DT)
                if self.feed is None and p0[1]<FEED<=p[1] and s>1.:
                    self.feed=dict(at=tick,phase=float(prev+(tick-prev)*(FEED-p0[1])/(p[1]-p0[1])),xyz=p.tolist())
                if self.early is None and self.feed and p0[1]>.37 and p[1]>.35 and s<-1.8:
                    self.early=dict(at=tick,phase=tick,xyz=p.tolist())
                if self.turn is None and self.early and p0[1]<-.89 and p[1]<-.70 and s>1.2:
                    self.turn=dict(at=tick,phase=.5*(prev+tick),xyz=p.tolist())
            self.stereo.append((tick,p.copy()))
        if self.forecast is None and self.feed and view is not None:
            z=flight_at_plane(view,now)
            if z is not None and .0<z[6]<1.05 and .18<z[0]<.72:
                self.forecast=dict(at=tick,contact_prediction=float(tick+z[0]/t.MP.DT),
                                   at_receive_plane=z[1:6].tolist(),source_y=float(z[6]),rms=float(z[7]))

    def summary(self):
        return dict(feed=self.feed,earliest_public_far_direction=self.early,first_usable_forecast=self.forecast,
                    outgoing_turn=self.turn)


class Borrow:
    def __init__(self,mode,known,lo,hi,stride,body):
        self.mode=mode;self.d=known;self.lo=lo;self.hi=hi;self.stride=stride
        self.start=None;self.first=None;self.registration=None;self.issued=0;self.did_prepare=False
        self.body=body

    def command(self,tick,q,ref,cue,standard):
        if self.mode=='ordinary' or cue.feed is None:return standard
        demo=self.d; d=demo['ledger']; clock=cue.feed['phase']+d['startup_delay_ticks']
        start=max(cue.feed['at'],int(round(clock)))
        if tick<start:return standard
        # These decisions have no access to any actual planted opponent state.
        self.start=start
        if self.mode=='late-only' and cue.forecast is None:return standard
        if self.first is None:
            self.first=dict(tick=tick,read_q=q.tolist(),read_ref=ref.tolist())
        phase=tick-start
        if phase>len(demo['u'])-8:return standard
        if self.mode in ('public-warp','late-only') and cue.forecast and self.registration is None:
            f=cue.forecast; old=d['first_usable_forecast']; delta=np.array(f['at_receive_plane'])-old['at_receive_plane']
            offset=float(np.clip((f['contact_prediction']-start)-(old['contact_prediction']-d['lesson_origin']),-6.,6.))
            xi=np.asarray(d['encoder_near_public_turn'])[:5]; _,R,J,W=self.body.frame(xi,True)
            M=np.vstack((J[[0,2]],.08*np.cross(W.T,R[:,2]).T)); goal=np.r_[np.clip(delta[:2],[-.10,-.058],[.10,.058]),np.zeros(3)]
            dq=(M.T@np.linalg.solve(M@M.T+.022**2*np.eye(len(M)),goal)).clip(-.24,.24)
            # A too-different late visible ball is declined by the public policy;
            # early prepositioning cost remains in the evaluation.
            valid=abs(delta[0])<=.14 and abs(delta[1])<=.075 and abs(delta[3])<=1.2
            self.registration=dict(decision_tick=tick,accepted=bool(valid),delta=delta.tolist(),shift_ticks=offset,dq=dq.tolist(),
                                   achieved_q_at_choice=q.tolist(),achieved_ref_at_choice=ref.tolist())
        if self.registration and not self.registration['accepted']:return standard
        self.issued+=1
        if cue.forecast is None:self.did_prepare=True
        if self.registration is None:
            return demo['u'][phase]
        reg=self.registration; offset=reg['shift_ticks'];dq=np.asarray(reg['dq'])
        if self.mode!='late-only' and abs(offset)<1.e-9 and np.max(abs(dq))<1.e-9:
            return demo['u'][phase]
        weight=float(np.clip((tick-reg['decision_tick']+1)/13.,0.,1.))
        weight=weight**2*(3.-2.*weight)
        y=demo['next_ref']; ix=np.arange(len(y)); when=phase-weight*offset
        goal=np.array([np.interp(when,ix,y[:,j]) for j in range(6)])
        goal[:5]+=weight*dq
        return np.clip((np.clip(goal,self.lo,self.hi)-ref)/self.stride,-.8,.8)


def execute(box,spec,row,mode,lesson=None,forced=None,clearance=None):
    a,cam,rig,lim,ready,raw,actor,_=box
    stride,lo,hi=lim;c=spec['card'];started=process_time();actions=[]; pub=[]; net=[]; touch=[]
    t.setup(a,row,c); actor.begin(); before=actor.priors.digest()
    if clearance is not None:guarded(a,clearance)
    else:a.sample_clearance(False)
    eye=t.MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=t.MP.LearnedOptics(eye.eye,STATION.COURSE.OPTIC)
    cues=Cues(); referee=a._contacts; reference=np.array(ready); sensed=False
    controller=Borrow(mode,lesson,lo,hi,stride,FullPose(a)) if forced is None else None
    rb,gb,gn=a._racket_ids[1],a._geom_ids['ball'],a._geom_ids['net']
    def trace(v):
        for con in a.data.contact:
            if con.efc_address<0 or gb not in con.geom:continue
            if gn in con.geom:net.append(float(a.data.time))
            if rb in con.geom and not touch:
                blade=a.data.geom_xmat[rb].reshape(3,3)[:,2]; rel=con.pos-a.data.geom_xpos[rb]
                touch.append(dict(t=float(a.data.time),radius_m=float(np.linalg.norm(rel-(rel@blade)*blade)),align=float(abs(con.frame[:3]@blade))))
        return referee(v)
    with patch.object(a,'_contacts',trace):
        for tick in range(min(a.max_steps,500)):
            q=a.joints
            frames=cam.capture() if tick%2==0 else None
            x=observed(eye,tick,frames,q)
            if frames is not None:cues.see(tick,stereo(frames,rig.fixed),eye.eye.latest)
            if x is not None and x[4]<-.9 and x[1]<-.90:sensed=True
            desired=np.array(ready)
            if x is not None and (x[4]<-.9 or sensed and x[1]<.50):
                z,confidence=raw.get(x,q)
                if z is not None:desired+=confidence*(z-desired)
            if forced is None:
                desired=actor.step(tick,eye.eye,x,q,reference,desired)
                baseline=np.clip((np.clip(desired,lo,hi)-reference)/stride,-.8,.8)
                u=controller.command(tick,q,reference,cues,baseline)
            else:
                if tick>=len(forced):break
                u=forced[tick]
            target=np.clip(reference+stride*u,lo,hi)
            if frames is not None or forced is not None:
                pub.append(dict(tick=tick,q=q.tolist(),ref=reference.tolist(),next_ref=target.tolist(),u=np.asarray(u).tolist(),
                                pv=None if x is None else x.tolist()))
            _,_,done,cap,_=a.exchange(u,t.MP.FAR_COMMAND); actions.append(np.asarray(u).tolist());reference=target
            if done or cap or a.legal_returns+a.rival_returns-1>=CAP:break
    if actor.priors.digest()!=before:raise ValueError('Frozen learner received new exam memory')
    ss=a.point_placements(); got=ss['delivered'][0] if ss['delivered'] else None
    e=list(a.events); s=audit(e,opening_side=1); payout=bool(got and got['near_landed']); reply=payout and s['opponent']>=2
    net_help=False
    if touch:
        hit=touch[0]['t']; land=next((z['time'] for z in e if z['kind']=='legal_return' and z.get('side')==1 and z['time']>hit),None)
        net_help=any(u>=hit and (land is None or u<=land+1.e-8) for u in net)
    off=None if clearance is None else a.clearance_result()
    clean=bool(reply and not net_help and touch and touch[0]['radius_m']<=t.RADIUS and touch[0]['align']>=t.ALIGN
               and off is not None and not off['penetration_samples'])
    return dict(mode=mode,actions=actions,events=e,event_sha256=digest_json(e),score=s,placements=ss,context=cues.summary(),
                native_incoming_sha256=fp(got) if got else None,actual_paid=payout,powered_answer=reply,clean=clean,
                first_touch=touch[0] if touch else None,referee_net_help=net_help,registrar=None if controller is None else
                dict(start_tick=controller.start, first_issued=controller.first, chose=controller.registration,
                     issued=controller.issued,used_preface=controller.did_prepare),clearance=off,
                public_rows=pub,actual_RGB=[[n,p.tolist()] for n,p in cues.stereo],cpu_s=process_time()-started)


def run(stage):
    STATION.nice_required();p=_read(PLAN)
    if any(_hash(Path(f))!=sha for f,sha in p['inputs'].items()):raise ValueError('Changed camera transfer sources')
    s=_read(STATION.PLAN)
    with STATION.actor_resources(s,'center') as box:
        a=box[0]; cd=t.MP.arena(width=64,height=48,detail='cad'); guard=CourtClearance(cd.model,articulated=True)
        try:
            if stage=='lesson':
                spec=p['cases'][0]; original=recording(spec); win=winning_lesson()
                entire=win['independent_launch_repeat']['full_controls']; forced=np.asarray(entire)
                acquired=execute(box,spec,original,'physical-teacher',forced=forced,clearance=guard)
                if acquired['event_sha256']!=win['actual']['event_sha256'] or not acquired['clean']:
                    raise ValueError('Public observation changed original stock actuator/replay')
                cue=acquired['context']; f=win['fork']; ready=np.asarray(box[3]).tolist()
                if cue['feed'] is None or cue['first_usable_forecast'] is None or cue['outgoing_turn'] is None:
                    _write(MODEL,dict(protocol=_hash(PLAN),qualifies=False,capture=acquired)); return
                rt=acquired['public_rows']
                hist=np.array([g['next_ref'] for g in rt[f:]])
                q=rt[min(len(rt)-1,max(f+5,round(cue['outgoing_turn']['phase'])-1))]['q']
                ledger=dict(startup_delay_ticks=f-cue['feed']['phase'],lesson_origin=f,first_usable_forecast=cue['first_usable_forecast'],
                            encoder_near_public_turn=q,ready=ready,first_public_feed=cue['feed'],
                            immediate_far_camera=cue['earliest_public_far_direction'])
                memory=dict(protocol=_hash(PLAN),qualifies=True,ledger=ledger,u=forced[f:].tolist(),next_ref=hist.tolist())
                _write(MODEL,dict(memory,capture=acquired));print('TT228 actual public lesson',cue,flush=True)
                return
            d=_read(MODEL)
            if not d['qualifies'] or d['protocol']!=_hash(PLAN):
                print('Stop, actual optical sequence never acquired required cues',flush=True);return
            d['u']=np.asarray(d['u']);d['next_ref']=np.asarray(d['next_ref']); book=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
            for spec in p['cases'][len(book['rows']):]:
                r=recording(spec); modes=CAM_MODES+('late-only',) if spec['role']=='lesson' else CAM_MODES
                result={}
                for mode in modes:
                    res=execute(box,spec,r,mode,d,clearance=guard);result[mode]=res
                    fresh=mode!='ordinary' and res['clean'] and not result['ordinary']['clean']
                    if fresh:
                        ctrl=res['actions'];rerun=execute(box,spec,r,'verification',forced=np.asarray(ctrl),clearance=guard)
                        if res['event_sha256']!=rerun['event_sha256']:raise ValueError('Prospective gain independent replay missed')
                        res['replay_sha256']=rerun['event_sha256']
                    print(spec['card']['id'],spec['role'],mode,res['actual_paid'],res['powered_answer'],res['clean'],res['registrar'],flush=True)
                book['rows'].append(dict(spec=spec,arms=result,same_native_incoming=len({x['native_incoming_sha256'] for x in result.values()})==1));_write(OUT,book)
                if spec['role']=='lesson' and not result['public-warp']['clean']:
                    book['stop']='Registered source did not physically reproduce a new clean paid-and-answered strike';break
            book['complete']=len(book['rows'])==len(p['cases']);_write(OUT,book)
        finally:cd.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','lesson','held'));s=p.parse_args().stage
    seal() if s=='seal' else run(s)
