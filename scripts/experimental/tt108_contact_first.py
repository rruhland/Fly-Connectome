"""Learn mounted ordinary motions from ball arcs placed around attained blade patches."""

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from . import tt98_world_waveform as world
from . import tt104_reanchor_impulse as impulse
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import DRAG, LIFT, Rollout
from .tt44_paired_credit import State, prefix


ROOT=Path('artifacts/tt108_contact_first')
SOURCE=Path('artifacts/tt90_installation_learning/practice.json.gz')
SEALED=world.body.ROOT/'season-prefix64.json.gz'
PLAN=ROOT/'protocol.json'
PRACTICE=ROOT/'practice.json.gz'
MODEL=ROOT/'inverse.npz'
HELD=ROOT/'held.json.gz'
MP=world.MP
SCHOOL=world.SCHOOL
H=SCHOOL.H
CLOCK=np.arange(1,H+1)
BUDGET_MOVES=8
PER_MOVE=6
LIMIT=12


def freeze():
    if PLAN.exists():raise ValueError('Do not overwrite the predeclared paired assay')
    d=_read(SOURCE); held=_read(SEALED)
    risks=[]
    for i,(c,r) in enumerate(zip(d['cards'],d['rows'],strict=True)):
        for j,o in enumerate(r['placements']['delivered']):
            if not o.get('near_landed') or not all(o.get(k) for k in ('far_contact','near_bounce','receive_line','near_contact')):continue
            x,y,z=o['receive_line']['xyz']; h=world.body.fixture.projected_height(o['receive_line'])
            t=max(o['near_bounce']['step']+2,o['near_contact']['step']-16)
            if o['near_contact']['step']-t not in range(9,18) or not .976<h<1.164:continue
            risks.append(dict(i=i,id=c['id'],leg=j,tick=t,hit=o['near_contact']['step'],x=x,h=h,
                              history=digest_json([o['far_contact'],o['near_bounce'],o['near_contact']])))
    roster=[]; used=set()
    for x,z in ((-.23,1.08),(.23,1.08),(-.10,1.07),(.10,1.07),(0,1.01),(.0,1.10),(-.30,1.10),(.30,1.10),
                (-.18,1.02),(.18,1.02),(-.05,1.00),(.05,1.00)):
        pool=[r for r in risks if r['id'] not in used]
        item=min(pool,key=lambda r:abs(r['x']-x)+1.1*abs(r['h']-z))
        roster.append(item);used.add(item['id'])
    previous=set()
    for path in (world.PLAN,impulse.PLAN):
        p=_read(path);previous.update((r['i'],r['leg']) for r in p['held'])
    hv=[]
    for i,(c,r) in enumerate(zip(held['cards'],held['rows'],strict=True)):
        if c['id'] in {a['id'] for a in d['cards']}:continue
        for j,o in enumerate(r['placements']['delivered']):
            if not all(o.get(k) for k in ('far_contact','near_bounce','receive_line')) or (i,j) in previous:continue
            h=world.body.fixture.projected_height(o['receive_line']); x=o['receive_line']['xyz'][0]
            end=o['near_contact']['step'] if o.get('near_contact') else o['near_bounce']['step']+20
            eligible=[s for s in r['searches'] if s.get('p') and -1.22<s['p'][1]<-.50 and not s.get('robust',0)
                      and o['near_bounce']['step']<=s['tick']<end-3]
            role=('control' if o['near_landed'] else 'touched' if o.get('near_contact') else 'untouched')
            if not eligible or not .963<h<1.16:continue
            hv.append(dict(i=i,leg=j,id=c['id'],tick=eligible[0]['tick'],scored=bool(o['near_landed']),role=role,
                           checksum=digest_json([o['far_contact'],o['near_bounce']]),x=x,h=h))
    docket=[]; used=set()
    for role,n in (('untouched',4),('touched',4),('control',4)):
        for lane in (-.22,.22,-.08,.08)[:n]:
            pool=[r for r in hv if r['role']==role and r['id'] not in used]
            if not pool:break
            v=min(pool,key=lambda k:abs(k['x']-lane)+(abs(k['h']-1.014) if role=='control' else .18*abs(k['h']-1.055)))
            docket.append(v);used.add(v['id'])
    if len({z['role'] for z in docket})!=3 or len(docket)<8:raise ValueError('Insufficient disjoint live physical held roles')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,dict(schema='tt108-native-contact-first-1',
          sources={str(q):_hash(q) for q in (SOURCE,SEALED,world.body.BUILD,SCHOOL.course.OPTIC,world.PLAN,impulse.PLAN)},
          practice=roster,held=docket,budget=dict(moves=BUDGET_MOVES,aligned_max=BUDGET_MOVES*PER_MOVE,
          jitter_each=2,paired_shuffle='same arc and body state, rotate motor index by half the eight primitive roster'),
          scope='Training-only synthesized ballistic incoming practice arcs. No altered ball initial condition enters held or a benchmark. Use actual signed native motor writes on canted stock geometry. Compare identical arcs and clock budgets paired with their generating stroke or shuffled strokes. Only jitter-qualified legal native outcomes and causal reconstructed camera/encoder observations may supervise.'))
    print('contact-first registration',[(x['id'],x['leg']) for x in roster],[(x['role'],x['id'],x['leg']) for x in docket],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['sources'].items()):raise ValueError('One of the frozen source tapes changed')
    return p


def place(a,initial):
    p,v,w=np.asarray(initial).reshape(3,3)
    a.ball[:]=p; a.velocity[:]=v
    a.data.qpos[a._ball_joint+3:a._ball_joint+7]=[1.,0.,0.,0.]
    a.data.qvel[a._ball_dof+3:a._ball_dof+6]=w
    mujoco.mj_forward(a.model,a.data)


def reverse(p,v,w,steps,dt):
    p=np.array(p,copy=True);v=np.array(v,copy=True);w=np.array(w,copy=True)
    for _ in range(steps):
        p-=v*dt
        v-=dt*(np.array([0.,0.,-9.81])-DRAG*np.linalg.norm(v)*v+LIFT*np.cross(w,v))
        w*=1.+.18*dt
    return np.r_[p,v,w]


def plausible(origin,dt):
    p,v,w=np.array(origin,copy=True).reshape(3,3)
    if not (-1.27<p[1]<-.45 and abs(p[0])<.56 and .815<p[2]<1.23 and -5.0<v[1]<-1.62
            and -1.8<v[2]<3.55 and abs(v[0])<1.36):return False
    gravity=np.array([0.,0.,-9.81])
    for _ in range(round(.47/dt)):
        p-=v*dt
        v-=dt*(gravity-DRAG*np.linalg.norm(v)*v+LIFT*np.cross(w,v))
        w*=1.+.18*dt
        if p[1]>-.29:break
        if p[2]>.78:continue
        return bool(-1.20<p[1]<-.29 and abs(p[0])<.57 and .90<v[2]<3.50)
    return False


def movement(a,r,s,stride,lo,hi):
    ref=a.data.ctrl[a._arm_ids[1][2]].copy(); u=np.array(r['actions'][s['tick']:s['tick']+H])
    base=np.clip(ref+np.cumsum(MP.tail(u,H),axis=0)*stride,lo,hi)-ref
    rng=np.random.default_rng(108808+s['id']*31+s['leg']); g=[base]
    for st,off in ((.88,-.8),(1.12,.8),(.96,1.4),(1.03,-1.2),(1.,.7),(.90,1.8),(1.08,-1.8)):
        shift=np.r_[rng.normal(0.,[.084,.051,.050,.079,.094]),0.]
        m=SCHOOL.warp(base,st,off)+impulse.smooth(CLOCK[:,None]/9.)*shift
        g.append(m)
    return np.clip(ref+np.asarray(g),lo,hi)


def course(a,roll,kin,start,goals,case,traced):
    # Park the practice ball out of contact to measure the attained motion;
    # the same signed command waveform will be tested with real incoming arcs.
    start.restore(a);place(a,np.r_[0.,-.4,4.6,np.zeros(6)])
    roll.trajectories(goals,MP.AIM,.46,traces=traced)
    offered=[]; dr=a.model.opt.timestep; relative=case['hit']-case['tick']
    rng=np.random.default_rng(1088301+case['id']+case['leg']*79)
    for j in range(len(goals)):
        for sampling in range(PER_MOVE):
            tick=int(np.clip(relative+([-4,-2,-1,0,1,2][sampling]),9,H-5))
            q=traced[j,tick,6:11]
            if not np.isfinite(q).all():continue
            p,R=kin.frame(q); n=R[:,2]*(1. if R[1,2]>0 else -1.)
            # Radius, patch azimuth and clock all vary. Half the patches
            # approach inside the face rim instead of centering every ball.
            az=(2.3999632297*(sampling+PER_MOVE*j))%(2*np.pi)
            radius=(.0,.021,.036,.053,.060,.045)[sampling]
            dest=p+.024*n+radius*(np.cos(az)*R[:,0]+np.sin(az)*R[:,1])
            v0=case['arrival']
            v=np.r_[np.clip(v0[0]+rng.uniform(-.23,.23),-.8,.8),
                    np.clip(v0[1]+rng.uniform(-.71,.73),-4.45,-2.0),
                    np.clip(v0[2]-.135*(tick-relative)+rng.uniform(-.51,.58),-1.45,1.8)]
            w=np.array(case['spin'])+rng.normal(0.,[9.,3.,5.])
            init=reverse(dest,v,w,int(round(tick*a.control_dt/dr)),dr)
            if plausible(init,dr):
                offered.append(dict(motor=j,tick=tick,patch=radius,arrival=init.tolist(),offset=az,
                                    crossed=dest.tolist(),incoming=v.tolist(),spin=w.tolist()))
    return offered


def rollout(a,roll,start,ball,goals):
    start.restore(a);place(a,ball)
    # H clocks of active motor reference, followed by a settled reference
    # while the native outgoing ball has time to actually clear and bounce.
    f=np.zeros((len(goals),9));u,y=roll.trajectories(np.array([MP.tail(goal,SCHOOL.T) for goal in goals]),MP.AIM,.46,feedback=f)
    cost,legal=SCHOOL.score(y,f)
    quality=[dict(contact=bool(v[1]>.5),legal=bool(q),quality=float(l),radius_m=float(v[8]))
             for v,q,l in zip(f,legal,cost,strict=True)]
    return u[:,:H],quality


def features(x,q,ref,last):
    return np.r_[world.window(x,q),(ref[:5]-q[:5])/.19,np.asarray(last)[:5]/3.]


def reconstruct(a,cam,rig,clear,start,offered,u,goals):
    start.restore(a);place(a,offered);world.guarded(a,clear)
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,SCHOOL.course.OPTIC)
    after=len(a.events); t0=a.steps; rivals0=a.rival_returns; trace=[]; rates=[]; previous=a.joints.copy()
    for j,u1 in enumerate(np.vstack((u,np.zeros((88,6))))):
        q=a.joints.copy(); ref=a.data.ctrl[a._arm_ids[1][2]].copy()
        x=MP.observed(eye,t0+j,cam.capture() if j%2==0 and j<H else None,q)
        if x is not None and j<17:
            trace.append((j,x.copy(),q,ref,(q-previous)/a.control_dt))
        previous=q
        rates.append(u1.tolist());_,_,done,cap,_=a.exchange(u1,MP.FAR_COMMAND)
        if done or cap or a.rival_returns>rivals0:break
    events=a.events[after:]; contacts=[e for e in events if e['kind']=='contact' and e.get('side')==1]
    earned=any(e['kind']=='legal_return' and e.get('side')==1 for e in events)
    clearance=a.clearance_result()
    receipt=dict(earned=bool(contacts and earned and not clearance['penetration_samples']),clearance=clearance,
                 shown_frames=len(trace),events=events,controls=rates)
    if not receipt['earned']:return receipt,[]
    until=int(round((contacts[0]['time']-(t0*MP.DT))/MP.DT))
    labels=[]
    for j,x,q,ref,qd in trace:
        if not (5<=until-j<=20 and x[4]<-1.0 and -1.26<x[1]<-.55):continue
        labels.append(dict(k=features(x,q,ref,qd).tolist(),x=x.tolist(),ref=ref.tolist(),
                           moves=(MP.tail(goals[j:],H)-ref).tolist(),clock=until-j))
    return receipt,labels


def practice(n):
    p=checked(); d=_read(SOURCE); m,ready=world.registration()
    result=dict(protocol=_hash(PLAN),rows=[],complete=False)
    if PRACTICE.exists():
        result=_read(PRACTICE)
        if result['protocol']!=_hash(PLAN):raise ValueError('Paired training source changed')
    with SCHOOL.enabled(),world.body.installed(m['v'],m['mount']),MP.centered(ready):
        a=MP.arena(); cam,rig,stride,lo,hi=MP.resources(a); cad=MP.arena(detail='cad'); kin=world.transport.FullPose(a)
        roll=Rollout(a,1); clear=world.qualify.GripClearance(cad.model,stock=True)
        try:
            for s in p['practice'][len(result['rows']):n]:
                c,r=d['cards'][s['i']],d['rows'][s['i']]; incoming=r['placements']['delivered'][s['leg']]
                if s['history']!=digest_json([incoming[k] for k in ('far_contact','near_bounce','near_contact')]):
                    raise ValueError('Naturally attained training state changed')
                # Prefix records body from its authentic camera-controlled play.
                prefix(a,c,r,s['tick'],cam,a._arm_ids[1][2],window=0); start=State(a)
                if not a._received_bounce:raise ValueError('Training state must already have received a legal ball')
                q_in=incoming['near_contact']['incoming']; q_spin=incoming['near_contact']['spin']
                goals=movement(a,r,s,stride,lo,hi); sampled=np.full((BUDGET_MOVES,H,17),np.nan)
                roots=course(a,roll,kin,start,goals,dict(s,arrival=q_in,spin=q_spin),sampled)
                modes=('aligned','shuffled'); learned={}; paired={k:([],[]) for k in modes}
                for k,root in enumerate(roots):
                    j=root['motor']; ids=[j,(j+BUDGET_MOVES//2)%BUDGET_MOVES]
                    init=np.asarray(root['arrival']);u,tests=rollout(a,roll,start,init,goals[ids])
                    if k==0:
                        for i,j0 in enumerate(ids):
                            separate,check=rollout(a,roll,start,init,goals[j0:j0+1])
                            if not np.array_equal(separate[0],u[i]) or check[0]!=tests[i]:
                                raise ValueError('Batching changed an isolated native paired rollout')
                    votes=[]
                    for sign in (-1.,1.):
                        shadow=init+sign*np.array([.0021,-.0015,.0027,.022,.047,.062,7.,-2.,.0])
                        _,vote=rollout(a,roll,start,shadow,goals[ids]);votes.append(vote)
                    for i,(mode,j,test) in enumerate(zip(modes,ids,tests,strict=True)):
                        hits,issued=paired[mode];test['votes']=[v[i]['legal'] for v in votes]
                        accepted=test['legal'] and all(test['votes'])
                        if accepted:issued.append((test['quality'],len(hits),u[i],j,init))
                        hits.append(dict(**test,actual_motor=j,trained=bool(accepted)))
                for mode,(hits,issued) in paired.items():
                    visible=[]; native=[]
                    for _,k,u,j,init in sorted(issued,key=lambda x:x[0])[:4]:
                        e,labels=reconstruct(a,cam,rig,clear,start,init,u,goals[j]);e['root']=k;native.append(e)
                        visible.extend(labels)
                    counts=Counter(k for z in hits for k in ('contact','legal','trained') if z[k])
                    learned[mode]=dict(counts=dict(counts),checked=len(hits),possible=hits,native=native,observable=visible)
                result['rows'].append(dict(case=s,roots=roots,arms=learned));result['complete']=len(result['rows'])==len(p['practice'])
                _write(PRACTICE,result)
                print('contact first',s['id'],len(roots),[(k,v['counts'],sum(x['earned'] for x in v['native']),len(v['observable']))
                      for k,v in learned.items()],flush=True)
        finally:cam.close();cad.close();a.close()


def fit():
    p=_read(PRACTICE)
    if p['protocol']!=_hash(PLAN) or not p['complete']:raise ValueError('Finish the identical practice docket first')
    rows={}
    for mode in ('aligned','shuffled'):
        labels=[dict(z,release=r['case']['id']) for r in p['rows'] for z in r['arms'][mode]['observable']]
        for k in ('k','x','ref','moves','clock','release'):
            rows[f'{mode}_{k}']=np.asarray([z[k] for z in labels])
        print('contact-first library',mode,len(labels),len({v['release'] for v in labels}),flush=True)
    np.savez_compressed(MODEL,practice=_hash(PRACTICE),protocol=_hash(PLAN),**rows)


class Inverse:
    def __init__(self,mode):
        with np.load(MODEL) as d:
            if str(d['practice'])!=_hash(PRACTICE) or str(d['protocol'])!=_hash(PLAN):
                raise ValueError('Changed earned visual imitation evidence')
            self.mem={k:d[f'{mode}_{k}'].copy() for k in ('k','x','ref','moves','clock','release')}
        self.index=cKDTree(self.mem['k']) if len(self.mem['release']) else None
        self.layout={'ids':self.mem['release']}

    def proposals(self,x,q,ref,qd):
        if self.index is None:return [],[]
        f=features(x,q,ref,qd); z=self.mem
        dist,idx=self.index.query(f,min(len(z['k']),50))
        used=set(); paths=[]; evidence=[]
        for d,i in zip(np.atleast_1d(dist),np.atleast_1d(idx),strict=True):
            label=int(z['release'][i]); prior=z['x'][i]
            if d>4.0:break
            if label in used or abs(prior[0]-x[0])>.17 or abs(world.horizon_height(x)-world.horizon_height(prior))>.095:continue
            donor_clock=float(z['clock'][i])*MP.DT
            depth=np.clip(prior[1]+.98*prior[4]*donor_clock,-1.70,-1.30)
            eta=np.clip((depth-x[1])/(.98*min(x[4],-1.12)),.044,.43)
            scale=np.clip(donor_clock/eta,.70,1.34)
            v=SCHOOL.warp(z['moves'][i],scale,0.)
            w=impulse.smooth(CLOCK/max(4.,eta/MP.DT*.72))
            for amplitude in (.54,1.):
                paths.append(v+w[:,None]*amplitude*np.clip(z['ref'][i]-ref,-.41,.41))
                evidence.append(dict(release=label,distance=float(d),absolute=amplitude))
            used.add(label)
            if len(used)==4:break
        return paths,evidence


def held(n):
    p=checked(); d=_read(SEALED); m,ready=world.registration()
    out=dict(protocol=_hash(PLAN),learner=_hash(MODEL),rows=[],complete=False)
    if HELD.exists():
        previous=_read(HELD)
        if any(previous[k]!=v for k,v in out.items() if k not in ('rows','complete')):
            raise ValueError('Changed optical inverse assessment')
        out=previous
    with SCHOOL.enabled(),world.body.installed(m['v'],m['mount']),MP.centered(ready):
        a=MP.arena(); cam,rig,*_=MP.resources(a); cad=MP.arena(detail='cad')
        clear=world.qualify.GripClearance(cad.model,stock=True); models={k:Inverse(k) for k in ('aligned','shuffled')}
        teacher=Rollout(a,1)
        forbidden={r['id'] for r in p['held']}
        if any(set(v.mem['release'])&forbidden for v in models.values()):raise ValueError('Blind release in the teachers')
        try:
            for s in p['held'][len(out['rows']):n]:
                c,r=d['cards'][s['i']],d['rows'][s['i']];t=s['tick']; offer=r['placements']['delivered'][s['leg']]
                if s['id']!=c['id'] or s['checksum']!=digest_json([offer['far_contact'],offer['near_bounce']]):
                    raise ValueError('Changed actual offered ball or episode')
                eye,x,q,ref,_,_,hist=SCHOOL.observed_prefix(a,cam,rig,c,r,t,a._arm_ids[1][2]); point=State(a)
                orig=SCHOOL.physical(a,point,c,r,s,r['actions'][t:],clear)
                mark=orig['stock_prefix_events']
                if digest_json(orig['events'])!=digest_json(r['events'][mark:mark+len(orig['events'])]):
                    raise ValueError('Different physical control prefix')
                arms={}; clinic=world.OpticalClinic(body=True)
                try:
                    admitted=x is not None and x[4]<-1. and -1.25<x[1]<-.50
                    qd=(q-hist[-1][2])/a.control_dt
                    if admitted:world.optical.warm_clinic(clinic,rig,a.control_dt,hist,eye,t,q,ref)
                    for mode,inv in models.items():
                        pick=None; log=None; tests=[]; trial=orig; exact={}
                        if admitted:
                            paths,meta=inv.proposals(x,q,ref,qd)
                            pick,log=world.optical.choose(clinic,paths,meta,ref)
                            if paths and pick is None and clinic.sync():
                                u,_,f,v,_=SCHOOL.native(clinic.predict,np.asarray(paths),ref)
                                tests=[(u[j,:H],bool(f[j,1]>.5),meta[j]) for j in np.argsort(v)[:2]]
                            if paths:
                                # Separate scorer diagnostic only. It can see
                                # the real current state but cannot add a new
                                # path or change the issued optical action.
                                point.restore(a)
                                rates,_,f,loss,legal=SCHOOL.native(teacher,np.asarray(paths),ref)
                                order=np.flatnonzero(legal)
                                verified=[]
                                for j in order[np.argsort(loss[order])[:2]]:
                                    zz=SCHOOL.physical(a,point,c,r,s,np.vstack([rates[j,:H],np.zeros((138-H,6))]),clear)
                                    if zz.get('unmatched'):raise ValueError('Post-hoc native diagnostic altered the real offer')
                                    verified.append(dict(teach=meta[j],physical=zz))
                                exact=dict(contact=int(np.sum(f[:,1]>.5)),legal=int(legal.sum()),verified=verified)
                        diagnostics=[]
                        for u,hit,annotation in tests if pick is None else [(pick,True,log)]:
                            branch=SCHOOL.physical(a,point,c,r,s,np.vstack([u,np.zeros((138-H,6))]),clear)
                            if branch.get('unmatched'):raise ValueError('Learned proposal changed the real incoming offer')
                            if pick is None:diagnostics.append(dict(modeled_contact=hit,teacher=annotation,physical=branch))
                            else:trial=branch
                        arms[mode]=dict(decision=log,issued=pick is not None,physical=trial,
                                        diagnostics=diagnostics,private_state_diagnostic=exact)
                finally:clinic.twin.close()
                out['rows'].append(dict(case=s,original=orig,arms=arms));out['complete']=len(out['rows'])==len(p['held'])
                _write(HELD,out)
                print('contact-first held',s['role'],s['id'],orig['landed'],
                      [(k,v['issued'],v['physical']['landed'],v['physical']['answered']) for k,v in arms.items()],flush=True)
        finally:cam.close();a.close();cad.close()


class ContactPolicy(world.WorldPlayer):
    def search(self,tick,x,q,reference,base):
        world.play.Registered.search(self,tick,x,q,reference,base)
        if not self.notes or self.notes[-1]['tick']!=tick or self.notes[-1].get('robust',0)>0:return
        if x is None or not (x[4]<-1. and -1.25<x[1]<-.50) or self.engine.rate is None:return
        paths,metadata=self.wave.proposals(x,q,reference,self.engine.rate)
        choice,evidence=world.optical.choose(self.engine,paths,metadata,reference)
        self.wave_log.append(dict(tick=tick,height=world.horizon_height(x),issued=choice is not None,**evidence))
        if choice is not None:
            self.wave_path=np.clip(reference+np.cumsum(choice,axis=0)*self.wave_stride,self.wave_low,self.wave_high)
            self.wave_tick=tick
            self.best=self.wave_path;self.tick=tick;self.lease=H


def games(mode,feeds):
    p=checked(); h=_read(HELD); fresh=_read(world.GAME_PLAN)
    if h['protocol']!=_hash(PLAN) or h['learner']!=_hash(MODEL) or not h['complete']:
        raise ValueError('The real held assay must finish unchanged first')
    if {r['id'] for r in p['held']+p['practice']}&{c['id'] for c in fresh['cards']}:
        raise ValueError('A whole-point release overlaps a motor example or matched case')
    root=ROOT/mode;root.mkdir(exist_ok=True,parents=True)
    world.games('transport',feeds,root=root,qualification=HELD,actor_class=ContactPolicy,
                archive_class=lambda _:Inverse(mode),weights_path=MODEL)
    world.paired(root)


def summary():
    p=checked(); d=_read(PRACTICE)
    if not d['complete'] or d['protocol']!=_hash(PLAN):raise ValueError('Complete the registered practice')
    assess=_read(HELD)
    if not assess['complete'] or assess['protocol']!=_hash(PLAN) or assess['learner']!=_hash(MODEL):
        raise ValueError('Complete the unchanged real held assay')
    arm_names=('aligned','shuffled'); report={}; matched=[]
    for mode in arm_names:
        practice=[r['arms'][mode] for r in d['rows']]
        matched_teacher=[r['arms'][mode] for r in assess['rows']]
        native=[e for r in practice for e in r['native']]
        counter=Counter()
        for r in practice:counter.update(r['counts'])
        counter.update(paired_arcs=sum(r['checked'] for r in practice),
                       native_training_rollouts=3*sum(r['checked'] for r in practice),
                       camera_clock_labels=sum(len(r['observable']) for r in practice),
                       native_training_tapes=len(native),native_earned_training_tapes=sum(r['earned'] for r in native),
                       native_training_clearance_samples=sum(r['clearance']['samples'] for r in native),
                       native_training_penetrations=sum(r['clearance']['penetration_samples'] for r in native))
        public=dict(issued=sum(r['issued'] for r in matched_teacher),landed=sum(r['physical']['landed'] for r in matched_teacher),
                    answered=sum(r['physical']['answered'] for r in matched_teacher),
                    gains=sum(not ir['original']['landed'] and r['physical']['landed'] and r['physical']['answered']
                              and not r['physical']['clearance']['penetration_samples']
                              for ir,r in zip(assess['rows'],matched_teacher,strict=True)),
                    losses=sum(ir['original']['landed'] and not r['physical']['landed']
                               for ir,r in zip(assess['rows'],matched_teacher,strict=True)))
        oracle=[r['private_state_diagnostic'] for r in matched_teacher if r['private_state_diagnostic']]
        public['private_state_candidate_counts']=dict(contact=sum(r['contact'] for r in oracle),
              legal=sum(r['legal'] for r in oracle),native_answered=sum(
                  t['physical']['landed'] and t['physical']['answered'] and not t['physical']['clearance']['penetration_samples']
                  for r in oracle for t in r['verified']))
        report[mode]=dict(training=dict(counter),public=public)
    for row in assess['rows']:
        v=row['case']; matched.append(dict(id=v['id'],leg=v['leg'],role=v['role'],original=row['original']['landed'],
            **{m:dict(issued=row['arms'][m]['issued'],landed=row['arms'][m]['physical']['landed'],
                      answered=row['arms'][m]['physical']['answered'],private_legal=row['arms'][m]['private_state_diagnostic'].get('legal',0))
               for m in arm_names}))
    gains=lambda a:report[a]['public']['gains']
    result=dict(protocol=_hash(PLAN),practice=_hash(PRACTICE),model=_hash(MODEL),held=_hash(HELD),groups=report,matched=matched,
                practice_is_not_benchmark=True,eligible_for_whole=bool(gains('aligned')>0 and not report['aligned']['public']['losses']))
    _write(ROOT/'summary.json',result);print(result,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('plan','practice','fit','held','aligned','shuffled','summary'))
    a.add_argument('--n',type=int,default=LIMIT);a.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    z=a.parse_args()
    if z.mode in ('aligned','shuffled'):games(z.mode,z.feeds)
    else:{'plan':freeze,'practice':lambda:practice(z.n),'fit':fit,'held':lambda:held(z.n),'summary':summary}[z.mode]()
