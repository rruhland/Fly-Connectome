"""A search-free single-command local interpolator learned from actual paid public motions."""
from argparse import ArgumentParser
from collections import Counter, deque
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import (tt302_original_stereo_replay as capture, tt340_middle_low_practice as recent,
               tt381_joint_height_opponent as law, tt381_play as benchmark)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt356_surprise_report import first_diff

G,MP=law.G,law.G.MP
BANK_CLASS=MP.Fragments
ROOT=Path('artifacts/tt386_direct_rehearsal')
POLICY=ROOT/'policy.npz'
PLAN=ROOT/'protocol.json'
DT=1./60.
K=36
RIDGE=.085
STRIDE=.08666666666666667
LANES=slice(0,5)
SENSE_SCALE=np.array([.16,.16,.115,.90,1.2,1.65])
AXIS_SCALE=np.array([.9,.85,.9,.8,.8])


def public_feature(x,q,ref,qprev,qprev2,last):
    """Camera ball fit, two true backward encoder differences, and own actual issued state."""
    x=np.asarray(x); q=np.asarray(q)[LANES];ref=np.asarray(ref)[LANES]
    recent=np.asarray(qprev)[LANES]; older=np.asarray(qprev2)[LANES]
    v=(q-recent)/DT;history=(recent-older)/DT
    # Lateral phase extrapolation from the current optical packet only.
    t=np.clip((-1.48-x[1])/min(x[4],-.9),0.,.6); phase=np.clip((-.58-x[1])/.90,0.,1.)
    v_lane=np.array([.55,.65,.73,.80,.53])
    return np.r_[x/SENSE_SCALE, (x[0]+t*x[3])/.27, (phase*.4+.39)*q/AXIS_SCALE,
                 (phase*.55+.40)*(ref-q)/.23, (phase*.40+.32)*v/(3.1*v_lane),
                 (v-history)*.16/2.6, np.asarray(last)[LANES]*.30]


class Direct:
    """One current-state interpolation. No plan, scored options, plant calls or retained action tape."""
    def __init__(self,path=POLICY):
        self.policy_hash=_hash(path)
        with np.load(path) as values:
            self.home=values['home']; X,Y,S,U=(values[k] for k in ('features','labels','phase','groups'))
            self.branches={};self.calls=Counter()
            for sig in (-1,1):
                include=S==sig;x,y,g=X[include],Y[include],U[include]
                if len(x)<K or len(np.unique(g))<6:raise ValueError('Insufficient distinct earned source experience')
                self.branches[sig]=cKDTree(x),x,y,g
        self.begin()

    def begin(self):
        self.prev=self.older=None;self.last=np.zeros(6);self.near=False;self.lost=0
        self.dist=[];self.calls.clear()

    def predict(self,features,phase,reference,stride):
        index,x,y,g=self.branches[phase];distance,ii=index.query(features,k=K)
        spread=max(float(distance[9]),.34);w=np.exp(-.5*(distance/spread)**2)
        _, inv,counts=np.unique(g[ii],return_inverse=True,return_counts=True)
        w/=np.sqrt(counts[inv])
        # Reduce destructive averaging of opposite learned motions, continuously.
        # This operates on observed *commands* before the single output, not native trials.
        first=y[ii[0]];delta=y[ii,:5]-first[:5];phase_d=(y[ii,5:]-first[5:])/.18
        w*=np.exp(-.19*np.sum(delta**2,axis=1)-.28*np.sum(phase_d**2,axis=1));w/=w.sum()
        v=x[ii]-features;mean=w@v; mean_y=w@y[ii]; center=v-mean
        cov=center.T@(w[:,None]*center)+RIDGE*np.eye(v.shape[1])
        W=np.linalg.solve(cov,center.T@(w[:,None]*(y[ii]-mean_y)))
        estimate=mean_y-np.clip(mean@W,-np.r_[np.full(5,.25),np.full(5,.075)],np.r_[np.full(5,.25),np.full(5,.075)])
        # The second label is a denoised local target, not a queued action.
        # At each tick the calculation starts from scratch with newly measured motion.
        u=.54*estimate[:5]+.46*(estimate[5:]-reference[LANES])/(2.*stride[LANES])
        self.dist.append(float(distance[0]));return np.clip(u,-.8,.8)

    def command(self,x,q,ref,stride,lower,upper):
        if self.prev is None:self.prev=q.copy();self.older=q.copy()
        result=np.clip((self.home-ref)/stride,-.8,.8); key=None; sig=0
        if x is not None:
            self.lost=0
            if x[4]<-.9 and x[1]<-.65:self.near=True
            if x[4]>.9 and x[1]>.42:self.near=False
            if -1.79<x[1]<.26 and (x[4]<-.9 or self.near and x[4]>.9):
                sig=-1 if x[4]<0 else 1;key=public_feature(x,q,ref,self.prev,self.older,self.last)
                result[LANES]=self.predict(key,sig,ref,stride);self.calls['inbound' if sig==-1 else 'after_observed_departure']+=1
        else:
            self.lost+=1
            if self.lost<=3 and self.near:
                # Proprioceptive short tracking-error damping on a lost image, not a replay queue.
                result[LANES]=np.clip(.25*(q-ref)[LANES]/stride[LANES],-.32,.32)
            if self.lost>9:self.near=False
        self.older,self.prev=self.prev,q.copy()
        self.last=np.clip((np.clip(ref+result*stride,lower,upper)-ref)/stride,-.8,.8)
        return self.last.copy(),key,sig


def corpus():
    files={}; deck=law.seal()['full_active']; prohibited={c['id'] for c in deck['assessment']}
    source_by={name:_read(p) for name,p in capture.SOURCES.items() if name in ('tt287-live','tt291-live')}
    donor=[];ref_states=[]
    for item in _read(capture.PLAN)['roster']:
        source=item['source']; i=item['id']
        if source not in source_by:continue
        d=source_by[source];path=capture.ROOT/(capture.key(item)+'.json.gz');r=d['rows'][item['i']];p=_read(path)
        if i!=r['shot']['id'] or not p['same_events_placements_score'] or p['actions_sha256']!=digest_json(r['actions']):
            raise ValueError('Original physical re-observation and recorded motor commands differ')
        if any(each[0]!=j or q[0]!=j for j,(each,q) in enumerate(zip(p['public_estimate'],p['encoder_blade'],strict=True))):raise ValueError('Reissue camera and encoder clocks differ')
        if p['search_p_max_abs_error_m']>1e-8 or p['unavailable_search_outputs']:
            continue
        if i in prohibited:raise ValueError('Assessment overlaps imitation training')
        files[path]=_hash(path);files[capture.SOURCES[source]]=_hash(capture.SOURCES[source]);u=np.asarray(r['actions']);home=np.asarray(d['ready']);
        donor.append((i,r,home,[z[1] for z in p['public_estimate']],np.asarray([q[1:7] for q in p['encoder_blade']]),u,None))
    for role in ('ordinary-live','mixed-live'):
        path=recent.tape(role);d=_read(path);files[path]=_hash(path);home=np.asarray(d['ready'])
        for r in d['rows']:
            path=Path(r['tt340_public']['path']);p=_read(path);u=np.asarray(r['actions']);i=r['shot']['id']
            if i in prohibited or _hash(path)!=r['tt340_public']['sha256'] or p['physical_command_sha256']!=digest_json(r['actions']):
                raise ValueError('Live archived public data overlapped assessment or the issuing body')
            files[path]=_hash(path); values=p['controls']; ready=np.array([z[4] for z in values]);ref_states.append(ready)
            donor.append((i,r,home,[z[1] for z in values],np.asarray([z[2] for z in values]),u,ready))
    all_ref=np.concatenate(ref_states);lo=all_ref.min(0);hi=all_ref.max(0);home=donor[-1][2]; rows=[];payments=set()
    for stream,(i,r,ready,xs,qs,us,r0) in enumerate(donor):
        if not np.array_equal(home,ready) or not len(xs)==len(qs)==len(us):raise ValueError('Different mounted arm or clock')
        # Recover only the actor's own issued reference. Limits inferred from
        # full installed rail examples; validated against the synchronized source rows.
        init=np.broadcast_to(home,(len(us)+1,6)).copy()
        for t,u in enumerate(us):init[t+1]=np.clip(init[t]+u*STRIDE,lo,hi)
        if r0 is not None:
            if not np.allclose(init[:-1,:5],r0[:,:5],rtol=0,atol=5e-6):raise ValueError('Exact source reference/rate archive did not reconcile')
            init[:-1]=r0
        score=np.array([z['landing'] for z in r['score']['shots'] if z['side']==1]);near=False;last=0
        for t,x in enumerate(xs):
            if x is None:
                if t-last>9:near=False
                continue
            last=t
            if x[4]<-.9 and x[1]<-.65:near=True
            if x[4]>.9 and x[1]>.42:near=False
            if not (2<=t<len(us)-1 and -1.79<x[1]<.26 and (x[4]<-.9 or near and x[4]>.9)):continue
            # The next official own legal landing labels a completed receive
            # *only in the teaching archive*. No contact or private state.
            td=t*DT;ar=int(np.searchsorted(score,td));phase=-1 if x[4]<0 else 1
            delay=score[ar]-td if ar<len(score) else float('inf')
            back=td-score[ar-1] if ar else float('inf')
            paid=(delay<=1.50) if phase==-1 else (delay<=1.35 or back<=.22)
            if not paid:continue
            payments.add((stream,ar))
            key=public_feature(x,qs[t],init[t],qs[t-1],qs[t-2],us[t-1]);label=np.r_[us[t,LANES],init[t+2,LANES]]
            rows.append((key,label,i,phase))
    if len({a[2] for a in rows})<24:raise ValueError('Not enough independent physical demonstrations')
    return files,rows,home,dict(streams=len(donor),separate_releases=len({a[2] for a in rows}),
                                     paid_interval_labels=len(payments),input_rows=len(rows),
                                     branch_rows=dict(Counter(str(a[3]) for a in rows)))


def fit():
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():return checked()
    names,rows,home,counts=corpus(); X,Y,groups,phase=map(np.asarray,zip(*rows,strict=True));
    np.savez_compressed(POLICY,features=X,labels=Y,groups=groups,phase=phase,home=home)
    references=[Path(__file__),law.PLAN,law.ROOT/'active-plan.json',law.SOURCE,G.weights(law.SOURCE),G.COURSE.OPTIC,capture.PLAN,recent.PLAN]
    p=dict(schema='tt386-search-free-single-joint-delta',pins={**{str(z):v for z,v in names.items()},**{str(z):_hash(z) for z in references}},
           fixed_policy=_hash(POLICY),training=counts,role='offline public behavior distillation from original issued stock planner commands',
           holdout=[c['id'] for c in law.seal()['full_active']['assessment']],
           flow='One public stereo-fit/encoder/own issued-reference read, one local linear state-action regression for signed next '
                'delta, no near-side trajectory queue, search, optimizer, simulated candidate or fallback planner. '
                'Activity is inferred only from visual motion; quiet or briefly lost states home/damp. No case/height/sector input. '
                'During fit, only public legal scoring and scored source motor actions label the archive. Teacher lookahead is '
                'used only to obtain old offline actions. The near student itself remains frozen for all 8 unfiltered mixed TT381 '
                'points (paired exact original measured releases, powered law and seeds). No post-outcome tuning. Assess ordinary '
                'only if mixed median and count at least five are no worse than stock with a clear score gain.')
    _write(PLAN,p);print('TT386 trained',counts,p['fixed_policy'],flush=True);return p


def checked():
    p=_read(PLAN)
    if p['fixed_policy']!=_hash(POLICY) or any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Frozen known behavior/assessment inputs changed')
    return p


class Checkpoint:
    """Store the common bank receipt for harness compatibility; create no near planning engine."""
    def __init__(self,*a,**kw):
        self.priors=BANK_CLASS.__new__(BANK_CLASS);self.priors.online=deque(maxlen=768);self.serial=0
    def close(self):pass
    def search(self,*a,**kw):raise RuntimeError('Search-free learner attempted to plan')
    trial=search


def play(reader,observer=None):
    def direct(a,renderer,rig,stride,lower,upper,ready,card,shot,raw,model,optical,mode,cap,progress=0):
        if mode!='frozen' or abs(a.control_dt-DT)>1e-8 or not np.allclose(stride[:5],STRIDE,rtol=0,atol=1e-12):
            raise ValueError('Direct benchmark expects original installed body and frozen practice model')
        a.launch(shot,card=card);a.partner.reset(seed=card['seed']); eye=MP.Vision(rig,a.control_dt,raw=True)
        if optical:eye.eye=MP.LearnedOptics(eye.eye,optical)
        before=model.priors.digest();model.serial+=1;ref=np.array(ready);reader.begin()
        actions=[];sensor=[];latency=[];cpu=[];starting=process_time()
        for t in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(eye,t,renderer.capture() if t%2==0 else None,q)
            wall=perf_counter();c=process_time();u,key,sig=reader.command(x,q,ref,stride,lower,upper)
            if key is not None:latency.append(perf_counter()-wall);cpu.append(process_time()-c)
            actions.append(u.tolist());sensor.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist(),sig])
            if observer is not None:observer(t,eye.eye,x,q,ref,u,key,sig)
            *_,done,capped,infos=a.exchange(u,MP.FAR_COMMAND)
            ref=np.clip(ref+u*stride,lower,upper)
            if done or capped or a.legal_returns+a.rival_returns-1>=cap:break
        p=lambda a:[float(x) for x in np.quantile(a,[.50,.95,1.])] if a else None
        metered=dict(policy_sha256=reader.policy_hash,controls=len(actions),readouts=dict(reader.calls),candidate_rollouts=0,
                     decisions_after_camera_wall_s=p(latency),decisions_after_camera_cpu_s=p(cpu),nearest_distances=p(reader.dist),
                     sensor=sensor,camera_digest=digest_json(sensor),runtime_training_only_observer=observer is not None)
        return dict(shot=shot,opponent_seed=card['seed'],actions=actions,events=a.events,
                    score=MP.audit(a.events,opening_side=1),placements=a.point_placements(),motor_audit=a.motor_audit(),
                    runtime_cpu_s=process_time()-starting,field_ticks=sum(reader.calls.values()),planner={},searches=[],
                    memory=dict(before=before,after=model.priors.digest()),tt386=metered)
    return direct


def run(opponent):
    pin=checked();reader=Direct();source=law.ROOT/(opponent+'.json.gz');dest=ROOT/(opponent+'.json.gz')
    if opponent=='ordinary':
        final=_read(ROOT/'mixed-results.json')
        if not final['advance']:raise ValueError('No advancement on the fully played preassigned mixed benchmark')
    if dest.exists() and any(r['tt386']['policy_sha256']!=reader.policy_hash for r in _read(dest)['rows']):raise ValueError('Cannot resume a different direct learner')
    with (patch.object(MP,'DeepField',lambda *a,**k:None),patch.object(G,'ContinuePlayer',Checkpoint),
          patch.object(MP,'play',play(reader))):
        candidate=benchmark.play(law.SOURCE,dest,opponent)
    a,b=map(_read,(source,dest));old=_read(law.ROOT/'results.json')['full_active'][opponent]
    if a['cards']!=b['cards'] or len(a['rows'])!=len(b['rows']):raise ValueError('Missing paired full points')
    pairs=[]
    for c,d in zip(a['rows'],b['rows'],strict=True):
        q=d['tt386']; left={r['leg']:r['tt381'] for r in c['tt278']};right={r['leg']:r['tt381'] for r in d['tt278']};
        exact=[j for j in left if j in right and left[j]['actual_arrival_sha256']==right[j]['actual_arrival_sha256']]
        u={r['leg']:r for r in c['placements']['delivered']};v={r['leg']:r for r in d['placements']['delivered']}
        if q['candidate_rollouts'] or q['runtime_training_only_observer'] or d['planner'] or d['searches']:
            raise ValueError('Planner or training observer leaked into direct frozen deployment')
        pairs.append(dict(id=d['shot']['id'],delta=d['score']['learner']-c['score']['learner'],first_control_change=first_diff(c,d),
                          exact_native_receipts=[dict(leg=j,paid=[u[j]['near_landed'],v[j]['near_landed']],
                                       touched=[u[j]['near_contact'] is not None,v[j]['near_contact'] is not None]) for j in exact],
                          **{k:q[k] for k in ('controls','readouts','candidate_rollouts','decisions_after_camera_cpu_s','decisions_after_camera_wall_s')}))
    delta=[x['delta'] for x in pairs];advance=(candidate['median']>=old['median'] and candidate['at_least_five']>=old['at_least_five']
             and sum(delta)>0 and np.sum(np.array(delta)>0)>np.sum(np.array(delta)<0))
    report=dict(protocol=_hash(PLAN),training=pin['training'],paired=pairs,stock=old,learner=candidate,advance=bool(advance))
    _write(ROOT/(opponent+'-results.json'),report);print('TT386',opponent,'delta',delta,'advance',advance,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('fit','mixed','ordinary'));s=p.parse_args().stage
    fit() if s=='fit' else run(s)
