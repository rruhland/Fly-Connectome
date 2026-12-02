"""Blind causal actuator-timing adaptation for the one-action direct joint pupil."""
from argparse import ArgumentParser
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt386_direct_rehearsal as pupil, tt388_direct_transfer as study, tt389_actuator_delay as plant
from .tt19_view_full_game import digest_json
from .tt29_vision import VERTICAL, flight_terms
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt390_adaptive_direct')
PLAN=ROOT/'protocol.json'
FITTED=ROOT/'nominal-response.json'
RESULT=ROOT/'results.json'
NOMINAL=pupil.ROOT/'mixed.json.gz'
G,MP=study.law.G,study.law.G.MP
HYPOTHESES=tuple(range(5))
RIDGE=.065
MIN_UPDATE=16
FORGET=.987
ADVANTAGE=.83
RUNNERUP_MARGIN=.925
DT=pupil.DT


def polynomial(q,v,previous,reference,command):
    """One no-model public-state transition vector, in per-control units."""
    q=np.asarray(q)[..., :5]; v=np.asarray(v)[..., :5]; previous=np.asarray(previous)[..., :5]
    r=np.asarray(reference)[..., :5]-q; u=np.asarray(command)[..., :5]
    return np.concatenate((np.ones((*q.shape[:-1],1)),q/1.5,v/.045,previous/.045,r/.18,u/.60,
                           q*r/.27, v*abs(v)/.003, r*abs(r)/.07),axis=-1)


def fit_nominal():
    d=_read(NOMINAL); source=[]
    fresh=study.assign()['decks']; reserved={c['id'] for z in fresh.values() for c in z['assessment']}
    for i,row in zip(d['cards'],d['rows'],strict=True):
        bank=row['tt386']; sensor=bank['sensor']; us=np.asarray(row['actions']);
        if i['id'] in reserved or bank['policy_sha256']!=_hash(pupil.POLICY) or bank['candidate_rollouts'] or bank['runtime_training_only_observer']:
            raise ValueError('Different direct body, near teacher, or TT388 enrollment in calibration')
        q=np.asarray([x[2] for x in sensor]); r=np.asarray([x[3] for x in sensor]); v=np.diff(q,axis=0)
        if len(q)<5:continue
        at=np.arange(2,len(q)-1); moving=(np.max(abs(v[at-1,:5]),axis=1)>.003)|np.any(abs(us[at,:5])>.065,axis=1)
        at=at[moving]
        if len(at)<8:continue
        x=polynomial(q[at],v[at-1],v[at-2],r[at],us[at]); y=v[at,:5]
        source.append((i['id'],x,y))
    def regression(rows):
        a=sum(x.T@x/len(x) for _,x,y in rows); b=sum(x.T@y/len(x) for _,x,y in rows)
        return np.linalg.solve(a+RIDGE*np.eye(a.shape[0]),b)
    accuracy=[]; errors=[]
    for i,x,y in source:
        other=regression([z for z in source if z[0]!=i]); d=x@other-y; errors.append(d*d)
        accuracy.append(dict(id=i,moving_transitions=len(x),joint_step_rmse_rad=float(np.sqrt(np.mean(d*d)))))
    if len(source)<6:raise ValueError('Insufficient distinct nominal direct executions')
    scale=np.maximum(.007,np.sqrt(np.mean([z.mean(0) for z in errors],axis=0))).tolist()
    out=dict(nominal_release_holdout=accuracy,response_weights=regression(source).tolist(),one_tick_error_scale_rad=scale,
             total_moving=sum(len(x) for _,x,y in source),nominal_public_tape_sha256=_hash(NOMINAL))
    _write(FITTED,out)
    return out


def seal():
    pupil.checked(); deck=study.assign()['decks']; src=(Path(__file__),NOMINAL,pupil.POLICY,pupil.PLAN,Path(pupil.__file__),
         Path(plant.__file__),Path(study.__file__),study.PLAN,study.law.PLAN,study.law.SOURCE,G.weights(study.law.SOURCE),G.COURSE.OPTIC)
    pins={str(x):_hash(x) for x in src}
    if PLAN.exists():
        p=_read(PLAN)
        if p['pins']!=pins or p['nominal_public_response_sha256']!=_hash(FITTED):raise ValueError('Fixed adaptive study inputs changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True); fit_nominal()
    p=dict(schema='tt390-public-transport-timing-online-then-frozen',pins=pins,
           nominal_public_response_sha256=_hash(FITTED),
           practice=[c['id'] for c in deck['practice']['assessment']],held=[c['id'] for c in deck['held']['assessment']])
    p['endpoint']='All eight unfiltered TT388 full practice points per physical condition with timing evidence carried '
    p['endpoint']+='across points. Freeze exact fitted adaptor at the end of practice. Complete all eight TT388 held points '
    p['endpoint']+='under each condition against their same TT389 frozen pupil, exact card and powered law. Every no-delivery, '
    p['endpoint']+='touch, fault and complete score counts. Do not use held evidence to choose or update calibration.'
    p.update(actor='No dynamics calls, planning, native ball labels, reward assumptions or intervention flags in reader. '
                   'Fit one nominal short arm-response ridge from original direct own encoders and issued commands only, '
                   'then infer unknown timing on practice from realized next encoder increments. Track causal robust '
                   'squared prediction discrepancies for 0..4 shifts. Use only activated one-shot pupil readout, '
                   'aligned to inferred execution phase from historical issued commands and current optics. '
                   'Do not extrapolate visibly ambiguous bounce transitions. A zero estimate dispatches exact original pupil.',
             hypotheses=list(HYPOTHESES), minimum_evidence=MIN_UPDATE, decay=FORGET, improvement_ratio=ADVANTAGE,
             runnerup_ratio=RUNNERUP_MARGIN, condition_hidden_from_reader=True, candidate_rollouts=0)
    _write(PLAN,p);return p


def prior():
    return dict(mass=0.,energy=[0.]*len(HYPOTHESES),samples=0)


class Timing:
    """Identify transport causally; no actuator/arena or delay-setting input."""
    def __init__(self, response, state=None, *, learn=False):
        self.W=np.asarray(response['response_weights']);self.scale=np.asarray(response['one_tick_error_scale_rad'])
        self.state=prior() if state is None else dict(state)
        self.learn=learn; self.rows=deque(maxlen=9);self.counters=Counter();self.audit=[]

    def begin(self):
        self.rows.clear(); self.counters.clear(); self.audit.clear()

    def inferred(self):
        if self.state['samples']<MIN_UPDATE:return 0
        val=np.asarray(self.state['energy'])/max(.01,self.state['mass']); order=np.argsort(val,kind='stable')
        d=int(order[0]); return d if d and val[d]<ADVANTAGE*val[0] and val[d]<RUNNERUP_MARGIN*val[order[1]] else 0

    def change(self,q,v,previous,ref,cmd):
        output=polynomial(q,v,previous,ref,cmd)@self.W
        return np.clip(output,-.090,.090)

    def observe(self,q):
        if len(self.rows)<7:return
        r=list(self.rows); p0=r[-1][0]; v0=p0-r[-2][0];v1=r[-2][0]-r[-3][0]
        if max(abs(q[:5]-p0[:5]))>.11:return
        predictions=np.asarray([self.change(p0,v0,v1,r[-1-d][1],r[-1-d][2]) for d in HYPOTHESES]);
        spread=float(np.max(np.sqrt(np.mean(((predictions-predictions[0])/self.scale)**2,axis=1))))
        if spread<.45:return
        self.counters['informative_public_transitions']+=1
        loss=((predictions-(q-p0)[:5])/self.scale)**2
        # Redescend lone impacts and sliding-start errors. A half-step cap on
        # information weight avoids counting quiet stationary clocks as votes.
        discrepancy=np.mean(np.minimum(loss,8.),axis=1)
        w=min(1.,spread*.65)
        old=self.inferred()
        if self.learn:
            self.state=dict(mass=FORGET*self.state['mass']+w,
                         energy=(FORGET*np.asarray(self.state['energy'])+w*discrepancy).tolist(),
                         samples=self.state['samples']+1)
        new=self.inferred()
        self.counters['scored_prediction_clocks']+=1
        if new!=old:self.audit.append(dict(sample=self.state['samples'],from_clock_delay=old,to_clock_delay=new))

    def predict_body(self,d,q,lower,upper):
        r=list(self.rows); values=[r[-2][0],r[-1][0],q.copy()];
        for j in range(d):
            hist=r[-d+j]; p=values[-1]; v=p-values[-2]; previous=values[-2]-values[-3]
            step=self.change(p,v,previous,hist[1],hist[2]); nxt=p.copy()
            nxt[:5]=np.clip(p[:5]+step,lower[:5],upper[:5]); values.append(nxt)
        return values[-1],values[-2],values[-3]


def advance_view(x,d):
    x=np.asarray(x); vel=x[3:]; dt=d*DT; damping=.133*np.clip(np.linalg.norm(vel),2.5,12.)
    t,g=flight_terms(dt,damping); p=x[:3]+t*vel+g*VERTICAL
    v=np.exp(-damping*dt)*vel+t*VERTICAL
    if min(p[2],x[2])<.785 and vel[2]<0:return None
    return np.r_[p,v]


class Reader(pupil.Direct):
    def __init__(self,response, state=None, *, learn=False):
        self.timing=Timing(response,state,learn=learn);self.tick=0
        super().__init__()

    def begin(self):
        super().begin();self.timing.begin();self.tick=0

    def command(self,x,q,ref,stride,lower,upper):
        t=self.timing; b=t.inferred(); t.observe(q);d=t.inferred()
        if b!=d:t.audit[-1]['clock']=self.tick
        self.tick+=1
        v=x; p=q
        # The original one-command readout is executed exactly once. In the
        # nominal zero-assignment branch these are the identical objects.
        if d and len(t.rows)>=max(d,2) and x is not None and abs(x[4])>.9 and -1.83<x[1]<.29:
            advanced=advance_view(x,d)
            if advanced is not None:
                p,self.prev,self.older=t.predict_body(d,q,lower,upper)
                v=advanced;t.counters['phase_advanced_calls']+=1
            else:t.counters['ambiguous_bounce_kept_stock']+=1
        t.counters[f'inferred_delay_{d}_clocks']+=1
        u,k,s=super().command(v,p,ref,stride,lower,upper)
        t.rows.append((q.copy(),ref.copy(),u.copy()))
        return u,k,s


def role_name(stage,delay):return ROOT/f'{stage}-lag{delay}.json.gz'


def run(stage,physical_delay):
    p=seal();out=role_name(stage,physical_delay);fit=_read(FITTED);state=None;train=stage=='practice'
    appearance=_read(out) if out.exists() else None
    if not train:
        pr=role_name('practice',physical_delay); finished=study.law.h.finished(pr,len(p['practice']));
        if [c['id'] for c in finished['cards']]!=p['practice'] or any(z['tt390']['plan_sha256']!=_hash(PLAN) for z in finished['rows']):
            raise ValueError('Wrong actual course or adapted checkpoint')
        state=finished['rows'][-1]['tt390']['timing_after']
    if appearance is not None:
        for row in appearance['rows']:
            if row['tt390']['plan_sha256']!=_hash(PLAN) or row['tt390']['updates_allowed']!=train:
                raise ValueError('Attempted to resume a different adaptive role')
            if not train and (row['tt390']['timing_before']!=state or row['tt390']['timing_after']!=state):
                raise ValueError('A frozen held course modified its learned checkpoint')
        if train and appearance['rows']:state=appearance['rows'][-1]['tt390']['timing_after']
    reader=Reader(fit,state,learn=train)
    orig=pupil.play(reader)
    def do(*a,**kw):
        before=dict(reader.timing.state); prior_est=reader.timing.inferred(); row=orig(*a,**kw)
        t=reader.timing; after=dict(t.state)
        if not train and after!=before:raise ValueError('The locked timing readout wrote while held')
        row['tt390']=dict(plan_sha256=_hash(PLAN),updates_allowed=train,timing_before=before,timing_after=after,
                          estimate_before=prior_est,estimate_after=t.inferred(),counters=dict(t.counters),transitions=t.audit[:])
        print('TT390',stage,physical_delay,a[7]['id'],'scores',row['score']['learner'],row['score']['opponent'],
              'estimated delay',prior_est,t.inferred(),'updates',after['samples']-before['samples'],flush=True)
        return row
    with (study.assignment(stage),patch.object(MP,'DeepField',lambda *a,**kw:None),patch.object(G,'ContinuePlayer',pupil.Checkpoint),
          patch.object(MP,'play',do),plant.actuator_delay(physical_delay)):
        study.benchmark.play(study.law.SOURCE,out,'mixed')
    d=study.law.h.finished(out,len(p[stage]))
    if [c['id'] for c in d['cards']]!=p[stage] or any(r['tt386']['candidate_rollouts'] or r['planner'] for r in d['rows']):
        raise ValueError('An assigned game missing or planning entered the direct pupil')
    return d


def summarize():
    p=seal(); roles={}
    for condition in (0,plant.LAG):
        control=plant.ROOT/f'held-pupil-lag{condition}.json.gz'; tf=role_name('held',condition); tp=role_name('practice',condition)
        a,b,c=[study.law.h.finished(f,len(p['held'])) for f in (control,tf,tp)]; out=[]
        if a['cards']!=b['cards'] or [x['id'] for x in c['cards']]!=p['practice']:
            raise ValueError('The adapted and original benchmarks were not matched or the course omitted a launch')
        for k,(aa,bb) in enumerate(zip(a['rows'],b['rows'],strict=True)):
            if (aa['tt386']['policy_sha256']!=bb['tt386']['policy_sha256'] or aa['shot']!=bb['shot'] or
                abs(aa['tt389']['delay_s']-bb['tt389']['delay_s'])>1.e-8):raise ValueError('Different entrance or physical assignment')
            y0={v['leg']:v for v in aa['placements']['delivered']};y1={v['leg']:v for v in bb['placements']['delivered']}; matched=[]
            o0={v['leg']:v['tt381']['actual_arrival_sha256'] for v in aa['tt278']}; o1={v['leg']:v['tt381']['actual_arrival_sha256'] for v in bb['tt278']}
            for j in sorted(o0.keys()&o1.keys()):
                if o0[j]!=o1[j]:continue
                check=lambda x:[bool(x[j]['near_contact']),bool(x[j]['near_landed']),bool(x[j]['near_landed'] and j+1 in x)]
                matched.append(dict(leg=j,stock=check(y0),after=check(y1)))
            out.append(dict(id=a['cards'][k]['id'],scores=[[z['score'][s] for s in ('learner','opponent')] for z in (aa,bb)],
                            launches_with_real_deliveries=[bool(z) for z in (y0,y1)],same_actual_offer_count=len(matched),
                            same_offer_outcomes=matched,exact_commands=(aa['actions']==bb['actions']),
                            exact_native_events=digest_json(aa['events'])==digest_json(bb['events']),
                            exact_optics_and_encoders=aa['tt386']['camera_digest']==bb['tt386']['camera_digest'],
                            usable_prediction_clocks=bb['tt390']['counters'].get('phase_advanced_calls',0),
                            added_path_timing=bb['tt386']['decisions_after_camera_cpu_s']))
        values=np.array([x['scores'] for x in out]); own=values[:,:,0];far=values[:,:,1];delta=own[:,1]-own[:,0];
        overall=dict(pairs=out,own=own.sum(0).tolist(),far=far.sum(0).tolist(),median=np.median(own,axis=0).tolist(),
                     at_least_five=(own>=5).sum(0).tolist(),at_least_fifteen=(own>=15).sum(0).tolist(),
                     wins=int(np.sum(delta>0)),losses=int(np.sum(delta<0)),ties=int(np.sum(delta==0)),
                     total_delta_excluding_largest_absolute=int(delta.sum()-delta[np.argmax(abs(delta))]),
                     same_offer_paid_and_answered_gains=sum(not x['stock'][2] and x['after'][2] for y in out for x in y['same_offer_outcomes']),
                     same_offer_paid_and_answered_losses=sum(x['stock'][2] and not x['after'][2] for y in out for x in y['same_offer_outcomes']))
        practice=[dict(id=r['shot']['id'],own=r['score']['learner'],far=r['score']['opponent'],**r['tt390']) for r in c['rows']]
        roles[str(condition)]=dict(practice=practice,held=overall,tape_sha256={str(f):_hash(f) for f in (control,tf,tp)})
    report=dict(plan_sha256=_hash(PLAN),timing_condition=roles)
    _write(RESULT,report);return report


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','practice','held','report'))
    cli.add_argument('--lag',choices=(0,plant.LAG),type=int,default=plant.LAG);arg=cli.parse_args()
    if arg.stage=='seal':print(seal(),flush=True)
    elif arg.stage=='report':summarize()
    else:run(arg.stage,arg.lag)
