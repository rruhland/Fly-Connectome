"""One-lease public-only shadow forecast against release-disjoint exact native replays."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt310_issued_forecast as trace, tt313_one_lease as policy
from . import tt297_frozen_reproduction as disjoint
from . import tt302_original_stereo_replay as sense
from .tt120_native_continuation import ContinuePlayer
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt313_one_lease')
PLAN=ROOT/'protocol.json'
DT=policy.DT
mpc=policy.mpc
PRACTICE=trace.source
COURSE=trace.COURSE
NORMAL=trace.NORMAL
LIMITS=(.14,.35)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['inputs'].items()):
            raise ValueError('A sealed TT313 input changed')
        return p
    q=trace.seal(); t=disjoint.validate('fifo')
    dev=[dict(i,archive=str(PRACTICE.tape(i['role'])),tag='development') for i in q['cases']]
    hold=[]
    for j,r in enumerate(t['rows']):
        first=next((p for p in r['placements']['delivered'] if p['leg']==0),None)
        # Only the scope uses far event times. The clock rule uses each search's public packet and nominal plan.
        stop=(next((z['far_contact']['time'] for z in r['placements']['delivered'] if z['leg']==1),2.5)
              if first else 0.)
        clock=next((s['tick'] for s in r['searches'] if s['chosen'] is not None
                    and first and first['far_contact']['time']<=s['tick']*DT<stop
                    and LIMITS[0]<=s['contact_delay_s']<=LIMITS[1]),None)
        hold.append(dict(id=r['shot']['id'],role='fifo',index=j,tag='held',leg=0,fork=clock,archive=str(disjoint.tape('fifo'))))
    if {r['id'] for r in dev}&{r['id'] for r in hold}:
        raise ValueError('Forecast assessment overlaps development')
    pins=(Path(__file__),Path(policy.__file__),trace.PLAN,PRACTICE.PLAN,PRACTICE.SOURCE,
          NORMAL.weights(PRACTICE.SOURCE),PRACTICE.tape('incumbent'),PRACTICE.tape('random_alternative'),
          disjoint.tape('fifo'),disjoint.PLAN,COURSE.OPTIC,mpc.BANK,COURSE.PRACTICE)
    p=dict(schema='tt313-single-lease-shadow-v1',development=dev,held=hold,inputs={str(f):_hash(f) for f in pins},
        optics='Exact original observations through the selected clock. Generate noiseless candidate-conditional triangulation positions in the isolated public twin on even clocks for one lease, process through a cloned original fit history. A conditional next-packet surrogate, not new RGB visibility. No later original command or native/sensory state in nominal successors.',
        policy='First five genuinely clipped controls. Then one actual stock candidate search from simulated next public packet/joints/references and copied priors/RNG. No virtual future candidate or lookahead recursion. If a legal next movement exists, test that nominee as the remaining open-loop approximation. No forced continuation in the real game.',
        held_selection='All eleven same-envelope TT297 FIFO starts. Within an actually delivered first opportunity, choose first publicly accepted .14-.35s nominal contact forecast, irrespective of actual outcome. Count no-feed, untouched, no candidate, unsupported and censored fully. Development exactly the five TT310 prefixes. Any future active games use disjoint TT301 pool, not this inspection deck.',
        gate='At least 5 fresh held touched departures with public labels and same-support forecast. Held mean outgoing absolute-vector error at least 15% better than full-tape original, no worse optical p90, no lost supporting estimate on a previously predicted paid case, and extra at most 60 ms p95 for two actual next searches, with distinct choice over competing viable first leases. Development direction alone cannot pass. If unsupported or runtime fail, no active A/B.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


class Shadow:
    def search(self,tick,x,q,reference,base):
        self.shadow_clock=tick;self.shadow_context=(x.copy(),q.copy(),reference.copy())
        self.shadow_receipts={};self.on_rank=False
        return super().search(tick,x,q,reference,base)

    def trial(self,goals,*,long=False,traces=False):
        z=super().trial(goals,long=long,traces=traces)
        if long and self.shadow_clock==self.hook and not self.on_rank:
            for g,ok,y,fb in zip(goals,z[1],z[3],z[4],strict=True):
                if ok and fb[1]>.5:
                    self.shadow_receipts[np.asarray(g).tobytes()]=(y.copy(),fb.copy())
        return z

    def robust(self,goals,rank,nominal):
        self.on_rank=True
        try:
            chosen=super().robust(goals,rank,nominal)
        finally:
            self.on_rank=False
        if self.shadow_clock!=self.hook or self.forecasts is not None:
            return chosen
        js=int(np.flatnonzero(rank==chosen[0])[0]); y,fb=self.shadow_receipts[np.asarray(goals[js]).tobytes()]
        u,qa,ref=self.shadow_context
        def first_g(g):
            axes=self.engine.actuators;t=self.engine.twin
            stride=t._joint_increments[axes]*(t.control_dt/t.model.opt.timestep)
            lo,hi=t._joint_low[axes],t._joint_high[axes]; rr=ref.copy(); now=[]
            for k in g[:policy.LEASE]:
                cmd=np.clip((np.clip(k,lo,hi)-rr)/stride,-.8,.8)
                rr=np.clip(rr+cmd*stride,lo,hi);now.append(cmd)
            return np.asarray(now)
        start=perf_counter(); indices=[js]; first=first_g(goals[js]);others=[]
        for j,g in enumerate(goals):
            k=np.asarray(g).tobytes()
            if j==js or k not in self.shadow_receipts:
                continue
            ny,nf=self.shadow_receipts[k]
            if (LIMITS[0]<=ny[1]<=LIMITS[1] and nominal[j]<=nominal[js]+1.25
                and np.linalg.norm(nf[2:5]-fb[2:5])>=.35 and np.sqrt(np.mean((first_g(g)-first)**2))>=.035):
                others.append(j)
        if others:
            indices.append(min(others,key=lambda j:nominal[j]))
        items=[]
        for j in indices:
            goal=np.asarray(goals[j]); orig,f=self.shadow_receipts[goal.tobytes()]
            t=perf_counter()
            out=policy.evaluate_candidate(self,goal,self.hook,qa,ref)
            items.append(dict(candidate=int(rank[j]),is_actual_nominee=j==js,open_exit_mps=f[2:5].tolist(),
                              open_patch_m=float(f[8]),open_contact_s=float(orig[1]),
                              estimate_wall_ms=(perf_counter()-t)*1000,one_lease=out))
        self.forecasts=dict(tick=self.hook,items=items,wall_ms=(perf_counter()-start)*1000)
        return chosen


class ArchivedPractice(Shadow,PRACTICE.Player):
    pass


class ArchivedStock(Shadow,ContinuePlayer):
    observe_photo=PRACTICE.Player.observe

    def begin(self):
        super().begin()
        self.tap=None;self.sights=[];self.exposures=[];self.enc=[];self.gates=[]
        self.eye_active=False;self.last_gate=-999;self.back=0

    def step(self,tick,eye,x,q,ref,base):
        self.observe_photo(tick,eye,x,q)
        return super().step(tick,eye,x,q,ref,base)


def audit_run(case,doc,roster):
    j=case['index'];r=doc['rows'][j];c=doc['cards'][j];start=case['fork'];ready=np.asarray(doc['ready'])
    ar='development'==case['tag']; identity=case['id']; klass=ArchivedPractice if ar else ArchivedStock
    off=next((o for o in r['placements']['delivered'] if o['leg']==case['leg']),None)
    if start is None:
        return dict(**case,supported=False,reason='legal_incoming_no_accepted_plan' if off else 'no_legal_opening',
                    native_offered=bool(off),native_paid=bool(off and off['near_landed']))
    if off and off['near_contact']:
        pick=off['near_contact']['time']
        stop=min(len(r['actions']),int(np.ceil(pick/DT))+18)
    else:
        stop=min(len(r['actions']),start+45)
    if stop<=start:
        raise ValueError('No real prefix at nominal observation clock')
    ref_bank=PRACTICE.SOURCE;data=_read(ref_bank);cp=NORMAL.weights(ref_bank)
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,'local')
    with np.load(cp) as f:
        serial=int(f['serial'])
    with trace.enabled(),trace.centered(ready),closing(NORMAL.opponent.arena()) as a:
        camera,rig,stride,lo,hi=mpc.resources(a)
        with patch.object(mpc,'Fragments',lambda f,e:COURSE.Carried(f,e,practice=[COURSE.PRACTICE],held={x['id'] for x in doc['cards']})):
            base=trace.LEARNER.season.fresh
            actor=klass(mpc.BANK,raw,coverage=base.shot.Coverage(_read(base.RISK)),variant=doc['variant'],budget=doc['budget'])
        try:
            COURSE.resume(actor,cp,dict(data,rows=[None]*(serial-len(data['rows']))+data['rows']))
            actor.serial+=j;actor.hook=start;actor.forecasts=None
            if ar:
                actor.assigned_alternative=case['role']=='random_alternative';actor.opaque_token=roster['opaque_random_tokens'][str(identity)]
            actor.begin()
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
            v=mpc.Vision(rig,a.control_dt,raw=True);v.eye=mpc.LearnedOptics(v.eye,COURSE.OPTIC)
            ref=ready.copy(); seen=False
            for k in range(stop):
                q=a.joints;x=mpc.observed(v,k,camera.capture() if k%2==0 else None,q)
                if x is not None and x[4]<-.9 and x[1]<-.90:
                    seen=True
                goal=ready
                if x is not None and (x[4]<-.9 or (seen and x[1]<.50)):
                    d,conf=raw.get(x,q)
                    if d is not None:
                        goal=ready+conf*(d-ready)
                g=actor.step(k,v.eye,x,q,ref,goal)
                u=np.clip((np.clip(g,lo,hi)-ref)/stride,-.8,.8)
                if u.tolist()!=r['actions'][k]:
                    raise ValueError(f'Shadow perturbed stock actuation {identity} {case["role"]} {k}')
                ref=np.clip(ref+u*stride,lo,hi);a.exchange(u,mpc.FAR_COMMAND)
            if [v for v in r['searches'] if v['tick']<stop]!=actor.notes or digest_json(a.events)!=digest_json(r['events'][:len(a.events)]):
                raise ValueError('Shadow changed an ordinary physical or search prefix')
            observations=sense.classify(dict(stereo_exposures=actor.exposures,encoder_blade=actor.enc,gates=actor.gates))
            grade=sense.grade(r,off,observations) if off else None
            return dict(**case,prefix_controls=stop,stock_search_and_physical_prefix_exact=True,
                        forecast=actor.forecasts,actual=grade)
        finally:
            actor.close();camera.close()


def run():
    p=seal(); ro=PRACTICE.seal()
    data={f:_read(Path(f)) for f in set(z['archive'] for z in p['development']+p['held'])}
    for c in p['development']+p['held']:
        out=ROOT/f'{c["tag"]}-{c["id"]}-{c["role"]}.json.gz'
        if out.exists():
            if _read(out)['plan_sha256']!=_hash(PLAN):
                raise ValueError('Existing shadow uses different assignment')
            continue
        q=audit_run(c,data[c['archive']],ro)
        _write(out,dict(plan_sha256=_hash(PLAN),**q)); print(c['id'],c['role'],None if not q.get('forecast') else
                    [(a['one_lease']['reason'],round(a['estimate_wall_ms'],2)) for a in q['forecast']['items']],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','run'));a=p.parse_args()
    seal() if a.stage=='seal' else run()
