"""Re-observe native low approaches, then test lawful early support without new actions."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import numpy as np

from . import tt273_cell_opponent as far, tt302_original_stereo_replay as optic
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_rally_physics import BallFlight, BladeIK
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt312_public_low_overlap')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'support-results.json'
NATIVE=Path('artifacts/tt309_native_low_census/results.json.gz')
DT=1/60.
SOURCES={
    'tt287/live':Path('artifacts/tt287_ordinary_cell_learning/live.json.gz'),
    'tt287/after':Path('artifacts/tt287_ordinary_cell_learning/after.json.gz'),
    'tt296/held-coverage':Path('artifacts/tt296_online_retention/held-coverage.json.gz'),
    'tt307/after':Path('artifacts/tt307_carried_transfer/after.json.gz'),
    'tt297/fifo':Path('artifacts/tt297_frozen_reproduction/fifo.json.gz'),
}
TARGET=(('tt296/held-coverage',9432,7),('tt307/after',12799,2))
CONTROLS=(('tt297/fifo',9386,0),('tt287/live',5976,0),('tt287/live',7397,25))
STOPPED=(('tt297/fifo',3243,30),)
NATIVE_BANDS=(.045,.050,.024,.45,.45,.45,.05)
# Published gate constants. Effective time is remaining to the cross section of
# a camera-only projected path, never taken from an archived referee strike.
DEPTH=-1.465
LEAD=(.160,.420)
COH=(.034,.029,.52,.52,.52,.041)
QUERY=(.056,.043,.62,.62,.62,.061)
BODY=(.235,1.10,.115)
WINDOW=6
MIN_LEAD_TICKS=8


def key(v):
    return f"{v['source'].replace('/','-')}-{v['id']}"


def spec(v):
    return v['source'],v['id'],v['leg']


def caches():
    p=_read(optic.PLAN)
    return {(v['source'].replace('-live','/live'),v['id']):optic.ROOT/(optic.key(v)+'.json.gz')
            for v in p['roster'] if v['source']=='tt287-live'}


def numeric(v):
    phase=v['near_contact_time_s']-v['table_separation']['time']
    return np.r_[v['contact_center_xyz'],v['incoming_at_contact'],phase]


def seal():
    if PLAN.exists():
        return checked()
    native={spec(v):v for k in _read(NATIVE)['identity_groups'] for v in k['variants']}
    roles=sorted(set(TARGET)|set(CONTROLS)|set(STOPPED)); sheets=[]; paired={}
    bank=[v for v in native.values() if v['source'] in SOURCES and v['verdict_low_touch']
          and v['contact_center_xyz'][0]>.30 and v['later_powered_reply'] and v['table_separation']]
    for s in TARGET:
        w=native[s]; ss=[]
        if w['outcome']!='touch_fault' or not w['verdict_low_touch']:
            raise ValueError('Lost the originally specified genuine low failure')
        # Keep each compatible distinct authored trace, but count support by
        # entire release. This includes useful different futures within one release.
        for v in bank:
            if v['id']==w['id']:
                continue
            if np.max(abs((numeric(v)-numeric(w))/NATIVE_BANDS))<=1.:
                roles.append(spec(v));ss.append(list(spec(v)))
        paired[str(w['id'])]=sorted(ss)
    cache=caches(); pins={}
    fields=('source','id','leg','incoming_key','opening','verdict_low_touch','outcome','later_powered_reply',
            'contact_center_xyz','contact_surface_xyz','incoming_at_contact','near_contact_time_s',
            'table_separation','pre_touch_anchor','flight','near_actions','separation_velocity')
    for s in sorted(set(roles)):
        r={k:native[s][k] for k in fields}; old=cache.get(s[:2]);
        if old is not None:
            pins[str(old)]=_hash(old)
        r['reused_public']=str(old) if old else None
        r['role']='target' if s in TARGET else 'control' if s in CONTROLS else 'paid_no_reply_control' if s in STOPPED else 'donor'
        sheets.append(r)
    pins.update({str(f):_hash(f) for f in (NATIVE,*SOURCES.values(),optic.OPTIC,Path(optic.__file__),
                                                    Path(far.__file__),far.ATLAS,far.ROUTES,Path(__file__))})
    plan=dict(schema='tt312-prospective-public-support-on-fixed-historical-receipts-v1',
              scope='Observational native enrollment and actual original stereo/encoder reissue only. Historical '
                    'failures are mechanism probes, not fresh games. Native position, velocity, landing and reward '
                    'nominate an assay cohort and later grade it, but cannot enter public cue or motion coordinates.',
              targets=paired, cases=sheets, inputs=pins, native_contact_nomination_bands=NATIVE_BANDS,
              camera=dict(depth=DEPTH,lead_s=LEAD,agreement=COH,comparison=QUERY,body=BODY,
                          minimum_own_time_ticks=MIN_LEAD_TICKS,window=WINDOW),
              gate='At least one unchanged true-low touched fault has distinct support from >=3 separate release '
                   'groups, not the number of earlier wins or candidate clocks. Same fault cue for all matching '
                   'donors. Every matched anchor in each role preserves six causal control ticks of actually '
                   'attained motion and eight control ticks to the native touch or end. The observed joint phase '
                   'paths from at least two independent compatible donors must also be genuinely distinct. If '
                   'no such support, do not issue any candidate or open an assessment. Full-depth native low '
                   'through-flights and paid-but-unanswered receipts are independent controls, never eligible donors.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,plan)
    print('TT312 sealed',len(sheets),len({key(v) for v in sheets}),paired,flush=True)
    return plan


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Original cues, movements or native case census changed')
    return p


def looked(a,cam,rig,stride,lo,hi,ready,c,r,stop):
    """Original detector stream through the last selected offer. Reissue every native step."""
    a.launch(r['shot'],card=c); a.partner.reset(seed=c['seed']); start=process_time()
    eye=optic.stock.Vision(rig,a.control_dt,raw=True);eye.eye=optic.stock.LearnedOptics(eye.eye,optic.OPTIC)
    seen=[];det=eye.eye.tracker.detector
    def tap(rgb,predicted):
        ans=det(rgb,predicted)
        seen.append(None if ans is None else dict(center=ans.center.tolist(),clipped=ans.clipped))
        return ans
    eye.eye.tracker.detector=tap
    ik=BladeIK(a); ref=np.asarray(ready).copy();states=[];enc=[];views=[]
    clock=SimpleNamespace(body_model=None,previous=None,bounced=False,twin=SimpleNamespace(control_dt=a.control_dt))
    search={w['tick']:w for w in r['searches'] if 'p' in w and w['tick']<stop}; parity=0; discrepancies=[]
    for t,u in enumerate(r['actions']):
        if t<stop:
            q=a.joints.copy();seen.clear(); frames=cam.capture() if t%2==0 else None
            x=optic.stock.observed(eye,t,frames,q)
            optic.OpticalClinic.observe(clock,t,eye.eye,q,ref.copy())
            e=eye.eye.latest
            if t in search and e is not None:
                clock.bounced |= bool(e.bounced and e.advance(t*a.control_dt)[0][1]<.1)
            states.append([t,None if x is None else x.tolist(),bool(clock.bounced),None if e is None else e.time]);
            enc.append([t,*q.tolist(),*ik.pose(q[:5])[0].tolist()]);
            if frames is not None:
                point,err=optic.stereo_selected(seen,rig)
                views.append(dict(tick=t,point=point,reprojection_px=err))
            if t in search:
                w=search[t]; expected=w['p'];b=w['bounced']; outcome=None if x is None else x[:3].tolist()
                if expected==outcome and clock.bounced==b:
                    parity+=1
                else:
                    discrepancies.append(dict(tick=t,p=outcome,expected=expected,b=clock.bounced,expected_b=b))
            ref=np.clip(ref+np.asarray(u)*stride,lo,hi)
        a.exchange(u,optic.stock.FAR_COMMAND)
    if (digest_json(a.events)!=digest_json(r['events']) or
            digest_json(a.point_placements())!=digest_json(r['placements']) or
            digest_json(audit(a.events,opening_side=1))!=digest_json(r['score'])):
        raise ValueError('Original exact native action tape did not reproduce')
    if parity!=len(search):
        raise ValueError(f"Archived public search outputs do not agree in TT312: {discrepancies[:3]}")
    return dict(event_sha256=digest_json(a.events),placement_sha256=digest_json(a.point_placements()),
                actions_sha256=digest_json(r['actions']),same_events_placements_score=True,
                physical_controls=len(r['actions']),camera_prefix_controls=stop,original_search_clocks=len(search),
                exact_original_search_outputs=parity,stereo_exposures=views,public_estimate=states,encoder_blade=enc,
                cpu_s=process_time()-start)


def run():
    p=checked(); seen=set()
    for k in p['cases']:
        if k['reused_public'] or key(k) in seen:
            continue
        seen.add(key(k)); out=ROOT/(key(k)+'.json.gz')
        if out.exists():
            if _read(out)['plan_sha256']!=_hash(PLAN):
                raise ValueError('Old re-observation belongs to another plan')
            continue
        d=_read(SOURCES[k['source']]);c,r=point(d,k['id'])
        # Keep the detector warmed from launch through latest enrolled receipt.
        # After that only replay the exact native controls to natural end.
        enrolled=[v for v in p['cases'] if key(v)==key(k)]
        stop=min(len(r['actions']),max(int(end_tick(r,v))+17 for v in enrolled))
        with optic.enabled(),optic.fast_bounce.enabled(),optic.stock.centered(d['ready']),closing(far.arena()) as a:
            cam,rig,stride,lo,hi=optic.stock.resources(a)
            with closing(cam):
                y=looked(a,cam,rig,stride,lo,hi,d['ready'],c,r,stop)
        y.update(plan_sha256=_hash(PLAN),source=str(SOURCES[k['source']]),source_sha256=_hash(SOURCES[k['source']]))
        _write(out,y);print(key(k),stop,y['physical_controls'],y['exact_original_search_outputs'],round(y['cpu_s'],2),flush=True)


def point(d,ident):
    return next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==ident)


def end_tick(r,v):
    o=r['placements']['delivered'][v['leg']]
    return o['near_contact']['time']/DT if o['near_contact'] else r['events'][-1]['time']/DT


def read_public(k,r):
    path=Path(k['reused_public']) if k['reused_public'] else ROOT/(key(k)+'.json.gz')
    doc=_read(path)
    if (not doc['same_events_placements_score'] or doc['event_sha256']!=digest_json(r['events'])
        or doc['placement_sha256']!=digest_json(r['placements']) or doc['actions_sha256']!=digest_json(r['actions'])
        or doc['exact_original_search_outputs']!=doc['original_search_clocks']):
        raise ValueError('Historical optics are not bound to the exact physical commands and events')
    return doc


def find_crossing(flight,x,b):
    path=flight.path(x[:3],x[3:],np.zeros(3),1,bounced=b,horizon=.48)
    pairs=np.flatnonzero((path[:-1,2]>=DEPTH)&(path[1:,2]<DEPTH))
    if not len(pairs):
        return None
    k=pairs[0]; a,h=path[[k,k+1],:7]; f=(DEPTH-a[2])/(h[2]-a[2]); e=a+f*(h-a)
    return e[[1,3,4,5,6,0]]


def ref_tape(r,ready,stride,lo,hi):
    ref=np.array(ready); used=[]
    for u in r['actions']:
        used.append(ref.copy());ref=np.clip(ref+np.asarray(u)*stride,lo,hi)
    return np.asarray(used)


def public_cues(flight,d,r,k,stride,lo,hi):
    p=read_public(k,r); refs=ref_tape(r,d['ready'],stride,lo,hi); enc=np.asarray(p['encoder_blade'])
    states={j:(x,b,e) for j,x,b,e in p['public_estimate']}
    o=r['placements']['delivered'][k['leg']]
    start=int(np.ceil(o['far_contact']['time']/DT))+1; end=min(len(enc)-1,int(end_tick(r,k)))
    # Native marks identify what observed episode to measure. They are not part
    # of the cue and do not set the action phase or any interval endpoints.
    stereo={v['tick'] for v in p['stereo_exposures'] if v['point'] is not None
            and v['reprojection_px'] is not None and v['reprojection_px']<=1.8}
    states_used=[]; guess={}
    for t in range(start,end):
        x,b,e=states[t];valid=x is not None and t in stereo and x[4]< -1.05 and -.99<x[1]<.48
        if not valid or e is None or abs(e-t*DT)>.002:
            continue
        w=find_crossing(flight,np.asarray(x),b)
        if w is None:
            continue
        guess[t]=w
        old=guess.get(t-2)
        if old is None or not LEAD[0]<=w[-1]<=LEAD[1] or not (.245<w[0]<.465 and .900<w[1]<1.049):
            continue
        coherence=abs((w-np.r_[old[:-1],old[-1]-2*DT])/COH)
        if max(coherence)>1.:
            continue
        q=enc[t,1:6];dq=(q-enc[t-2,1:6])/(2*DT); lag=refs[t,:5]-q
        g=min(t+WINDOW,len(enc)-1)
        states_used.append(dict(t=t,forecast=w.tolist(),q=q.tolist(),qd=dq.tolist(),lag=lag.tolist(),
                                coherence=coherence.tolist(),actual_lead_ticks=end_tick(r,k)-t,
                                # Stored for offline attained-contrast/causality checking.
                                future_joint=(enc[g,1:6]-q).tolist(),
                                future_blade=(enc[g,7:10]-enc[t,7:10]).tolist(),
                                relative_reference=(refs[t:g+1,:5]-refs[t,:5]).tolist(),
                                actual_phase_has_six_samples=g==t+WINDOW))
    return states_used


def compare_cue(a,b):
    query=float(np.max(abs((np.asarray(a['forecast'])-b['forecast'])/QUERY)))
    body=[float(np.max(abs(np.asarray(a[k])-b[k]))/s) for k,s in zip(('q','qd','lag'),BODY,strict=True)]
    return query,body


def actual_distinct(a,b):
    q=float(np.sqrt(np.mean((np.asarray(a['future_joint'])-b['future_joint'])**2)))
    x=float(np.linalg.norm(np.asarray(a['future_blade'])-b['future_blade']))
    return dict(delta_joint_rms_rad=q,delta_blade_m=x,distinct=bool(q>=.065 and x>=.012))


def preflight():
    p=checked(); signals={}; records={}; started=process_time()
    with closing(far.arena()) as a:
        controls=a._arm_ids[1][2]
        stride=a._joint_increments[controls]*(a.control_dt/a.model.opt.timestep)
        lo,hi=a._joint_low[controls],a._joint_high[controls]
        # Usual resources() exact reference-step scale, prefer one stock source.
        f=BallFlight(a)
        for k in p['cases']:
            d=records.get(k['source'])
            if d is None:
                d=records[k['source']]=_read(SOURCES[k['source']])
            _,r=point(d,k['id']); signals[spec(k)]=public_cues(f,d,r,k,stride,lo,hi)
    verdicts=[]
    for s in TARGET:
        targets=signals[s]; donors=[tuple(w) for w in p['targets'][str(s[1])]]
        checks=[]
        for t in targets:
            closest={}; matched={}
            for d in donors:
                q=[]
                for b in signals[d]:
                    x,k=compare_cue(t,b); q.append((max([x,*k]),x,k,b))
                if not q:
                    continue
                best=min(q,key=lambda v:v[0]); _,o,k,b=best
                item=dict(spec=list(d),cue=b,forecast_norm=o,body_norm=k,gate_norm=best[0])
                if d[1] not in closest or item['gate_norm']<closest[d[1]]['gate_norm']:
                    closest[d[1]]=item
                good=[(n,o,k,b) for n,o,k,b in q if n<=1.
                      and min(t['actual_lead_ticks'],b['actual_lead_ticks'])>=MIN_LEAD_TICKS
                      and t['actual_phase_has_six_samples'] and b['actual_phase_has_six_samples']]
                if good:
                    n,o,k,b=min(good,key=lambda x:x[0]);item=dict(spec=list(d),cue=b,forecast_norm=o,body_norm=k,gate_norm=n)
                    if d[1] not in matched or item['gate_norm']<matched[d[1]]['gate_norm']:
                        matched[d[1]]=item
            distinct=[]; supports=list(matched.values())
            for i,x in enumerate(supports):
                for y in supports[i+1:]:
                    distinct.append(dict(first=x['spec'],second=y['spec'],**actual_distinct(x['cue'],y['cue'])))
            checks.append(dict(target=t,nearest_by_release=list(closest.values()),gated_by_release=supports,
                               separate_attained_phases=distinct,
                               pass_=len(supports)>=3 and any(d['distinct'] for d in distinct)))
        admitted=next((r for r in checks if r['pass_']),None)
        verdicts.append(dict(target=list(s),matched_release_count_at_best=max((len(r['gated_by_release']) for r in checks),default=0),
                             public_cue_count=len(checks),checked_cues=checks,earliest_pass=admitted))
    available=[v['target'] for v in verdicts if v['earliest_pass']]
    out=dict(protocol_sha256=_hash(PLAN),opened_training=False,sensor_replay_only=True,
             nominatable_targets=available,lawful_distinct_early_support=bool(available),
             preflight_cpu_s=process_time()-started,targets=verdicts,
             case_cues=[dict(spec=list(k),cues=q) for k,q in signals.items()])
    _write(RESULT,out)
    print('TT312 gate', [(v['target'][1],v['public_cue_count'],v['matched_release_count_at_best']) for v in verdicts],available,flush=True)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','observe','preflight')); k=p.parse_args().stage
    if k=='seal':seal()
    elif k=='observe':run()
    else:preflight()
