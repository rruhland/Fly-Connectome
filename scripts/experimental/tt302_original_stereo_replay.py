"""Reissue already saved TT273 actions and audit the actual published stereo path."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import hashlib
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import numpy as np

from . import tt273_cell_opponent as opponent, tt253_native_bounce as fast_bounce
from . import tt246_receiver_audit as stock, tt299_failed_contact_information as earlier
from . import tt277_innovation_echo as echo, tt277_signed_echo as prior_echo
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_rally_physics import BladeIK
from .tt35_error import triangulate
from .tt37_optical_clinic import OpticalClinic
from .tt4_transfer_trial import _hash,_read,_write
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt302_original_stereo_replay')
PLAN=ROOT/'protocol.json'
WARM=Path('artifacts/tt287_ordinary_cell_learning')
FULL=Path('artifacts/tt291_full_memory_course')
CHECK=Path('artifacts/tt292_face_curriculum')
TT295=Path('artifacts/tt295_moving_capture')
OPTIC=stock.deck.prior.course.OPTIC
DT=1/60.
PAIRS={10756:WARM,11352:FULL}
SOURCES={f'{tag}-live':p for tag,p in zip(('tt287','tt291'),earlier.PRACTICE,strict=True)}
SOURCES.update({f'root-{i}-{mode}':p/(mode+'.json.gz') for i,p in PAIRS.items() for mode in ('before','after')})
COMPARE={
    'root-10756-before':(CHECK/'tt287-before-replay.json.gz','public','pv'),
    'root-10756-after':(CHECK/'tt287-after-replay.json.gz','public','pv'),
}
SNAPSHOT=Path('artifacts/tt299_failed_contact_information/inventory.json')


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
            raise ValueError('Archived observation provenance changed')
        return p
    choices=[]
    for k,p in SOURCES.items():
        d=_read(p)
        if d['optical_sha256']!=_hash(OPTIC):
            raise ValueError('Wrong exact saved optical model')
        for j, (c,r) in enumerate(zip(d['cards'][:len(d['rows'])],d['rows'],strict=True)):
            if k.startswith('root-') and c['id']!=int(k.split('-')[1]):
                continue
            dvr=r['placements']['delivered']
            missed=[o['leg'] for o in dvr if not o['near_landed']]
            paid=next((o['leg'] for o in dvr if o['near_landed']),None)
            legs=dict(misses=missed,fixed_first_paid=paid) if k.endswith('-live') else dict(matched_root=0)
            choices.append(dict(source=k,i=j,id=c['id'],assigned=legs))
    assert len(choices)==33
    pins=(*SOURCES.values(),OPTIC,SNAPSHOT,opponent.ATLAS,opponent.ROUTES,Path(opponent.__file__),Path(__file__),
          Path(echo.__file__),Path(prior_echo.__file__),*[x[0] for x in COMPARE.values()])
    out=dict(schema='tt302-reissued-original-fixed-stereo-v1',inputs={str(p):_hash(p) for p in pins},roster=choices,
        acquisition='Reissue every saved control through stock TT273. Replay every original even-tick two-camera '
        'exposure in its natural order with the same TT54 rendering context and the original learned optic. Tap '
        'the original detector outputs in place. No changes to source programs or exposure clocks. '
        'Per-point default clocks at launch and one complete replay per source row.',
        labeling='Lock readout and roster before actual replay. The ratio of visible, unresolved and erroneous '
        'physical interpretations is the result. Select episodes from public current/previous inward direction, '
        'own encoders and actual measurement only, not native event labels. Native labels only grade later. '
        'Every miss and the first actual prior paid offer per practice launch incl no available control, plus both '
        'exact TT299 matched root cases. No learning, replayed candidate search, fresh starts or motor changes.',
        gate='Prediction of full 6-vector at auxiliary overlapping archived clocks is separately checked. Original '
        'game archive has search p and engine-bounce flags, not photographs or all per-tick estimates. '
        'Matching the stored projections establishes recorded-output parity; no claim of a historical RGB hash match.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,out)
    return out


def key(c):
    return f'{c["source"]}-{c["i"]:02}-{c["id"]}'


def stereo_selected(frame,rig):
    """Only the two component sightings actually selected by the original tracker."""
    if len(frame)!=2 or any(s is None or s['clipped'] for s in frame):
        return None,None
    centers=[np.array(s['center']) for s in frame]
    p=triangulate(centers,rig)
    if p is None or not np.isfinite(p).all():
        return None,None
    error=max(np.linalg.norm(rig.fixed[n].project(p)[:2]-pix)
              for n,pix in zip(('left','right'),centers,strict=True))
    return (p.tolist(),float(error))


def expose(a,cam,rig,stride,lo,hi,ready,c,row):
    a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed'])
    eye=stock.Vision(rig,a.control_dt,raw=True)
    eye.eye=stock.LearnedOptics(eye.eye,OPTIC)
    original=eye.eye.tracker.detector
    seen=[]
    def observed_sighting(rgb,predicted):
        result=original(rgb,predicted)
        seen.append(None if result is None else dict(center=result.center.tolist(),
                    radius=result.radius,clipped=result.clipped,area=result.area))
        return result
    eye.eye.tracker.detector=observed_sighting
    h=hashlib.sha256(); exposures=[]; states=[]; enc=[]; gates=[]
    ik=BladeIK(a); sent=np.asarray(ready).copy()
    clock=SimpleNamespace(body_model=None,previous=None,bounced=False,twin=SimpleNamespace(control_dt=a.control_dt))
    active=False;last=-999;back=0;begin=process_time()
    search_ticks={v['tick'] for v in row['searches'] if 'p' in v}
    for t,u in enumerate(row['actions']):
        q=a.joints.copy(); frames=None
        seen.clear()
        if t%2==0:
            frames=cam.capture()
            if tuple(frames)!=('left','right') or any(p.shape!=(288,384,3) for p in frames.values()):
                raise ValueError('Wrong stock stereo streams or shape')
            for frame in frames.values():
                h.update(np.ascontiguousarray(frame).data)
        x=stock.observed(eye,t,frames,q)
        OpticalClinic.observe(clock,t,eye.eye,q,sent.copy())
        estimate=eye.eye.latest
        if t in search_ticks and estimate is not None:
            # OpticalPlanner._refresh does this on a search synchronization.
            # The archived public search clock replaces search, not observation.
            clock.bounced |= bool(estimate.bounced and estimate.advance(t*a.control_dt)[0][1]<.1)
        if x is not None and x[1]>.08 and t-last>=28:
            active=False
        if x is not None and x[4]>.9:
            back+=1
            if back>=2:
                active=False
        elif x is not None and x[4]<-.9:
            back=0
            if not active and t-last>=28 and x[1]<-.66 and x[1]>-1.50:
                gates.append(t);active=True;last=t
        states.append([t,None if x is None else x.tolist(),bool(clock.bounced),
                       None if estimate is None else estimate.time])
        enc.append([t,*q.tolist(),*ik.pose(q[:5])[0].tolist()])
        if frames is not None:
            p,err=stereo_selected(seen,rig)
            exposures.append(dict(tick=t,views=list(seen),point=p,reprojection_px=err))
        sent=np.clip(sent+np.asarray(u)*stride,lo,hi)
        a.exchange(u,stock.FAR_COMMAND)
    observed=[(s['tick'],states[s['tick']][1],states[s['tick']][2]) for s in row['searches'] if 'p' in s]
    found=0; missing=0; diff=0.; mismatches=[]
    for s, (tick,x,b) in zip((v for v in row['searches'] if 'p' in v),observed,strict=True):
        if x is None:
            missing+=1
            mismatches.append(dict(tick=tick,archived=s['p'],replayed=None))
            continue
        err=float(np.max(abs(np.asarray(x[:3])-s['p'])))
        diff=max(diff,err)
        if list(x[:3])==s['p'] and b==s['bounced']:
            found+=1
        else:
            mismatches.append(dict(tick=tick,archived=s['p'],replayed=x[:3],p_difference=err,
                                   archived_bounced=s['bounced'],replayed_bounced=b))
    if (digest_json(a.events)!=digest_json(row['events'])
        or digest_json(a.point_placements())!=digest_json(row['placements'])
        or digest_json(audit(a.events,opening_side=1))!=digest_json(row['score'])):
        raise ValueError('Original entire event, placements or independent score did not replay')
    expected=list(range(0,len(row['actions']),2))
    if [v['tick'] for v in exposures]!=expected or any(len(r['views'])!=2 for r in exposures):
        raise ValueError('Not the original exposure clocks/detector stream')
    return dict(event_sha256=digest_json(a.events),placement_sha256=digest_json(a.point_placements()),
               actions_sha256=digest_json(row['actions']),same_events_placements_score=True,
               physical_controls=len(row['actions']),camera_type=type(cam).__name__,
               hardware=getattr(cam,'hardware',None),renderer_fallback=getattr(cam,'fallback',None),
               original_search_clocks=len(observed),exact_original_search_outputs=found,
               search_p_max_abs_error_m=diff,unavailable_search_outputs=missing,
               search_mismatches=mismatches,stereo_exposures=exposures,raw_replay_frames_sha256=h.hexdigest(),
               public_estimate=states,encoder_blade=enc,gates=gates,cpu_s=process_time()-begin)


def matched_aux(v,d):
    x={t:p for t,p,_,_ in d['public_estimate']}
    path,key,field=COMPARE[v['source']]
    a=_read(path)[key]
    both=0;exact=0;largest=0.;availability=0
    for row in a:
        p=row[field]; q=x[row['tick']]
        if p is None or q is None:
            availability+=int(p is not q)
            continue
        both+=1
        exact+=int(q==p)
        largest=max(largest,float(np.max(abs(np.asarray(p)-q))))
    return dict(source=str(path),shared_clocks=len(a),both_estimates=both,exact_six_vector=exact,
                max_abs_pv_error=largest,availability_mismatches=availability)


def capture():
    p=seal()
    for label,file in SOURCES.items():
        todo=[v for v in p['roster'] if v['source']==label and not (ROOT/(key(v)+'.json.gz')).exists()]
        if not todo:
            continue
        d=_read(file);ready=d['ready']
        with enabled(),fast_bounce.enabled(),stock.centered(ready),closing(opponent.arena()) as a:
            cam,rig,stride,lo,hi=stock.resources(a)
            with closing(cam):
                for v in todo:
                    i=v['i']; row=d['rows'][i]
                    got=expose(a,cam,rig,stride,lo,hi,ready,d['cards'][i],row)
                    got.update(source=v,plan_sha256=_hash(PLAN),
                               earlier_aux=matched_aux(v,got) if label in COMPARE else None)
                    _write(ROOT/(key(v)+'.json.gz'),got)
                    print(key(v),len(got['stereo_exposures']),got['exact_original_search_outputs'],
                          got['original_search_clocks'],len(got['gates']),round(got['cpu_s'],2),flush=True)


def scene(bank,gate,following):
    lo=gate-19; hi=min(gate+45,following-3)
    x=[[v['tick'],*v['point']] for v in bank['stereo_exposures'] if lo<=v['tick']<=hi
       and v['point'] is not None and v['reprojection_px']<=1.8
       and .63<v['point'][2]<1.58 and abs(v['point'][0])<.85]
    return dict(gate=gate,stereo=x,encoders=[v for v in bank['encoder_blade'] if lo<=v[0]<=hi])


def compact_observer(d):
    """Fixed low-order, moving-body deflection readout. No native inputs."""
    x=np.asarray(d['stereo'],float).reshape(-1,4)
    arm=np.asarray(d['encoders'],float).reshape(-1,10)
    if len(x)<5:
        return dict(kind='unresolved',reason='fewer_than_five_actor_selected_stereo')
    times=x[:,0]*DT;p=x[:,1:]
    fits=[];through=[]
    for k in range(3,len(x)-1):
        if not d['gate']-2 <= x[k,0] <= d['gate']+33 or times[k]-times[k-1]>.101:
            continue
        i=np.arange(max(0,k-4),k)
        j=np.arange(k,min(len(x),k+4))
        if len(j)>2:
            breaks=np.flatnonzero(np.diff(times[j])>.070)
            if len(breaks):
                j=j[:breaks[0]+1]
        if len(j)<2 or np.max(np.diff(times[i]))>.070 or np.max(np.diff(times[j]))>.070:
            continue
        if not (p[i[-1],1]<-.65 and np.all(p[i,2]>.784) and np.all(np.diff(p[i,1])<0)):
            continue
        zero=times[i[-1]];u=times[i]-zero
        acc=prior_echo.acceleration(prior_echo.velocity(times[i],p[i]))
        pr,vi=prior_echo.linear(u,p[i]-.5*u[:,None]**2*acc)
        def pred(seconds):
            s=np.asarray(seconds)-zero
            return pr+s[...,None]*vi+.5*s[...,None]**2*acc
        pre_rms=float(np.sqrt(np.mean(np.sum((pred(times[i])-p[i])**2,axis=1))))
        if pre_rms>.006 or vi[1]>-.90:
            continue
        error=np.linalg.norm(p[j]-pred(times[j]),axis=1)
        if min(error[:2])<.017:
            if np.max(error)<.017 and len(j)>=3 and p[j[-1],1]<-1.68:
                through.append(dict(rms_m=pre_rms,last_s=float(times[j[-1]]),tail=len(j)))
            continue
        ao=prior_echo.acceleration(prior_echo.velocity(times[j],p[j]))
        for cut in np.linspace(zero-.004,times[j[0]]-.0015,23):
            center=pred(cut)
            close=np.array([np.interp(cut,arm[:,0]*DT,arm[:,m]) for m in range(7,10)])
            gap=float(np.linalg.norm(center-close))
            if gap>.127 or center[2]<.800 or center[1]>-.65:
                continue
            post=times[j]-cut
            v=(post@(p[j]-center-.5*post[:,None]**2*ao))/(post@post)
            rms=float(np.sqrt(np.mean(np.sum((center+post[:,None]*v+.5*post[:,None]**2*ao-p[j])**2,axis=1))))
            vin=vi+(cut-zero)*acc
            if rms>.012 or np.linalg.norm(v-vin)<.70 or np.linalg.norm(v)>12.:
                continue
            got=dict(time_s=float(cut),available_s=float(times[j[-1]]),outbound=v.tolist(),
                     incoming=vin.tolist(),body_gap_m=gap,rms_m=rms,pre_rms_m=pre_rms,
                     pre_photos=len(i),post_photos=len(j),before_ticks=x[i,0].astype(int).tolist(),
                     after_ticks=x[j,0].astype(int).tolist())
            fits.append((rms+.012*gap+pre_rms*.55,got))
    if fits:
        score,best=min(fits,key=lambda q:q[0])
        near=np.array([q['outbound'] for u,q in fits if u<=score+.0022 and abs(q['time_s']-best['time_s'])<=2*DT])
        return dict(kind='observed_deflection',outbound_interval=[near.min(0).tolist(),near.max(0).tolist()],**best)
    if through:
        return dict(kind='observed_through_flight',**min(through,key=lambda x:x['rms_m']))
    return dict(kind='unresolved',reason='no_supported_optical_break_or_through_flight')


def classify(b):
    trials=[]
    g=b['gates']
    for j,k in enumerate(g):
        here=scene(b,k,g[j+1] if j+1<len(g) else 10**9)
        old=echo.observe(here)
        got=compact_observer(here)
        trials.append(dict(gate=k,observer=got,prior_scout_observer=old,actual_stereo_pairs=len(here['stereo'])))
    return trials


def grade(r,o,observations):
    a=o['far_contact']['time'];bounce=o['near_bounce']['time']
    stop=next((q['far_contact']['time'] for q in r['placements']['delivered'] if q['leg']>o['leg']),
              r['events'][-1]['time']+.001)
    pool=[v for v in observations if a<=v['gate']*DT<stop]
    dep=earlier.outgoing(r['events'],o)
    result=dict(leg=o['leg'],sector=o['selected_sector'],physical_paid=o['near_landed'],physical_touch=bool(o['near_contact']),
                physical_outgoing=None if dep is None else dep['velocity'],bounce_s=bounce,
                hit_s=o['near_contact']['time'] if o['near_contact'] else None,
                separation_s=dep['time'] if dep is not None else None,
                incoming_sha256=earlier.incoming(r['events'],o),public_gates=pool)
    for name in ('observer','prior_scout_observer'):
        observations=[g[name] for g in pool]
        opt=next((m for m in observations if m['kind']=='observed_deflection'),None)
        if opt is not None:
            match='optical_deflection_no_physical_touch' if dep is None else (
                'timed_deflection' if abs(opt['time_s']-dep['time'])<.050 else 'optical_deflection_wrong_clock')
            score=dict(label=match,observed=opt)
            if dep is not None:
                error=np.asarray(opt['outbound'])-dep['velocity']
                score.update(error_mps=error.tolist(),norm_error_mps=float(np.linalg.norm(error)),
                    direction_y_matches=(opt['outbound'][1]>0)==(dep['velocity'][1]>0),
                    lead_after_actual_separation_s=opt['available_s']-dep['time'])
        else:
            ispass=any(x['kind']=='observed_through_flight' for x in observations)
            score=dict(label='optical_through_flight' if ispass else 'censored',
                       reasons=[x.get('reason') for x in observations] if observations else ['no_causal_optical_gate'])
        result[name]=score
    return result


def report():
    p=seal(); results=[]; docs={k:_read(f) for k,f in SOURCES.items()}
    for v in p['roster']:
        path=ROOT/(key(v)+'.json.gz')
        b=_read(path)
        if b['plan_sha256']!=_hash(PLAN):
            raise ValueError('Mixed sealed replays')
        r=docs[v['source']]['rows'][v['i']]
        obs=classify(b)
        dvr=r['placements']['delivered'];labels=[]
        # Physical receipts attach only after purely optical episode selection and fitting ended.
        for name, legs in v['assigned'].items():
            for leg in legs if isinstance(legs,list) else [legs]:
                if leg is not None:
                    labels.append(dict(scope=name,**grade(r,dvr[leg],obs)))
        results.append(dict(source=v,receipt_sha256=_hash(path),parity={k:x for k,x in b.items()
          if k not in ('gates','stereo_exposures','public_estimate','encoder_blade')},labels=labels))
    categories={}
    for name in ('observer','prior_scout_observer'):
        c=Counter()
        for r in results:
            for t in r['labels']:
                group=t['scope']+('/touch' if t['physical_touch'] else '/no_touch')
                c[group+'/'+t[name]['label']]+=1
        categories[name]=dict(c)
    roots={}
    for id in PAIRS:
        pre,post= [next(v['labels'][0] for v in results if v['source']['source']==f'root-{id}-{side}')
                    for side in ('before','after')]
        if pre['incoming_sha256']!=post['incoming_sha256']:
            raise ValueError('Known exact matched root changed')
        roots[id]={}
        for name in ('observer','prior_scout_observer'):
            cols=[q[name] for q in (pre,post)]
            if any(q['label']!='timed_deflection' for q in cols):
                roots[id][name]=dict(labels=[q['label'] for q in cols])
                continue
            e,f=[q['observed'] for q in cols]
            ob=np.asarray(f['outbound'])-e['outbound']
            truth=np.asarray(post['physical_outgoing'])-pre['physical_outgoing']
            a,b=e['outbound_interval'],f['outbound_interval']
            gaps=np.maximum(np.asarray(a[0])-b[1],np.asarray(b[0])-a[1])
            roots[id][name]=dict(estimated_delta=ob.tolist(),native_audit_delta=truth.tolist(),
                  axis_odds_agree=(ob*truth>0).tolist(),separated_optical_axis_margin_mps=gaps.tolist())
    _write(ROOT/'results.json',dict(plan_sha256=_hash(PLAN),runs=results,readout_counts=categories,roots=roots))
    print(categories,roots,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','capture','report'))
    {'seal':seal,'capture':capture,'report':report}[p.parse_args().stage]()
