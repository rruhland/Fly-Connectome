"""Physical pixel/cost preflight and held old-tape qualification of real public-gaze stereo."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt546_public_roi as ROI
from . import tt537_dense_streaks as court
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

V=ROI.V
ROOT=Path('artifacts/tt546_public_roi')
PLAN=ROOT/'protocol.json'


class Full:
    def __init__(self,camera):self.camera=camera;self.last_frame=None;self.cpu_s=0.;self.wall_s=0.;self.calls=0
    def capture(self):
        cpu,wall=process_time(),perf_counter();self.last_frame=self.camera.capture()
        self.cpu_s+=process_time()-cpu;self.wall_s+=perf_counter()-wall;self.calls+=1
        return self.last_frame


def seal():
    if PLAN.exists():return check()
    p=V.seal();i,c=next((i,c) for i,c in enumerate(p['live_pilot']) if c['id']==9899)
    pre=V.filename('live','dense',i)
    paths=[Path(__file__),Path(ROI.__file__),Path(ROI.__file__).with_name('tt546_roi_pixels.cpp'),
           Path(V.__file__),V.PLAN,pre,V.CAM_CHECKPOINT,Path(court.__file__),
           *[V.filename('audit','dense',i) for i in range(8)]]
    result=dict(schema='tt546_public_history_stencil_roi_real_stereo_v1',core=1,niceness=8,
        preflight=dict(source=str(pre),id=9899,controls=128),held=p['optical_audit'],
        actual_control=[q for ident in (9899,7754) for q in p['live_pilot'] if q['id']==ident],
        pins={str(f):_hash(f) for f in paths},roi_size=[ROI.WIDTH,ROI.HEIGHT],
        quality=dict(max_age_s=ROI.MAX_AGE,max_rms=ROI.MAX_RMS,max_depth_sigma_m=ROI.MAX_DEPTH_SIGMA),
        gaze='Only previous accepted public six-axis optical packet and its public fit quality/time. '
             'Advance position linearly from previous control, project through existing calibrated fixed cameras. '
             'No native ball/body coordinate, target, seed, width, future RGB or scoring input.',
        raster='Original full viewport/projection, native stencil restricts current fragments and readback to160x128 '
               'rectangle per eye. Copy original cached static RGB/depth composite inside; mask outside as unobserved. '
               'Cold, stale, poor-fit or offscreen prior goes directly to full original stereo; missing/clipped/ROI-edge '
               'orange component reacquires full actual images at same physical clock, charging both captures.',
        type='Narrow-image sensor, not full-frame byte-exact backend. Verify original pixels inside supported ROI '
             'and recovered public detector moments. Every60Hz stereo slot captures real pixels; neither tracker '
             'changes its learned30Hz checkpoint or own true30Hz exposure cadence.',
        preflight_gate='All inside-ROI RGB and every full fallback RGB exactly match actual concurrent full image; '
                       '>=20 supported ROI clocks and mean effective cameraCPU at most75%of full. '
                       'No size/quality/calibration search after failure.',
        held_gate='All8 fixed TT536 optical trajectories, independent of9899 preflight. Own ROI optical history '
                  'drives subsequent gaze, source signed actions hold actual physical trajectory. Full reference '
                  'and ROI capture current real scene separately at each clock. Original full RGB/actions/events '
                  'must match old audit. Native truth only after both readouts for offline evaluation. Need>=80 '
                  'reference-valid near clocks in>=4sources; retain>=99%near and>=95%immediate-postbounce support; '
                  'mean position increase<=.5mm,p90<=1mm,mean velocity increase<=.05m/s in both regions; '
                  'effective paired cameraCPU saving>=25%. No new fit or threshold sweep.',
        actual_if_pass='Run both original full dense and ROI dense from the two preassigned actual old9899wide '
                       'and7754compact starts. Current actual pixels control unchanged TT503/TT478, no forced actions. '
                       'Per-clock CPU/wall/ready deadline overruns and actual returns. These are engineering '
                       'old-source checks, not fresh performance qualification. No hidden score timing gate.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,result);return result


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT546 input changed:{f}')
    return p


def packet(x):return None if x is None else np.asarray(x).tolist()


def simulate(source,limit=None):
    a,res=V.M.WORLD[0];wide,rig,stride,lo,hi=res
    a.launch(source['shot'],card=source['card']);a.partner.reset(seed=source['card']['seed'])
    full_camera=Full(wide)
    baseline=V.Interleaved(deepcopy(rig),a.control_dt,True)
    sensor=ROI.Observer(deepcopy(rig),a.control_dt,wide)
    rows=[];inside_bytes=0;crop_rgb_exact=True;detector_equal=0;detector_comparisons=0
    wall,cpu=perf_counter(),process_time();commands=source['actions'];N=len(commands) if limit is None else min(limit,len(commands))
    with patch.object(V.M.C.core,'draw',V.C.plan.DRAW),V.C.NEAR.local.partner.enabled([]):
        for t in range(N):
            q=a.joints.copy()
            if t%2:
                _,new,used,_,_=sensor.step(t,wide,q)
                _,old,_,_,_=baseline.step(t,full_camera,q)
            else:
                _,old,_,_,_=baseline.step(t,full_camera,q)
                _,new,used,_,_=sensor.step(t,wide,q)
            refs=full_camera.last_frame;image=sensor.camera.last_frame;regions=sensor.camera.last_regions
            if regions is None:
                if any(not np.array_equal(refs[name],image[name]) for name in ('left','right')):
                    raise ValueError('Original full reacquisition pixels differ')
            else:
                for name,(left,top,w,h) in zip(('left','right'),regions,strict=True):
                    A=refs[name][top:top+h,left:left+w];B=image[name][top:top+h,left:left+w]
                    if not np.array_equal(A,B):
                        _write(ROOT/'roi-pixel-mismatch.json',dict(t=t,eye=name,
                            changed=int(np.count_nonzero(A!=B)),max_error=int(np.max(abs(A.astype(int)-B)))))
                        raise ValueError('Original projection ROI pixels changed')
                    inside_bytes+=A.nbytes
                    s1,s2=[ROI.native_ball_pixels(v[name]) for v in (refs,image)]
                    detector_comparisons+=1
                    detector_equal+=bool(s1 is not None and s2 is not None and
                        np.array_equal(s1.center,s2.center) and s1.radius==s2.radius and
                        s1.clipped==s2.clipped and s1.area==s2.area)
            # Truth is evaluator-only and is sampled AFTER both public readers.
            truth=np.r_[a.ball.copy(),a.velocity.copy()]
            rows.append(dict(t=t,reference=packet(old),roi=packet(new),odd_used=bool(used),
                             native_evaluation_only=truth.tolist()))
            _,_,done,cap,_=a.exchange(np.asarray(commands[t]),V.MP.FAR_COMMAND)
            if done or cap:break
    events=list(a.events);pl=a.point_placements()
    if limit is None:
        if digest_json(events)!=digest_json(source['events']) or digest_json(pl)!=digest_json(source['placements']):
            raise ValueError('Fixed old physical trajectory changed')
        if baseline.K.hexdigest()!=source['archived_even_rgb_digest'] or baseline.K_odd.hexdigest()!=source['odd_rgb_digest']:
            raise ValueError('Full reference RGB changed against original physical receipt')
    for r in rows:
        near=[e for e in events if e['kind']=='bounce' and e['side']==1 and e['time']<=r['t']/60.+1.e-9]
        r['post_bounce_25ms']=bool(near and r['t']/60.-near[-1]['time']<=.025)
    return dict(id=source['id'],rows=rows,events=events,placements=pl,actual_controls=len(rows),
        all_inside_rgb_exact=crop_rgb_exact,inside_channel_bytes=inside_bytes,
        detector_comparisons=detector_comparisons,detectors_equal=detector_equal,
        camera_counts=dict(sensor.camera.count),camera_rows=sensor.camera.rows,
        camera_cpu_s=sum(r['cpu_s'] for r in sensor.camera.rows),full_camera_cpu_s=full_camera.cpu_s,
        full_camera_wall_s=full_camera.wall_s,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        full_even_rgb_sha256=baseline.K.hexdigest(),full_odd_rgb_sha256=baseline.K_odd.hexdigest(),
        roi_even_rgb_sha256=sensor.K.hexdigest(),roi_odd_rgb_sha256=sensor.K_odd.hexdigest())


def preflight(p):
    source=_read(Path(p['preflight']['source']))
    r=simulate(source,p['preflight']['controls']);ratio=r['camera_cpu_s']/r['full_camera_cpu_s']
    go=r['all_inside_rgb_exact'] and r['camera_counts'].get('roi_used',0)>=20 and ratio<=.75
    _write(ROOT/'preflight.json.gz',dict(protocol_sha256=_hash(PLAN),result=r,ratio=ratio,advance=go))
    print('TT546 paired pixel/cost',r['camera_counts'],r['inside_channel_bytes'],
          r['detectors_equal'],r['detector_comparisons'],ratio,'gate',go,flush=True)
    return go


def metrics(R):
    groups={}
    for name,condition in [('near',lambda z:True),('post_bounce',lambda z:z['post_bounce_25ms'])]:
        S=[(r['id'],z) for r in R for z in r['rows'] if -1.64<z['native_evaluation_only'][1]<-.50
            and z['native_evaluation_only'][4]<-1.10 and z['native_evaluation_only'][2]>.74 and condition(z)]
        ref=[(i,z) for i,z in S if z['reference'] is not None]
        paired=[(i,z) for i,z in ref if z['roi'] is not None]
        out={}
        for role in ('reference','roi'):
            err=np.asarray([np.asarray(z[role])-z['native_evaluation_only'] for _,z in paired])
            out[role]=dict(position_mean_mm=float(np.linalg.norm(err[:,:3],axis=1).mean()*1000),
                position_p90_mm=float(np.quantile(np.linalg.norm(err[:,:3],axis=1),.9)*1000),
                velocity_mean_mps=float(np.linalg.norm(err[:,3:],axis=1).mean())) if len(err) else None
        groups[name]=dict(reference_valid=len(ref),paired=len(paired),sources=len({i for i,_ in paired}),
                         retained=0. if not ref else len(paired)/len(ref),metrics=out)
    valid=True
    for name,min_coverage in [('near',.99),('post_bounce',.95)]:
        x=groups[name];a=x['metrics']['reference'];b=x['metrics']['roi']
        valid &= bool(a and b and x['retained']>=min_coverage and
            b['position_mean_mm']<=a['position_mean_mm']+.5 and b['position_p90_mm']<=a['position_p90_mm']+1.
            and b['velocity_mean_mps']<=a['velocity_mean_mps']+.05)
    ratio=sum(r['camera_cpu_s'] for r in R)/sum(r['full_camera_cpu_s'] for r in R)
    gate=valid and groups['near']['paired']>=80 and groups['near']['sources']>=4 and ratio<=.75
    return dict(groups=groups,camera_cpu_ratio=ratio,advance=bool(gate),sources=len(R),
        counters={k:sum(r['camera_counts'].get(k,0) for r in R) for k in
                  ('scheduled_stereo','roi_exposures','roi_used','direct_full','reacquired_full')},
        inside_channel_bytes=sum(r['inside_channel_bytes'] for r in R),
        detectors_equal=sum(r['detectors_equal'] for r in R),
        detector_comparisons=sum(r['detector_comparisons'] for r in R))


def held(p):
    if not _read(ROOT/'preflight.json.gz')['advance']:raise ValueError('Pixel/cost preflight failed')
    results=[]
    for i,c in enumerate(p['held']):
        f=ROOT/f'held-{i:02d}.json.gz'
        if not f.exists():
            r=simulate(_read(V.filename('audit','dense',i)));_write(f,r)
            print('TT546 held',i,c['id'],r['camera_counts'],flush=True)
        results.append(_read(f))
    m=metrics(results);m['protocol_sha256']=_hash(PLAN);_write(ROOT/'held-results.json',m)
    print('TT546 optical gate',m,flush=True)


def native(stage):
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();V.C.worker([p['core']]);ROI.kernel()
    if stage=='preflight':preflight(p)
    else:held(p)
    _write(ROOT/f'{stage}-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','preflight','held'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),[(c['id'],c['width']) for c in p['held']],p['actual_control'],flush=True)
    else:native(args.stage)
