"""Actual direct-control and deadline test after the old-tape ROI optical gate."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt546_roi_course as S
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=S.ROOT/'actual'
PLAN=ROOT/'protocol.json'
ORIGINAL=S.V.Interleaved


def log(result,t):
    b,x,u,age,alt=result
    return dict(t=t,base=S.packet(b),used=S.packet(x),odd_used=bool(u),base_age=age,odd_age=alt)


class Full(ORIGINAL):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.public_rows=[]
    def step(self,t,cam,q):
        r=super().step(t,cam,q);self.public_rows.append(log(r,t));return r


class Cropped(S.ROI.Observer):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.public_rows=[]
    def step(self,t,cam,q):
        r=super().step(t,cam,q);self.public_rows.append(log(r,t));return r


def seal():
    if PLAN.exists():return check()
    p=S.check()
    if not _read(S.ROOT/'held-results.json')['advance']:raise ValueError('Held optical gate did not pass')
    paths=[Path(__file__),S.PLAN,S.ROOT/'held-results.json',Path(S.ROI.__file__),
           Path(S.ROI.__file__).with_name('tt546_roi_pixels.cpp')]
    q=dict(schema='tt546_actual_roi_vs_full_dense_points_v1',cases=p['actual_control'],
        core=1,niceness=8,pins={str(f):_hash(f) for f in paths},
        order=['full','roi','roi','full'],
        scope='Two already assigned old-source9899wide and7754compact actual complete first points. '
              'Both roles freely act from actual current images, unchanged TT503/TT478 and original native cap. '
              'No forced actions, near simulator, scoring/receipt gate or new weight. Known sources are '
              'engineering checks, not fresh performance qualification.',
        output='All per-clock CPU/wall and ready latency; mean,p50,p90,p95,p99 and16.67ms overruns. '
               'ROI camera time includes precheck and all same-clock full reacquisitions. Actual photograph '
               'counts distinguish scheduled slots from additional reacquisition exposures. Full reference '
               'must exactly reproduce the old full dense actions/events/placements/RGB before comparison.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,q);return q


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT546 actual source changed:{f}')
    return p


def run_one(c,role):
    oldp=S.V.seal();i=next(i for i,x in enumerate(oldp['live_pilot']) if x['id']==c['id'])
    old=_read(S.V.filename('live','dense',i));seen=[];wide=S.V.M.WORLD[0][1][0]
    def build(rig,dt,dense):
        if not dense:raise ValueError('Unexpected non-dense source role')
        sense=Cropped(rig,dt,wide) if role=='roi' else Full(rig,dt,True)
        seen.append(sense);return sense
    with patch.object(S.V,'Interleaved',build):
        row=S.court.point('dense',old['card'],old['shot'],0,0)
    if len(seen)!=1:raise ValueError('Unexpected sensor lifecycle')
    sense=seen[0]
    if role=='full':
        for k in ('actions','events','placements'):
            if digest_json(row[k])!=digest_json(old[k]):raise ValueError(f'Full ordinary control changed:{k}')
        if (sense.K.hexdigest()!=old['archived_even_rgb_digest'] or sense.K_odd.hexdigest()!=old['odd_rgb_digest']):
            raise ValueError('Full reference RGB changed')
    row.update(role=role,source_case=c,public=sense.public_rows,
        even_rgb_sha256=sense.K.hexdigest(),odd_rgb_sha256=sense.K_odd.hexdigest(),
        sensor_cpu_s=sum(z[0] for r in sense.latencies.values() for z in r),
        sensor_wall_s=sum(z[1] for r in sense.latencies.values() for z in r))
    if role=='roi':
        row.update(camera_rows=sense.camera.rows,camera_counts=dict(sense.camera.count),
                   camera_cpu_s=sum(z['cpu_s'] for z in sense.camera.rows),
                   camera_wall_s=sum(z['wall_s'] for z in sense.camera.rows))
    row=S.V.C.servo.util.normalize(row)
    _write(ROOT/f"{c['id']}-{role}.json.gz",row)
    print('TT546 actual',c['id'],role,row['closing_count'],len(row['actions']),
          row['point_cpu_s'],row['point_wall_s'],row.get('camera_counts'),flush=True)


def summary(p):
    rows=[];data={r:[] for r in ('full','roi')}
    for c in p['cases']:
        A,B=[_read(ROOT/f"{c['id']}-{role}.json.gz") for role in ('full','roi')]
        exact={k:digest_json(A[k])==digest_json(B[k]) for k in ('actions','events','placements','public')}
        common=min(len(A['actions']),len(B['actions']))
        first=next((t for t in range(common) if A['actions'][t]!=B['actions'][t]),None)
        rows.append(dict(id=c['id'],width=c['width'],legal=[A['closing_count'],B['closing_count']],
            controls=[len(A['actions']),len(B['actions'])],exact=exact,first_different_command=first))
        data['full'].append(A);data['roi'].append(B)
    metrics={}
    for role,R in data.items():
        T=np.asarray([z for r in R for z in r['timing']]);n=len(T)
        def stats(v):return dict(mean_ms=float(np.mean(v)*1000),
            quantile_ms={str(q):float(np.quantile(v,q)*1000) for q in (.5,.9,.95,.99)},
            over16_67ms=int(sum(v>1./60)),overrun_fraction=float(np.mean(v>1./60)))
        metrics[role]=dict(controls=n,cpu=stats(T[:,0]),wall=stats(T[:,1]),
            ready_cpu=stats(T[:,2]),ready_wall=stats(T[:,3]),
            sensor_cpu_ms_per_control=1000*sum(r['sensor_cpu_s'] for r in R)/n,
            sensor_wall_ms_per_control=1000*sum(r['sensor_wall_s'] for r in R)/n,
            actual_legal=sum(r['closing_count'] for r in R),
            scheduled_stereo=n,extra_reacquisitions=sum(r.get('camera_counts',{}).get('reacquired_full',0) for r in R))
        if role=='roi':
            metrics[role].update(camera_cpu_ms_per_slot=1000*sum(r['camera_cpu_s'] for r in R)/n,
                camera_wall_ms_per_slot=1000*sum(r['camera_wall_s'] for r in R)/n,
                roi_used=sum(r['camera_counts'].get('roi_used',0) for r in R),
                direct_full=sum(r['camera_counts'].get('direct_full',0) for r in R))
    out=dict(protocol_sha256=_hash(PLAN),rows=rows,metrics=metrics,
        cpu_saved_fraction=1-metrics['roi']['cpu']['mean_ms']/metrics['full']['cpu']['mean_ms'],
        wall_saved_fraction=1-metrics['roi']['wall']['mean_ms']/metrics['full']['wall']['mean_ms'],
        all_actual_commands_events_public_exact=all(all(r['exact'].values()) for r in rows),
        new_independent_performance_draws=0)
    _write(ROOT/'results.json',out);print(out,flush=True);return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();S.V.C.worker([p['core']]);S.ROI.kernel()
    for i,c in enumerate(p['cases']):
        for role in (('full','roi') if i==0 else ('roi','full')):
            if not (ROOT/f"{c['id']}-{role}.json.gz").exists():run_one(c,role)
    summary(p);_write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),p['cases'])
    elif args.stage=='native':native()
    else:summary(check())
