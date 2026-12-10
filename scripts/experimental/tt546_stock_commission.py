"""Commission the same ROI camera on an archived long original 30 Hz TT503 point."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt546_actual_points as dense
from . import tt546_install as adapter
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S=dense.S
ROOT=S.ROOT/'stock-30hz'
PLAN=ROOT/'protocol.json'


def seal():
    if PLAN.exists():return check()
    r=_read(dense.ROOT/'results.json')
    if r['cpu_saved_fraction']<=.20 or r['wall_saved_fraction']<=.20:
        raise ValueError('Dense end-to-end did not establish material savings')
    W=next(w for w in _read(S.V.C.CORPUS)['rows'] if w['key']=='stock/3379')
    paths=[Path(__file__),Path(adapter.__file__),dense.PLAN,dense.ROOT/'results.json',
           S.V.C.CORPUS,S.PLAN,Path(S.ROI.__file__),Path(S.ROI.__file__).with_name('tt546_roi_pixels.cpp')]
    p=dict(schema='tt546_original30hz_long_stock_commission_v1',id=3379,expected_legal=W['score'],
        pins={str(f):_hash(f) for f in paths},core=1,niceness=8,roles=['full','roi'],
        scope='Already archived actual3379 original TT503 full point, all original TT478 deliveries. '
              'Original one30Hz tracker/control60Hz, same retained heads. No extra odd photos. '
              'Both roles freely control real current images. Full must exactly reproduce entire source '
              'signed commands/events/placements; then compare ROI, including all public packets and '
              'cold/warm/fallback captureCPU, full controlCPU/wall and deadline quantiles. '
              'This is cost/parity commissioning, not a fresh skill trial.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT54630Hz source changed:{f}')
    return p


def point(w,role):
    a,res=S.V.M.WORLD[0];wide,rig,stride,lo,hi=res
    a.launch(w['shot'],card=w['card']);a.partner.reset(seed=w['card']['seed'])
    normal=S.Full(wide)
    with adapter.installed(enabled=role=='roi',wide=wide) as created:
        sense=S.V.Interleaved(rig,a.control_dt,False)
        if bool(created)!=(role=='roi'):raise ValueError('Installer did not preserve enabled/disabled construction')
    actor=S.V.C.servo.phase.Player('phased');ref=np.asarray(_read(S.V.C.NEAR.source.PLAN)['ready']).copy()
    actions=[];public=[];timing=[];wall,cpu=perf_counter(),process_time()
    with patch.object(S.V.M.C.core,'draw',S.V.C.plan.DRAW),S.V.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            start,clock=process_time(),perf_counter();q=a.joints.copy()
            r=sense.step(t,normal,q);x=r[1]
            u=actor.command(x,q,ref,stride,lo,hi);ready,ready_wall=process_time(),perf_counter()
            _,_,done,cap,_=a.exchange(u,S.V.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            timing.append([process_time()-start,perf_counter()-clock,ready-start,ready_wall-clock])
            actions.append(u.tolist());public.append(dense.log(r,t))
            if done or cap:break
    events=list(a.events);pl=a.point_placements()
    if role=='full' and any(digest_json(v)!=digest_json(w[k]) for k,v in
        [('actions',actions),('events',events),('placements',pl)]):raise ValueError('Original30Hz stock differs from archived source')
    score=S.court.match.PointCounter(0);score.observe(events);settled=score.finish()
    camera_rows=sense.camera.rows if role=='roi' else []
    out=dict(role=role,actions=actions,events=events,placements=pl,public=public,timing=timing,
        card=w['card'],shot=w['shot'],captures=dict(sense.count),**settled,
        even_rgb_sha256=sense.K.hexdigest(),odd_rgb_sha256=sense.K_odd.hexdigest(),
        sensor_cpu_s=sum(z[0] for r in sense.latencies.values() for z in r),
        sensor_wall_s=sum(z[1] for r in sense.latencies.values() for z in r),
        camera_cpu_s=sum(r['cpu_s'] for r in camera_rows) if role=='roi' else normal.cpu_s,
        camera_wall_s=sum(r['wall_s'] for r in camera_rows) if role=='roi' else normal.wall_s,
        camera_counts=dict(sense.camera.count) if role=='roi' else dict(scheduled_stereo=normal.calls),
        camera_rows=camera_rows,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall)
    return S.V.C.servo.util.normalize(out)


def summary(p):
    A,B=[_read(ROOT/f'{role}.json.gz') for role in ('full','roi')]
    exact={k:digest_json(A[k])==digest_json(B[k]) for k in ('actions','events','placements','public')}
    metrics={}
    for role,r in [('full',A),('roi',B)]:
        t=np.asarray(r['timing']);N=len(t);slots=r['camera_counts']['scheduled_stereo']
        def stat(v):return dict(mean_ms=float(np.mean(v)*1000),
            quantile_ms={str(q):float(np.quantile(v,q)*1000) for q in (.5,.9,.95,.99)},
            overrun_fraction=float(np.mean(v>1./60)))
        metrics[role]=dict(controls=N,actual_legal=r['closing_count'],cpu=stat(t[:,0]),wall=stat(t[:,1]),
            camera_cpu_ms_per_exposure=1000*r['camera_cpu_s']/slots,
            camera_cpu_ms_per_control=1000*r['camera_cpu_s']/N,
            sensor_cpu_ms_per_control=1000*r['sensor_cpu_s']/N,
            scheduled_stereo=slots,camera_counts=r['camera_counts'])
        if role=='roi':
            x=r['camera_rows']
            metrics[role]['cold_uncertain_reacquisition_cpu_s']=sum(z['cpu_s'] for z in x if not z['cropped'])
            metrics[role]['accepted_roi_cpu_s']=sum(z['cpu_s'] for z in x if z['cropped'])
    out=dict(protocol_sha256=_hash(PLAN),exact=exact,metrics=metrics,
        cpu_saved_fraction=1-metrics['roi']['cpu']['mean_ms']/metrics['full']['cpu']['mean_ms'],
        wall_saved_fraction=1-metrics['roi']['wall']['mean_ms']/metrics['full']['wall']['mean_ms'],
        new_performance_draws=0)
    _write(ROOT/'results.json',out);print(out,flush=True)


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();S.V.C.worker([p['core']]);S.ROI.kernel()
    _write(ROOT/'initialization.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))
    w=next(w for w in _read(S.V.C.CORPUS)['rows'] if w['key']=='stock/3379')
    original=S.V.Interleaved
    with adapter.installed(enabled=False):
        if S.V.Interleaved is not original:raise ValueError('Disabled installer changed original constructor')
    for role in p['roles']:
        f=ROOT/f'{role}.json.gz'
        if not f.exists():
            r=point(w,role);_write(f,r)
            print('TT54630Hz',role,r['closing_count'],len(r['actions']),r['cpu_s'],r['wall_s'],r['camera_counts'],flush=True)
    summary(p);_write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),p['id'],p['expected_legal'])
    elif args.stage=='native':native()
    else:summary(check())
