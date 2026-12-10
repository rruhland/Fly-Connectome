"""One exact renderer candidate; all real dense stereo exposures and direct actions remain."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt536_interleaved_vision as V
from . import tt537_dense_streaks as court
from . import tt539_wide_cull as backend
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt539_dense_efficiency')
PLAN=ROOT/'protocol.json'
BOUND=1./60


class Observer(V.Interleaved):
    ACTIVE=[]
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rows=[]
        self.ACTIVE.append(self)
    def step(self,t,cam,q):
        b,x,u,age,altage=super().step(t,cam,q)
        self.rows.append(dict(t=t,base=None if b is None else b.tolist(),
            used=None if x is None else x.tolist(),odd_used=u,base_age=age,odd_age=altage))
        return b,x,u,age,altage


def seal():
    if PLAN.exists():return check()
    p=V.seal()
    i,c=next((i,c) for i,c in enumerate(p['live_pilot']) if c['id']==9899)
    archive=V.filename('live','dense',i)
    old=_read(archive)
    paths=(Path(__file__),Path(backend.__file__),Path(V.__file__),Path(court.__file__),
        Path(backend.cull_kernel.__wrapped__.__code__.co_filename),
        Path(backend.cull_kernel.__wrapped__.__code__.co_filename).with_name('tt91_retina_cull.cpp'),
        V.PLAN,archive,Path('artifacts/tt510_court_runtime/comparison.json'))
    p=dict(schema='tt539_exact_wide_frustum_cull_dense_v1',case=c,archive=str(archive),
        core=1,niceness=8,probe_controls=min(128,len(old['actions'])),
        pins={str(f):_hash(f) for f in paths},order=['reference','culled','culled','reference'],
        mechanism='Reuse TT91 conservative native scene-local culling on only PackedStereo dynamic scene. '
            'Same fixed stereo viewports, pixel calibration, raster flags, cached static background, BGRA/depth '
            'readback/composite. No observer/actor/physics/cadence change, no predicted ROI or hidden state to player.',
        first='Actual signed dense prefix128 with two real full stereo captures per state, alternating comparison order. '
            'Every RGB channel must match. Abort before closed-loop repeat on any difference.',
        full='Same known complete TT536 dense9899 point, ABBA complete closed-loop repeats with real60Hz stereo, '
             'unchanged even and odd learned30Hz tracks and actual direct TT503/TT478. Every command, observation, '
             'rawRGB hash, event, placement and capture count must match. No new independent performance claim.',
        timing='Identical process/core/priority and instrumentation. Full per-control CPU/wall, ready latency, '
            'sensor/capture/scene/cull attribution and16.67ms overrun fractions. Warm native compilation outside '
            'repeat timings but initialization charged separately.',
        stop='If probe removes zero geometry, stop cheaply: identical image path plus added work has no speed mechanism. '
             'Otherwise run all4 fixed repeats. No quality/resolution/cadence or geometry-bound sweep.',
        qualification='Only an exact full-control saving>=5%CPU and>=5%wall is an optional future backend. '
            'Report true mean/p95 and missed16.67ms deadlines separately; exactness alone is not speed, '
            'and a small speedup is not automatically real time. Never modify active benchmarks.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT539 frozen source changed: {f}')
    return p


def probe(p,controller):
    old=_read(Path(p['archive']));a=V.M.WORLD[0][0];cam=controller.camera
    card,shot=old['card'],old['shot'];rows=[];digest=sha256();equal_bytes=0
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    with patch.object(V.M.C.core,'draw',V.C.plan.DRAW),V.C.NEAR.local.partner.enabled([]):
        for t in range(p['probe_controls']):
            images={};clock={}
            for enabled in ((False,True) if t%2==0 else (True,False)):
                controller.enabled=enabled
                start,wall=process_time(),perf_counter()
                images[enabled]=cam.capture()
                clock[str(enabled)]=[process_time()-start,perf_counter()-wall]
            for eye in ('left','right'):
                if not np.array_equal(images[False][eye],images[True][eye]):
                    _write(ROOT/'frame-mismatch.json',dict(t=t,eye=eye,
                        changed_channels=int(np.count_nonzero(images[False][eye]!=images[True][eye]))))
                    raise ValueError('Whole-frame exactness failed; do not deploy this raster')
                digest.update(images[False][eye].tobytes());equal_bytes+=images[False][eye].nbytes
            rows.append(dict(t=t,seconds=clock))
            _,_,done,cap,_=a.exchange(np.asarray(old['actions'][t]),V.MP.FAR_COMMAND)
            if done or cap:break
    out=dict(rows=rows,exact_channel_bytes=equal_bytes,frames_per_role=len(rows)*2,
        rgb_sha256=digest.hexdigest(),renderer=controller.statistics(),
        policy_constructed=False,source_actions_actually_issued=len(rows))
    _write(ROOT/'paired-frame-probe.json',out)
    return out


def hash_screen(controller):
    controller.enabled=False
    frames=controller.camera.capture();rows=[];expected=None
    for i in range(64):
        for mode in (('bytes','contiguous') if i%2==0 else ('contiguous','bytes')):
            clock,wall=process_time(),perf_counter();h=sha256()
            for eye in ('left','right'):
                value=frames[eye].tobytes() if mode=='bytes' else np.ascontiguousarray(frames[eye])
                h.update(value)
            elapsed=[process_time()-clock,perf_counter()-wall]
            if expected is None:expected=h.hexdigest()
            if h.hexdigest()!=expected:raise ValueError('Frame flattening changed hash bytes')
            rows.append(dict(mode=mode,seconds=elapsed))
    out=dict(rows=rows,exact_sha256=expected,real_original_stereo_frame=True,new_native_controls=0,
             shape={k:list(v.shape) for k,v in frames.items()},strides={k:list(v.strides) for k,v in frames.items()},
             scope='Audit logging only; original tracker and all actual pixels unchanged. No full optimization installed.')
    _write(ROOT/'hash-copy-screen.json',out)
    return out


def run_point(p,controller,mode,repeat):
    old=_read(Path(p['archive']));controller.enabled=mode=='culled';controller.reset();Observer.ACTIVE=[]
    with patch.object(V,'Interleaved',Observer):
        row=court.point('dense',old['card'],old['shot'],0,0)
    if len(Observer.ACTIVE)!=1:raise ValueError('Unexpected observer lifecycle')
    sense=Observer.ACTIVE[0]
    for k in ('actions','events','placements'):
        if digest_json(row[k])!=digest_json(old[k]):raise ValueError(f'Changed archived dense{k}')
    if sense.K.hexdigest()!=old['archived_even_rgb_digest'] or sense.K_odd.hexdigest()!=old['odd_rgb_digest']:
        raise ValueError('Changed original full dense RGB')
    if row['captures']!=old['captures']:raise ValueError('Exposure cadence/count changed')
    row.update(mode=mode,repeat=repeat,renderer=controller.statistics(),
        optical=sense.rows,even_rgb_sha256=sense.K.hexdigest(),odd_rgb_sha256=sense.K_odd.hexdigest(),
        sensor_cpu_s=sum(r[0] for z in sense.latencies.values() for r in z))
    _write(ROOT/f'{repeat:02d}-{mode}.json.gz',V.C.servo.util.normalize(row))
    print('TT539 full',repeat,mode,len(row['actions']),row['closing_count'],row['point_cpu_s'],
          row['point_wall_s'],row['renderer'],flush=True)
    return row


def summarize(p):
    rows=[_read(ROOT/f'{i:02d}-{mode}.json.gz') for i,mode in enumerate(p['order'])]
    fingerprints={digest_json({k:r[k] for k in ('actions','events','placements','optical','even_rgb_sha256',
                    'odd_rgb_sha256','captures')}) for r in rows}
    if len(fingerprints)!=1:raise ValueError('Matched dense repeats differ')
    result={}
    for mode in ('reference','culled'):
        R=[r for r in rows if r['mode']==mode];T=np.asarray([t for r in R for t in r['timing']]);N=len(T)
        result[mode]=dict(controls=N,mean_cpu_ms=float(T[:,0].mean()*1000),
            mean_wall_ms=float(T[:,1].mean()*1000),p95_cpu_ms=float(np.quantile(T[:,0],.95)*1000),
            p95_wall_ms=float(np.quantile(T[:,1],.95)*1000),cpu_overruns=int(sum(T[:,0]>BOUND)),
            wall_overruns=int(sum(T[:,1]>BOUND)),cpu_overrun_fraction=float(np.mean(T[:,0]>BOUND)),
            wall_overrun_fraction=float(np.mean(T[:,1]>BOUND)),mean_ready_cpu_ms=float(T[:,2].mean()*1000),
            sensor_cpu_ms_per_control=1000*sum(r['sensor_cpu_s'] for r in R)/N,
            capture_cpu_ms_per_control=1000*sum(r['renderer']['capture_cpu_s'] for r in R)/N,
            scene_cpu_ms_per_control=1000*sum(r['renderer']['prepare_cpu_s'] for r in R)/N,
            cull_cpu_ms_per_control=1000*sum(r['renderer']['cull_cpu_s'] for r in R)/N)
    cpu=1-result['culled']['mean_cpu_ms']/result['reference']['mean_cpu_ms']
    wall=1-result['culled']['mean_wall_ms']/result['reference']['mean_wall_ms']
    out=dict(protocol_sha256=_hash(PLAN),exact=True,conditions=result,cpu_saved_fraction=cpu,wall_saved_fraction=wall,
        optional_speedup_qualified=bool(cpu>=.05 and wall>=.05),
        mean_cpu_within16_67ms=result['culled']['mean_cpu_ms']<=BOUND*1000,
        mean_wall_within16_67ms=result['culled']['mean_wall_ms']<=BOUND*1000,
        new_independent_performance_draws=0)
    _write(ROOT/'results.json',out);print(out,flush=True);return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=perf_counter(),process_time();V.C.worker([p['core']]);controller=backend.Controller(V.M.WORLD[0][1][0])
    _write(ROOT/'initialization.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))
    with controller.installed():
        hash_screen(controller)
        controller.reset();r=probe(p,controller)
        if not r['renderer']['removed']:
            _write(ROOT/'results.json',dict(protocol_sha256=_hash(PLAN),exact_probe=True,
                qualification=False,stopped='No geometry outside both conservative fixed-wide frusta; only added work.',
                new_independent_performance_draws=0,probe=r))
        else:
            for i,mode in enumerate(p['order']):run_point(p,controller,mode,i)
            summarize(p)
    _write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':print(_hash(PLAN) if PLAN.exists() else seal())
    elif args.stage=='native':
        cpu,wall=process_time(),perf_counter();success=False
        try:
            native();success=True
        finally:
            f=ROOT/'worker-clock-segments.json';old=_read(f) if f.exists() else dict(segments=[])
            old['segments'].append(dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,success=success))
            _write(f,old)
    else:print(summarize(check()))
