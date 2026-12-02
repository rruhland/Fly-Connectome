"""Serial copy-on-write snapshot worker for exact TT339 action-only endpoints."""
from argparse import ArgumentParser
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter, process_time
import traceback

import numpy as np

from . import tt339_achieved_inverse as source
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt341_headless_prefix')
PLAN=ROOT/'protocol.json'
ROLES=('recorded',*source.ROLES)
CASES=(3064,7397)
THREAD_LIMITS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','OMP_THREAD_LIMIT','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','LP_NUM_THREADS')


def seal():
    p=source.checked()
    d=_read(source.ENDPOINT)
    if d['plan']!=_hash(source.PLAN) or d['fit']!=_hash(source.FIT):
        raise ValueError('Original calculation and checked endpoint receipt are not a pair')
    specifications={}
    for i in CASES:
        c=next(a for a in p['held'] if a['id']==i)
        real=next(a for a in d['rows'] if a['id']==i)
        if real['tick']!=c['tick'] or set(real['roles'])!=set(ROLES):
            raise ValueError('Benchmark an already completed original case only')
        specifications[str(i)]=dict(source=c,actual=real)
    doc=dict(assignment=specifications,source_plan_sha256=_hash(source.PLAN),
             inverse_weights_sha256=_hash(source.FIT),method='One native-only Linux worker. Compare five whole fresh-prefix '
                 'replays against a single intact replay prefix plus serial child suffixes. Fork snapshots include Python '
                 'referee/opponent, models, C scratch state and RNG; the parent never advances after the shared prefix. '
                 'No renderer, workers, GPU setup or live training. Total wall and process CPU including setup, '
                 'IPC, and wait4 child CPU. Replay two fixed already completed endpoints, in opposite role-group orders.',
             gate='All five archived controls and achieved encoders agree bit-for-bit. Baseline and branched actual '
                  'commands, native state at every endpoint control, placements/far plan, events, and final clocks agree. '
                  'At least 35% savings in total CPU and wall on the fixed 7397 long prefix.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        raw=_read(PLAN)
        if digest_json(raw)!=digest_json(doc):
            raise ValueError('The immutable two-case benchmark changed')
    else:
        _write(PLAN,doc)
    return doc


def check_worker(arena=None):
    if not sys.platform.startswith('linux') or not hasattr(os,'wait4'):
        raise RuntimeError('Native prefix snapshots require the dedicated Linux worker')
    if os.environ.get('MUJOCO_GL','').lower() not in ('disable','disabled','off','false','0'):
        raise RuntimeError('Disable rendering before importing MuJoCo in the dedicated worker')
    if any(os.environ.get(k)!='1' for k in THREAD_LIMITS):
        raise RuntimeError('Set every worker limit to one before importing NumPy/MuJoCo')
    if len(tuple(Path('/proc/self/task').iterdir()))!=1 or len(threading.enumerate())!=1:
        raise RuntimeError('Refuse to fork a worker with an existing Python or native thread')
    if arena is not None and (getattr(arena,'_renderer',None) is not None
                              or getattr(arena,'_rig',None) is not None):
        raise RuntimeError('Refuse to snapshot a rendered or camera-owned arena')


def state(a):
    """Exact diagnostic bytes, never copied back into the replay."""
    h=sha256()
    d=a.data
    for name in ('qpos','qvel','qacc','qacc_warmstart','act','ctrl','qfrc_applied','xfrc_applied'):
        h.update(getattr(d,name).tobytes())
    h.update(np.asarray([d.time],dtype=np.float64).tobytes())
    # Keep model arrays with mutable force limits in the measured state receipt.
    h.update(a.model.actuator_forcerange.tobytes())
    return h.hexdigest()


@contextmanager
def prefix(spec,data):
    check_worker()
    old=source.common.old
    k=spec['tick']
    with old.centered(data['doc']['ready']),old.driver.enabled(),closing(source.common.OP.arena()) as a:
        a.launch(data['row']['shot'],card=data['card'])
        a.partner.reset(seed=data['card']['seed'])
        stride,lim=source.exact_controls(a); refs=source.setup_ref(data,stride,lim)
        for t in range(k):
            a.exchange(data['u'][t],np.zeros(5))
        if not np.allclose(a.joints,data['q'][k],rtol=0,atol=1e-10):
            raise ValueError('Original actual start of the achieved endpoint did not replay')
        check_worker(a)
        yield a,stride,lim,refs[k]


def suffix(spec,data,role,W,a,stride,limits,reference):
    """The unchanged TT339 endpoint control loop, now with a prepared arena."""
    i,h=spec['tick'],spec['h']
    q=data['q'];u0=data['u'];g=q[i+h,:source.LANES]
    dg=(g-q[i+h-1,:source.LANES])/source.DT
    pr=q[i-1].copy();ref=reference.copy();prior=u0[i-1,:source.LANES].copy()
    hold=prior.copy()
    received=a.joints.copy().tolist()
    signature=state(a); traces=[]; steps=[]
    for j in range(h):
        now=a.joints.copy()
        u=(u0[i+j] if role=='recorded' else u0[i-1]).copy()
        if role!='recorded':
            u[:source.LANES]=source.command(role,W,now[:source.LANES],(now[:source.LANES]-pr[:source.LANES])/source.DT,
                                      ref[:source.LANES],prior if role!='persist' else hold,
                                      g,dg,h-j,stride[:source.LANES])
        pr=now;prior=u[:source.LANES].copy()
        ref=np.clip(ref+stride*u,*limits)
        _,_,done,trunc,_=a.exchange(u,np.zeros(5))
        steps.append([u.tolist(),a.joints.copy().tolist()])
        traces.append(state(a))
        if done or trunc:
            break
    reached=a.joints.copy()[:source.LANES];rate=(reached-pr[:source.LANES])/source.DT
    rms=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
    ae,ve=rms(reached-g),rms(rate-dg)
    metrics=dict(role=role,id=spec['id'],start_got=q[i,:source.LANES].tolist(),requested_q=g.tolist(),
                 requested_dq=dg.tolist(),got_q=reached.tolist(),got_dq=rate.tolist(),horizon_finished=len(steps)==h,
                 steps=steps,axis_rms_rad=ae,axis_rms_rate_rad_s=ve,loss=ae/.04+ve/.7)
    return dict(metrics=metrics,actual_start_encoders=received,start_native_sha256=signature,start_tick=i,
                resulting_native_sha256=traces,events=a.events,placements=a.point_placements(),
                partner_plans_sha256=digest_json(a.partner.reports),
                actual_end_time_s=float(a.data.time))


def serial_child(fn,*args):
    """Single Linux COW child. Parent drains its pipe before joining it."""
    check_worker()
    read,write=os.pipe()
    try:
        pid=os.fork()
    except BaseException:
        os.close(read);os.close(write);raise
    if pid==0:
        os.close(read)
        try:
            check_worker()
            payload=dict(answer=fn(*args))
            code=0
        except BaseException:
            payload=dict(error=traceback.format_exc())
            code=1
        try:
            with os.fdopen(write,'wb') as f:
                f.write(json.dumps(payload,separators=(',',':'),allow_nan=False).encode())
        finally:
            # Never run cloned renderer/library/parent cleanup handlers.
            os._exit(code)
    os.close(write)
    try:
        with os.fdopen(read,'rb') as f:
            msg=f.read()
    finally:
        _,status,use=os.wait4(pid,0)
    if not msg:
        raise RuntimeError(f'Headless child exited without a receipt ({status})')
    doc=json.loads(msg)
    if status!=0 or 'error' in doc:
        raise RuntimeError(f'Headless child failed ({status})\n{doc.get("error","")}')
    return doc['answer'],dict(user_s=use.ru_utime,system_s=use.ru_stime,max_rss_kib=use.ru_maxrss)


def single(mode,spec,data,W):
    if mode not in ('replay','fork'):
        raise ValueError('Unexpected physical worker mode')
    head=(process_time(),perf_counter())
    result={};duration=[];children={}
    if mode=='replay':
        for role in ROLES:
            t=(process_time(),perf_counter())
            with prefix(spec,data) as args:
                duration.append([process_time()-t[0],perf_counter()-t[1]])
                result[role]=suffix(spec,data,role,W,*args)
    else:
        t=(process_time(),perf_counter())
        with prefix(spec,data) as args:
            duration.append([process_time()-t[0],perf_counter()-t[1]])
            a=args[0]
            original=state(a),digest_json(a.events),digest_json(a.partner.reports)
            for role in ROLES:
                result[role],children[role]=serial_child(suffix,spec,data,role,W,*args)
                if original!=(state(a),digest_json(a.events),digest_json(a.partner.reports)):
                    raise ValueError('A child changed the parent boundary before the next role')
    cpu, wall=process_time()-head[0],perf_counter()-head[1]
    foot=sum(x['user_s']+x['system_s'] for x in children.values())
    return dict(mode=mode,complete=True,setup_cpu_s=sum(x[0] for x in duration),setup_wall_s=sum(x[1] for x in duration),
                parent_cpu_s=cpu,child_cpu_s=foot,total_cpu_s=cpu+foot,total_wall_s=wall,
                prefix_replays=len(duration),children=children,results=result)


def verified(previous, made):
    old={k:v for k,v in previous.items() if k!='cpu_s'}
    return set(old)==set(made) and digest_json(old)==digest_json(made)


def benchmark(only=None):
    check_worker()
    d=seal()
    t=(process_time(),perf_counter())
    loaded=source.common.old.driver.kernel()
    if loaded is None:
        raise RuntimeError('Original TT339 driver/host ABI is unavailable')
    check_worker()
    static=dict(cpu_s=process_time()-t[0],wall_s=perf_counter()-t[1])
    for j,i in enumerate(CASES):
        if only is not None and i!=only:
            continue
        f=ROOT/f'{i}.json'
        if f.exists():
            old=_read(f)
            if old['protocol_sha256']!=_hash(PLAN) or not old['exact']:
                raise ValueError('Refusing to reuse a mismatched or incomplete case')
            continue
        c=d['assignment'][str(i)]
        v=c['source'];data=source.streams(v)
        with np.load(source.FIT,allow_pickle=False) as z:
            W={k:z[k] for k in ('all','paid')}
        results={}
        order=('replay','fork') if not j else ('fork','replay')
        for mode in order:
            r=single(mode,v,data,W)
            rows=r.pop('results')
            for k,a in rows.items():
                if not verified(c['actual']['roles'][k],a['metrics']):
                    raise ValueError(f'{i} {mode} {k}: did not reproduce the archived exact TT339 endpoint')
            results[mode]=(r,rows)
            print(i,mode,r['total_cpu_s'],r['total_wall_s'],flush=True)
        b,now=(results[k][1] for k in ('replay','fork'))
        if any(digest_json(now[k])!=digest_json(b[k]) for k in ROLES):
            raise ValueError('Child and direct replay differ in physical state/command/encoders/referee/partner evidence')
        meta={k:v[0] for k,v in results.items()}
        delta={k:1-meta['fork'][k]/meta['replay'][k] for k in ('total_cpu_s','total_wall_s')}
        _write(f,dict(protocol_sha256=_hash(PLAN),id=i,tick=v['tick'],horizon=v['h'],exact=True,
                      measurement_order=order,reviewed_native_preinitialization=static,timing=meta,
                      improvement_fraction=delta,absolute_parity={k:digest_json(b[k]) for k in ROLES},
                      shared_role_receipts=b))


def report():
    p=seal()
    receipts={}
    for i in CASES:
        doc=_read(ROOT/f'{i}.json')
        if doc['protocol_sha256']!=_hash(PLAN) or not doc['exact']:
            raise ValueError('No verified results for the fixed case')
        receipts[str(i)]={k:doc[k] for k in ('tick','timing','improvement_fraction','absolute_parity')}
    accepted=min(receipts['7397']['improvement_fraction'].values())>=.35
    _write(ROOT/'results.json',dict(protocol_sha256=_hash(PLAN),cases=receipts,accepted=accepted))
    print('TT341',[(k,v['improvement_fraction']) for k,v in receipts.items()],accepted,flush=True)


def forked_endpoint(ident):
    """Use only the fast measured path for another fixed original endpoint."""
    check_worker()
    protocol=seal()
    witness=_read(ROOT/'results.json')
    if not witness['accepted'] or witness['protocol_sha256']!=_hash(PLAN):
        raise ValueError('Complete the exact and material native benchmark before choosing the fast worker')
    if source.common.old.driver.kernel() is None:
        raise RuntimeError('Original TT339 numeric/solver ABI no longer qualifies')
    roster=source.checked()
    spec=next((a for a in roster['held'] if a['id']==ident),None)
    if spec is None:
        raise ValueError('Use an existing endpoint in the unmodified TT339 assignment')
    f=ROOT/f'forked-endpoint-{ident}.json'
    if f.exists():
        raise ValueError('Do not overwrite an already written independent worker receipt')
    data=source.streams(spec)
    with np.load(source.FIT,allow_pickle=False) as z:
        W={k:z[k] for k in ('all','paid')}
    actual=single('fork',spec,data,W)
    # If the original run is already complete for this endpoint, also
    # verify it. The service never advances or rewrites that source job.
    original=next((r for r in _read(source.ENDPOINT)['rows'] if r['id']==ident),None)
    exact=None if original is None else all(verified(original['roles'][k],q['metrics'])
                                             for k,q in actual['results'].items())
    if exact is False:
        raise ValueError('The accelerated worker differs from its original TT339 reference')
    _write(f,dict(verified_against_original=exact,original_protocol=protocol['source_plan_sha256'],
                  native_worker_protocol=_hash(PLAN),case=spec,receipt=actual))
    print(ident,actual['total_cpu_s'],actual['total_wall_s'],exact,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','benchmark','report','forked-endpoint'))
    cli.add_argument('--case',type=int)
    args=cli.parse_args()
    if args.stage=='seal':
        seal()
    elif args.stage=='benchmark':
        if args.case is not None and args.case not in CASES:
            cli.error('benchmark cases are the two fixed exact roles')
        benchmark(args.case)
    elif args.stage=='report':
        report()
    else:
        if args.case is None:
            cli.error('forked-endpoint needs the original endpoint release ID')
        forked_endpoint(args.case)
