"""Profile and time bit-exact improvements on the normal frozen wider game path."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import ctypes
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt278_fresh_cell_transfer as base
from . import tt273_cell_opponent as opponent
from . import tt261_sector_opponent as sector
from . import tt256_reachable_opponent as inner
from . import tt29_partner as partner
from . import tt29_partner_fast as physical_partner
from . import tt29_fast_camera as retina
from . import tt29_rally_physics as physics
from . import tt120_native_continuation as continuation
from . import tt253_native_bounce as native_bounce
from . import tt54_training_speedups as existing
from . import tt54_opponent_approx as ranker
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt289_wide_runtime')
ID = 10969


class TwoWorkerImpact:
    """Run the exact nine-substep far impact batch on two independent data objects."""

    def __init__(self):
        self.engine = physical_partner_api.Rollout(nthread=2)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.engine.close()

    def rollout(self, model, data, initial, *, nstep):
        # The stock conditioning writes the same packed initial state for
        # each row. Follow-on approach verification resets its own data; it
        # does not depend on which batch row ran last in the isolated solver.
        return self.engine.rollout(model,[data,mujoco.MjData(model)],initial,nstep=nstep)


physical_partner_api = physical_partner.rollout


def two_worker_impact():
    return patch.object(physical_partner,'rollout',SimpleNamespace(Rollout=TwoWorkerImpact))


def balanced_source(source):
    """Change row dispatch only. Solver instructions and row order are unchanged."""
    for old,new in (('omp parallel num_threads(2)', 'omp parallel num_threads(2) if(count > 1)'),
                    ('omp for schedule(dynamic, 8)', 'omp for schedule(dynamic, 1)')):
        if source.count(old)!=1:
            raise ValueError(f'Unreviewed native dispatch site {old}')
        source=source.replace(old,new)
    return source


@lru_cache(maxsize=1)
def balanced_kernels():
    if mujoco.__version__ != continuation.REVIEWED_MUJOCO or _hash(continuation.CPP)!=continuation.REVIEWED:
        raise ValueError('Balanced executor requires the exact reviewed TT120 source and solver ABI')
    stock = continuation.CPP.read_text()
    work = TemporaryDirectory(prefix='tt289-scheduling-')
    package = Path(mujoco.__file__).parent
    library = next(package.glob('libmujoco.so.*'))

    def compile(name, text, args):
        path=Path(work.name)/f'{name}.cpp'; path.write_text(balanced_source(text))
        output=path.with_suffix('.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-fopenmp',
                        '-I',str(package/'include'),str(path),str(library),f'-Wl,-rpath,{package}',
                        '-o',str(output)],check=True)
        dll=ctypes.CDLL(str(output)); fn=dll.trial_strokes_v5
        fn.argtypes=args; fn.restype=None
        return dll,fn

    args = physics._native_trials()[0].argtypes
    _,nominal = compile('nominal',stock,args)
    p,i=ctypes.c_void_p,ctypes.c_int
    dll,reused = compile('continued',continuation.source(stock),(*args,p,p,p))
    make,close,size,bytes_size = dll.make_prefix_pool,dll.delete_prefix_pool,dll.count_prefix_data,dll.bytes_prefix_pool
    make.argtypes,make.restype=(i,),p
    close.argtypes,close.restype=(p,),None
    size.argtypes,size.restype=(p,),i
    bytes_size.argtypes,bytes_size.restype=(p,),ctypes.c_size_t
    return (nominal,work),(reused,make,close,size,bytes_size,work)


@contextmanager
def balanced_workers():
    if os.environ.get('OMP_THREAD_LIMIT') != '2':
        raise ValueError('Set OMP_THREAD_LIMIT=2 before starting the executor process')
    nominal,reused=balanced_kernels()
    with (two_worker_impact(),patch.object(physics,'_native_trials',lambda:nominal),
          patch.object(continuation,'kernel',lambda:reused)):
        yield


class Clocks:
    def __init__(self):
        self.rows = defaultdict(list)
        self.impact_rows = 0
        self.impact_inputs = []
        self.impact_digest = sha256()
        self.near_digest = sha256()
        self.near_batch_sizes = defaultdict(int)
        self.tick_started = None

    def wrap(self, target, name, op, *, after=None):
        def measured(f, *a, **kw):
            now = (process_time(), perf_counter())
            answer = f(*a, **kw)
            end = (process_time(), perf_counter())
            self.rows[op].append([b-c for b,c in zip(end,now)])
            if after is not None:
                after(a, kw, answer, now, end)
            return answer
        fn = getattr(target,name)
        def wrapped(*a, **kw):
            return measured(fn,*a,**kw)
        return patch.object(target,name,wrapped)

    def bind(self, game, a, cam, model):
        scopes = [(cam,'capture','stereo'),(game.prior.mpc,'observed','optics'),(model,'search','near_search'),
                  (model.engine,'propagate','body'),
                  (a.partner,'advance','far_advance'),(a.partner,'_plan','far_plan'),
                  (a.partner.flight,'_window','far_window'),(a.partner,'_outgoing','far_outgoing'),
                  (partner,'_flight_approx','far_ranking'),
                  (opponent,'native_bounce','far_native_bounce'),(sector,'native_bounce','far_native_bounce'),
                  (inner,'native_bounce','far_native_bounce')]
        stack = ExitStack()
        for target,name,op in scopes:
            stack.enter_context(self.wrap(target,name,op))

        def near(args,kw,answer,now,end):
            self.near_batch_sizes[len(args[0])] += 1
            for val in (*answer,kw.get('feedback'),kw.get('traces'),kw.get('approaches')):
                if val is not None:
                    self.near_digest.update(val.tobytes())
        stack.enter_context(self.wrap(model.engine.predict,'trajectories','near_trials',after=near))

        def impact(args, kw, answer, now, end):
            self.impact_rows += len(args[0])
            for values in answer:
                self.impact_digest.update(values.tobytes())
            # Only these exact coordinates are supplied to native impact.
            # The incoming row's wall-of-flight time is not initial state.
            self.impact_inputs.append(np.ascontiguousarray(np.c_[args[0][:,1:10],args[2],answer[3],answer[4]]))
        stack.enter_context(self.wrap(a.partner.impact,'solve','far_impact',after=impact))

        def exchange(args, kw, answer, now, end):
            if self.tick_started is not None:
                self.rows['control_interval'].append([a-b for a,b in zip(end,self.tick_started)])
            self.tick_started = end
        stack.enter_context(self.wrap(a,'exchange','exchange',after=exchange))

        # TT120 captures this original scope at actor construction. Route its
        # already-set original through the same measured rollout wrapper.
        if model.continuation is not None:
            stack.enter_context(patch.object(model.continuation,'original',model.engine.predict.trajectories))
        return stack

    def receipt(self):
        out = {}
        for key, rows in self.rows.items():
            x = np.asarray(rows)
            out[key] = dict(calls=len(rows), cpu_total_s=float(x[:,0].sum()), wall_total_s=float(x[:,1].sum()),
                            cpu_ms_p50_p95_max=(1000*np.quantile(x[:,0],[.5,.95,1])).tolist(),
                            wall_ms_p50_p95_max=(1000*np.quantile(x[:,1],[.5,.95,1])).tolist(),
                            cpu_beyond_60hz=int(sum(x[:,0] > 1/60)), wall_beyond_60hz=int(sum(x[:,1] > 1/60)))
        repeated = []
        total_keys = set()
        for a in self.impact_inputs:
            keys = {row.tobytes() for row in a}
            repeated.append(dict(rows=len(a), within_batch_exact_aliases=len(a)-len(keys),
                                 exact_previous_batch_aliases=len(keys & total_keys)))
            total_keys.update(keys)
        return dict(scopes=out, far_impact_candidates=self.impact_rows, far_impact_duplicates=repeated,
                    near_batch_sizes=dict(self.near_batch_sizes), near_trial_raw_sha256=self.near_digest.hexdigest(),
                    far_impact_raw_sha256=self.impact_digest.hexdigest())


def stable(row):
    fields = ('actions','events','placements','score','searches','planner','memory','motor_audit')
    return {k:digest_json({g:v for g,v in row[k].items() if g!='search_cpu_s'} if k=='planner' else row[k])
            for k in fields}


def run(tag, *, profiled=False, variant=nullcontext):
    path=ROOT/f'{tag}.json.gz'; plan=ROOT/'protocol.json'
    if path.exists():
        raise ValueError(f'Run exists: {path}')
    inputs = base.checked()
    card = next(c for c in inputs['assessment'] if c['id']==ID)
    source = base.BANKS['after']
    signature = _read(source)['rows'][-1]['memory']['after']
    bank_path = base.train.prior.previous.trial.inner.stock.weights(source)
    doc = dict(assessment=[card], native_parent_sha256=_hash(base.PLAN), checkpoint_sha256=_hash(bank_path),
               selection='TT278 post-40 10969, the previously independently verified actual wider same-ball conversion with a natural ending')
    ROOT.mkdir(exist_ok=True,parents=True)
    if plan.exists() and _read(plan)!=doc:
        raise ValueError('Changed fixed comparison input')
    _write(plan,doc)
    engine = base.GAME.prior.mpc.play
    archived = next(r for r in _read(base.ROOT/'after.json.gz')['rows'] if r['shot']['id']==ID)
    receipts = []

    def tapped(*a,**kw):
        clock = Clocks()
        arena, camera, model = a[0],a[1],a[10]
        start = (process_time(),perf_counter())
        with clock.bind(base.GAME,arena,camera,model) if profiled else nullcontext():
            row=engine(*a,**kw)
        cpu,wall = process_time()-start[0],perf_counter()-start[1]
        hashes, archive_hashes = stable(row), stable(archived)
        if hashes!=archive_hashes:
            mismatch=[k for k in hashes if hashes[k]!=archive_hashes[k]]
            raise ValueError(f'Ordinary archived game diverged: {mismatch}')
        if row['memory']['before']!=signature or row['memory']['after']!=signature:
            raise ValueError('Frozen wide bank changed')
        receipts.append(dict(cpu_s=cpu,wall_s=wall,simulated_time=float(arena.data.time),
                             controls=len(row['actions']),native_continuation=bool(model.continuation),
                             domains=clock.receipt(),score=row['score'],paired_archived=True,
                             exact=hashes, camera=type(camera).__name__, packed_camera_active=bool(getattr(camera,'hardware',None)),
                             ranker_active=partner._flight_approx is ranker.approximate and ranker.compiled() is not None,
                             omp_thread_limit=os.environ.get('OMP_THREAD_LIMIT'),
                             far_impact_workers=2 if physical_partner.rollout is not physical_partner_api else 1,
                             input_bank_sha256=_hash(bank_path)))
        return row
    args=Namespace(n=1,mode='frozen',deck='assessment',cap=inputs['cap'],feeds=base.train.FEEDS,resume=False)
    with variant(),patch.object(base.GAME,'full',opponent),patch.object(base.GAME.prior.mpc,'play',tapped):
        base.GAME.evaluate(args, source, plan, path, 'full', base.ContinuePlayer)
    if len(receipts)!=1:
        raise ValueError('Expected one complete point')
    created=path.with_suffix('').with_suffix('.npz')
    with np.load(bank_path) as before,np.load(created) as after:
        columns = ('states','goals','tags')
        if set(before.files)!=set(after.files) or not all(before[k].tobytes()==after[k].tobytes() for k in columns):
            raise ValueError('Frozen learned checkpoint arrays changed')
        if int(after['serial']) != int(before['serial']) + 1:
            raise ValueError('One ordinary point must advance the non-learning serial once')
        receipts[0]['serial']=[int(before['serial']),int(after['serial'])]
    receipts[0]['output_bank_sha256']=_hash(created)
    receipts[0]['frozen_arrays_bit_exact']=True
    _write(ROOT/f'{tag}-receipt.json',receipts[0]); print(tag,cpu_wall(receipts[0]),flush=True)


def cpu_wall(r):
    return dict(cpu_s=r['cpu_s'],wall_s=r['wall_s'],simulated_s=r['simulated_time'],controls=r['controls'])


def report():
    order = ('serial-a','parallel-a','parallel-b','serial-b',
             'balanced-control','balanced-a','balanced-b','balanced-control-b')
    r = {tag:_read(ROOT/f'{tag}-receipt.json') for tag in order}
    v = list(r.values())
    if not all(x['exact']==v[0]['exact'] and x['output_bank_sha256']==v[0]['output_bank_sha256'] and
               x['domains']['far_impact_raw_sha256']==v[0]['domains']['far_impact_raw_sha256'] for x in v):
        raise ValueError('A paired outcome, raw far candidate, or saved checkpoint changed')
    raw = [r[k]['domains'] for k in order[4:]]
    for check in ('near_batch_sizes','near_trial_raw_sha256'):
        if not all(d[check]==raw[0][check] for d in raw[1:]):
            raise ValueError(f'Balanced candidate dispatch failed equality in {check}')
    baseline = _read(ROOT/'stock-profile-receipt.json')
    already = _read(ROOT/'existing-profile-receipt.json')
    if not all(a['packed_camera_active'] and a['ranker_active'] and a['native_continuation'] for a in (baseline,already)):
        raise ValueError('Recheck active course acceleration before accounting the no-op')

    def compared(serial,fast):
        result={}
        for key in ('cpu_s','wall_s'):
            before=sum(r[t][key] for t in serial)
            after=sum(r[t][key] for t in fast)
            result[key]=dict(before_s=before,after_s=after,change_pct=100*(after/before-1))
        return result

    screen = baseline['domains']['far_impact_duplicates']
    d = dict(release=ID, one_worker_warm_profile=cpu_wall(baseline),
             existing_tt54_rerun_was_same_backend=True, execution_order=order,
             exact_fields_and_output_sha256=v[0]['exact'] | dict(output_bank=v[0]['output_bank_sha256']),
             far_raw_sha256=v[0]['domains']['far_impact_raw_sha256'], balanced_native_raw=raw[0]['near_trial_raw_sha256'],
             near_batch_sizes=raw[0]['near_batch_sizes'], far_exact_aliases=dict(rows=sum(s['rows'] for s in screen),
                 within_batches=sum(s['within_batch_exact_aliases'] for s in screen),
                 among_prior_batches=sum(s['exact_previous_batch_aliases'] for s in screen)),
             timing={k:cpu_wall(value) for k,value in r.items()},
             plain_two_worker=compared(('serial-a','serial-b'),('parallel-a','parallel-b')),
             balanced_two_worker=compared(('balanced-control','balanced-control-b'),('balanced-a','balanced-b')))
    _write(ROOT/'results.json',d)
    print(d,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('tag'); p.add_argument('--profile',action='store_true')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--existing',action='store_true',help='Apply TT54 opt-in explicitly as a no-op audit')
    modes.add_argument('--two-worker',action='store_true',help='Use two independent native far impact workers')
    modes.add_argument('--balanced',action='store_true',help='Also split exact near candidate dispatch one row at a time')
    a=p.parse_args()
    if a.tag=='report':
        report()
        raise SystemExit(0)
    retina.detector()
    native_bounce.kernel()
    ranker.compiled()
    if (a.two_worker or a.balanced) and os.environ.get('OMP_THREAD_LIMIT') != '2':
        raise ValueError('Set OMP_THREAD_LIMIT=2 to run the paired two-worker executor')
    variant = balanced_workers if a.balanced else two_worker_impact if a.two_worker else existing.enabled if a.existing else nullcontext
    run(a.tag,profiled=a.profile,variant=variant)
