"""Measure and reuse exact isolated flight for the existing TT323 partial controller."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt323_partial_feedback as study
from . import tt29_partner_fast as native, tt29_rally_physics as reviewed
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt289_wide_runtime import stable

ROOT=Path('artifacts/tt329_partial_runtime')
PLAN=ROOT/'protocol.json'
PROFILE=ROOT/'profile.json'
RESULT=ROOT/'results.json'
SOURCE=study.ROOT/'partial.json.gz'
STOCK_CLASS=study.Partial
STOCK_PATH=reviewed.BallFlight.path
ROLES=('python','native','native','python')
EXPECTED=(7333,8751,9983,12055)


def attach(flight):
    """Same compiled isolated model, dt, step loop and public inputs; no plant use."""
    if (type(flight) is not reviewed.BallFlight or reviewed.BallFlight.path is not STOCK_PATH
            or 'path' in vars(flight)
            or reviewed.mujoco.__version__!='3.17.0' or np.__version__!='2.5.4'):
        return flight
    try:
        solver=native.kernels()[0].flight_window
    except (OSError, RuntimeError, SubprocessError):
        return flight
    exact=native.NativeBallFlight.__new__(native.NativeBallFlight)
    for attr in ('drag','lift','dt','model','data','surface'):
        setattr(exact,attr,getattr(flight,attr))
    exact.tables=np.array(sorted(flight.surface),dtype=np.intc)
    exact.net=flight.model.geom('net').id
    exact.kernel=solver
    return exact


class NativePartial(STOCK_CLASS):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.flight=attach(self.flight)


@contextmanager
def enabled():
    """An opt-in constructor only. Does not change stock policy, camera, or opponent."""
    if study.Partial is not STOCK_CLASS:
        raise ValueError('Do not patch over a different partial controller')
    with patch.object(study,'Partial',NativePartial):
        yield


def seal():
    study.checked()
    p=_read(study.PLAN); orig=_read(SOURCE)
    if tuple(c['id'] for c in orig['cards'])!=EXPECTED or orig['cards']!=[q['card'] for q in p['cards']]:
        raise ValueError('Wrong four actual ordinary TT323 starts')
    inputs=(SOURCE,study.stock.weights(SOURCE),study.PLAN,study.DECK,study.RESULT,
            Path(study.__file__),Path(reviewed.__file__),Path(native.__file__),Path(native.__file__).with_suffix('.cpp'),
            Path(study.prior.__file__),study.prior.DAT,study.prior.earlier.SOURCE,
            study.stock.weights(study.prior.earlier.SOURCE),study.stock.MP.BANK,study.stock.COURSE.OPTIC)
    result=dict(assignment=orig['cards'],workloads=EXPECTED,measurement_order=ROLES,
                candidate='Existing TT29 compiled flight_window on the same independently constructed BallFlight solver. '
                          'No board state or body privilege, same exact public input packets, solver, copies and samples.',
                gate='Before timing alternatives, require byte equality for all logged baseline flight samples. All four '
                     'actual partial feedback games must then match original signed commands, referee events, tiebreak '
                     'outcome, memory and relevant learned-feedback audits including the original 8751 win. '
                     'Pooled warm whole CPU and whole wall must both improve >=5%, and incremental feedback p95 must improve.',
                pins={str(f):_hash(f) for f in inputs})
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and digest_json(_read(PLAN))!=digest_json(result):
        raise ValueError('Pinned runtime experiment changed')
    if not PLAN.exists():
        _write(PLAN,result)
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT',
                 'OPENBLAS_NUM_THREADS','LP_NUM_THREADS')):
        raise ValueError('TT329 measures just the ordinary one native worker')
    return result


class Clock:
    def __init__(self):
        self.measures=defaultdict(list)

    def __call__(self,name,fn):
        def call(*args,**kw):
            t=process_time(),perf_counter()
            result=fn(*args,**kw)
            self.measures[name].append([process_time()-t[0],perf_counter()-t[1]])
            return result
        return call

    def summary(self):
        return {k:dict(calls=len(z),cpu_s=sum(v[0] for v in z),wall_s=sum(v[1] for v in z),
                       cpu_p95_ms=float(np.quantile([v[0] for v in z],.95))*1e3,
                       wall_p95_ms=float(np.quantile([v[1] for v in z],.95))*1e3)
                for k,z in self.measures.items()}


def exact_rows(row):
    return stable(row)|dict(
        signed_actions=sha256(np.asarray(row['actions'],dtype=np.float64).tobytes()).hexdigest(),
        feedback=digest_json({k:v for k,v in row['tt323'].items() if k!='feedback_p95_ms'}),
        far_plan=digest_json(row['tt243']['far_plan']))


def session(role,*,profiled=False):
    p=seal()
    baseline=_read(SOURCE); expected=[exact_rows(r) for r in baseline['rows']]
    game=study.stock
    player=game.ContinuePlayer
    MP=game.MP; orig=MP.play
    tapes=[]; current=[]; active_clock=None
    base=STOCK_CLASS if role=='python' else NativePartial

    class Measured(base):
        def __init__(self,*a,**k):
            super().__init__(*a,**k)
            self.measure=Clock()
            current.append(self)
            self.record_packets=[]
            if (role=='python')!=(type(self.flight) is reviewed.BallFlight):
                raise ValueError('Wrong measured forecast backend')
            if profiled:
                self.proof_flight=attach(self.flight)
                path=self.flight.path; time=self.measure('feedback_forecast',path)
                def recorded(*a,**kw):
                    out=time(*a,**kw)
                    pack=tuple(x.copy() if isinstance(x,np.ndarray) else x for x in a)
                    self.record_packets.append((pack,kw,out.copy()))
                    return out
                self.flight.path=recorded
                self.propose=self.measure('feedback_proposal',self.propose)
                self.ik.pose=self.measure('jacobian_and_body_trace',self.ik.pose)
                action=self.action
                def wrap(*a,**kw):
                    before=len(self.timings)
                    t=process_time(),perf_counter()
                    out=action(*a,**kw)
                    elapsed=[process_time()-t[0],perf_counter()-t[1]]
                    self.measure.measures['feedback_all_calls'].append(elapsed)
                    if len(self.timings)>before:
                        self.measure.measures['feedback_active_calls'].append(elapsed)
                    return out
                self.action=wrap

    def whole(*a,**kw):
        nonlocal active_clock
        measure=Clock()
        active_clock=measure
        plant,cam=a[:2]
        with ExitStack() as stack:
            if profiled:
                for obj,key,tag in [(plant,'exchange','native_exchange'),
                                     (cam,'capture','actual_rgb'),(MP,'observed','public_optics'),
                                     (study.motion,'flight_at','hypothesis_interpolation'),
                                     (study.prior,'neighbors','hypothesis_neighbors')]:
                    stack.enter_context(patch.object(obj,key,measure(tag,getattr(obj,key))))
            r=measure('whole_point',orig)(*a,**kw)
        active_clock=None
        if len(current)!=len(tapes)+1:
            raise ValueError('Each point must create one feedback controller')
        servo=current[-1]
        proof=None
        if profiled:
            if role!='python':
                raise ValueError('Profile baseline first, compare native on its actual packets')
            # Recompute outside the game clocks on the same isolated model, once
            # per consumed public forecast. Only the Python result was used.
            fast=servo.proof_flight
            if fast is servo.flight:
                raise ValueError('No reviewed native backend to test')
            expected_paths=sha256(); native_paths=sha256(); count=0
            for pos,kw,path in servo.record_packets:
                got=fast.path(*pos,**kw)
                if got.shape!=path.shape or got.tobytes()!=path.tobytes():
                    raise ValueError('Native forecast is not byte-exact on actual public inputs')
                packed=np.asarray(path.shape,dtype=np.int64).tobytes()
                expected_paths.update(packed+path.tobytes());native_paths.update(packed+got.tobytes())
                count+=len(path)
            proof=dict(calls=len(servo.record_packets),rows=count,python_sha256=expected_paths.hexdigest(),
                       native_sha256=native_paths.hexdigest())
        tapes.append(dict(workload=a[7]['id'],scopes=measure.summary()|servo.measure.summary(),native_forecast_proof=proof))
        return r

    source_step=player.step
    def timed_stock(*a,**kw):
        if active_clock is None:
            return source_step(*a,**kw)
        return active_clock('stock_policy',source_step)(*a,**kw)

    with TemporaryDirectory(prefix='tt329-real-point-') as tmp:
        out=Path(tmp)
        with (patch.object(study,'ROOT',out),patch.object(study,'Partial',Measured),patch.object(MP,'play',whole),
              ExitStack() as optional):
            if profiled:
                optional.enter_context(patch.object(player,'step',timed_stock))
            study.run('partial')
        d=_read(out/'partial.json.gz');weight=game.weights(out/'partial.json.gz')
        if len(tapes)!=len(EXPECTED) or [x['workload'] for x in tapes]!=list(EXPECTED) or len(d['rows'])!=len(EXPECTED):
            raise ValueError('Missing one or more ordinary actual games')
        exact= _hash(weight)==_hash(game.weights(SOURCE))
        if not exact or _hash(weight)!=d['checkpoint_sha256']:
            raise ValueError('Frozen learned output differs from the original TT323')
        for i,(piece,r) in enumerate(zip(tapes,d['rows'],strict=True)):
            out=exact_rows(r)
            if out!=expected[i]:
                raise ValueError(f'Issued actions, feedback or physical tape diverged {piece["workload"]}: '
                                 f'{[k for k in out if out[k]!=expected[i][k]]}')
            f=r['tt323']; focused=current[i]
            piece.update(exact=out,partial_local_p95_ms=f['feedback_p95_ms'],
                         active_samples=len(focused.timings),full_pose_shadow=f['first_full_pose_shadow'],
                         changed_commands=len(f['changed']),score=[r['score']['learner'],r['score']['opponent']],
                         same_first=f['same_first'],answered=f['answered'],controls=len(r['actions']))
    return dict(role=role,rows=tapes,bank_sha256=_hash(game.weights(SOURCE)),exact_all=True)


def profile():
    seal()
    if PROFILE.exists():
        saved=_read(PROFILE)
        if saved['protocol_sha256']!=_hash(PLAN):
            raise ValueError('Incompatible saved native-packet proof')
        return saved
    info=session('python',profiled=True)
    _write(PROFILE,dict(protocol_sha256=_hash(PLAN),one_worker=True,profile=info))
    for r in info['rows']:
        print(r['workload'],[(k,round(v['cpu_s'],3)) for k,v in r['scopes'].items()],flush=True)


def benchmark():
    seal()
    w=_read(PROFILE)
    if w['protocol_sha256']!=_hash(PLAN) or not w['profile']['exact_all']:
        raise ValueError('Do not benchmark without exact active public forecast evidence')
    native.kernels()
    start=dict(protocol_sha256=_hash(PLAN),profile_sha256=_hash(PROFILE),complete=False,runs=[])
    out=_read(RESULT) if RESULT.exists() else start
    if out['complete']:
        raise ValueError('Do not overwrite a completed benchmark')
    if any(out[k]!=start[k] for k in ('protocol_sha256','profile_sha256')) or tuple(
            r['role'] for r in out['runs'])!=ROLES[:len(out['runs'])]:
        raise ValueError('Do not resume on incompatible provenance or measured-session order')
    if 'warmup' not in out:
        # The original profiling run already established Python outputs and
        # the native packet test. Warm the fresh execution process with one
        # exact alternative session and checkpoint it before measured runs.
        out['warmup']=session('native')
        _write(RESULT,out)
        print('native warmup exact across four real points, including 8751',flush=True)
    for role in ROLES[len(out['runs']):]:
        out['runs'].append(session(role))
        _write(RESULT,out)
        print(role,[(r['workload'],round(r['scopes']['whole_point']['cpu_s'],3),round(r['partial_local_p95_ms'],3))
                    for r in out['runs'][-1]['rows']],flush=True)
    details={}
    for i,cid in enumerate(EXPECTED):
        stats={}
        for role in ('python','native'):
            x=[s['rows'][i] for s in out['runs'] if s['role']==role]
            stats[role]={**{k:mean(r['scopes']['whole_point'][k] for r in x) for k in ('cpu_s','wall_s')},
                         'local_p95_ms':mean(r['partial_local_p95_ms'] for r in x)}
        details[cid]=stats
    out['cases']=details
    totals={role:{k:sum(v[role][k] for v in details.values()) for k in ('cpu_s','wall_s')}
            for role in ('python','native')}
    out['pooled_time_s_per_four']=totals
    out['pooled_gain_pct']={k:100*(totals['python'][k]-totals['native'][k])/totals['python'][k]
                           for k in ('cpu_s','wall_s')}
    out['accepted']=(min(out['pooled_gain_pct'].values())>=5 and
                     all(v['native']['local_p95_ms']<v['python']['local_p95_ms'] for v in details.values()))
    out['complete']=True
    _write(RESULT,out)
    print('TT329',out['pooled_gain_pct'],out['accepted'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','profile','benchmark'))
    {'seal':seal,'profile':profile,'benchmark':benchmark}[cli.parse_args().stage]()
