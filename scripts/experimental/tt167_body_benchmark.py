"""Same-priority full ordinary-game test of a compiled body observer loop."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import os
from time import monotonic,process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt38_joint_mpc as mpc
from . import tt42_learning_course as course
from . import tt46_continuous_season as season
from . import tt167_body_step as opt
from .tt39_carry_joints import Carried
from .tt54_training_speedups import enabled
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt167_body_budget')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'paired.json.gz'
SOURCE=Path('artifacts/tt80_continuous_games/frozen.json.gz')
PUBLIC=Path('artifacts/tt150_paid_center/public-donors-fixed.npz')


def seal():
    doc=_read(SOURCE)
    eligible=[i for i,r in enumerate(doc['rows'][:32]) if r['events'][-1]['kind']=='point']
    median=float(np.median([len(doc['rows'][i]['actions']) for i in eligible]))
    index=min(eligible,key=lambda i:(abs(len(doc['rows'][i]['actions'])-median),i))
    files=(SOURCE,PUBLIC,season.CARRY,season.CARRY.with_suffix('').with_suffix('.npz'),
           mpc.BANK,course.OPTIC,course.PRACTICE,season.fresh.RISK,Path(__file__),
           Path(opt.__file__),Path(opt.__file__).with_suffix('.cpp'))
    data=dict(schema='tt167_compiled_body_v1',sources={str(p):_hash(p) for p in files},
        card=doc['cards'][index],shot=doc['rows'][index]['shot'],ready=doc['ready'],index=index,
        median_completed_controls=median,old_controls=len(doc['rows'][index]['actions']),
        order=['ordinary','compiled','compiled','ordinary'],required_nice=5,
        rule='Choose completed first32 TT80 held point closest to median command count, tie smallest index. First compare full nominal integration-state and force-limit bytes on the132 actual donor public encoder/reference packets, zero actual plant steps. If exact, four complete ordinary live runs from the same saved CARRY48 bank, ABBA order, one nice5 process, normal30Hz stereo/60Hz commands, unchanged uniform partner,240alternation cap. Change only execution of the same eight nominal body solver steps. All RGB bytes, commands, referee, placements, scores, search notes, motor audit, sequential body states and final learned NPZ must match. Remove separately measured hash overhead from CPU, report wall and cold build separately. No default or active runner edit. Stop if parity fails or no measured full-point improvement.')
    if PLAN.exists() and _read(PLAN)!=data:raise ValueError('Frozen benchmark changed')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,data)


def body_bytes(engine):
    mode=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(engine.body_model,mode))
    mujoco.mj_getState(engine.body_model,engine.body_state,state,mode)
    return state.tobytes()+engine.body_model.actuator_forcerange.tobytes()


def nominal_audit():
    from .tt37_optical_clinic import OpticalClinic
    with np.load(PUBLIC) as saved:
        ids=np.flatnonzero(saved['group'][:,0]==3)
        qs=saved['encoders'][ids];refs=saved['references'][ids]
    left,right=OpticalClinic(body=True),OpticalClinic(body=True)
    records=[];digest=sha256();begin=process_time();wall=monotonic()
    try:
        with opt.installed(right,enabled=True) as runner:
            for tick,(q,ref) in enumerate(zip(qs,refs,strict=True)):
                left.propagate(tick,q,ref);right.propagate(tick,q,ref)
                a,b=body_bytes(left),body_bytes(right)
                records.append(a==b)
                digest.update(a)
                if a!=b:raise ValueError(f'Body integration diverges at public packet {tick}')
        result=dict(exact=True,public_packets=len(records),nominal_solver_steps_per_arm=8*(len(records)-1),
            integration_and_limits_sha256=digest.hexdigest(),actual_control_ticks=0,
            compiled_calls=runner.calls,cpu_seconds=process_time()-begin,wall_seconds=monotonic()-wall)
        _write(ROOT/'nominal-audit.json',result);return result
    finally:
        left.twin.close();right.twin.close()


class Profile:
    def __init__(self,engine):
        self.engine=engine;self.cpu={};self.calls={};self.rgb=sha256();self.body=sha256();self.hash_cpu=0.

    def wrap(self,name,function):
        def call(*args,**kwargs):
            start=process_time();value=function(*args,**kwargs)
            self.cpu[name]=self.cpu.get(name,0.)+process_time()-start
            self.calls[name]=self.calls.get(name,0)+1
            if name in ('stereo','body'):
                start=process_time()
                if name=='body':self.body.update(body_bytes(self.engine))
                else:
                    for key in ('left','right'):self.rgb.update(value[key].tobytes())
                self.hash_cpu+=process_time()-start
            return value
        return call

    def bind(self,arena,camera,actor,raw):
        stack=ExitStack()
        for obj,attr,name in [(arena,'exchange','plant_exchange'),(camera,'capture','stereo'),
            (mpc,'observed','optics'),(actor.engine,'propagate','body'),
            (actor.engine.predict,'trial','native_candidates'),(actor.priors,'priors','retrieval'),
            (raw,'get','motor_field'),(arena.partner,'advance','opponent')]:
            stack.enter_context(patch.object(obj,attr,self.wrap(name,getattr(obj,attr))))
        return stack


def run():
    plan=_read(PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=plan['required_nice']:raise ValueError('Use required nice5 host priority')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed frozen source')
    if OUT.exists():raise ValueError('Do not repeat/select benchmark outcomes')
    start=process_time();wall=monotonic();opt.kernel()
    data=dict(protocol_sha256=_hash(PLAN),rows=[],complete=False,
        one_time_compile=dict(cpu_seconds=process_time()-start,wall_seconds=monotonic()-wall),
        priority=os.getpriority(os.PRIO_PROCESS,0),actual_control_ticks=0)
    data['nominal_audit']=nominal_audit()
    carry=_read(season.CARRY);rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as saved:raw=mpc.DeepField(saved,'local')
    with enabled(),mpc.centered(plan['ready']):
        for index,mode in enumerate(plan['order']):
            arena=mpc.arena();camera,rig,stride,lo,hi=mpc.resources(arena)
            with patch.object(mpc,'Fragments',lambda b,e:Carried(b,e,practice=[course.PRACTICE],held={plan['card']['id']})):
                actor=season.Player(mpc.BANK,raw,coverage=rank,variant='elastic',budget=28)
            try:
                course.resume(actor,season.CARRY.with_suffix('').with_suffix('.npz'),carry)
                profile=Profile(actor.engine)
                with opt.installed(actor.engine,enabled=(mode=='compiled')) as runner,profile.bind(arena,camera,actor,raw):
                    cpu=process_time();wall=monotonic()
                    row=mpc.play(arena,camera,rig,stride,lo,hi,plan['ready'],plan['card'],plan['shot'],
                        raw,actor,course.OPTIC,'live',240)
                    cpu=process_time()-cpu;wall=monotonic()-wall
                saved=ROOT/f'bank-{index}-{mode}.npz';checksum=course.save(actor,saved)
                record=dict(index=index,mode=mode,row=row,priority=os.getpriority(os.PRIO_PROCESS,0),
                    cpu_seconds=cpu-profile.hash_cpu,cpu_including_audit_seconds=cpu,wall_seconds=wall,
                    audit_hash_cpu_seconds=profile.hash_cpu,profile_cpu=profile.cpu,profile_calls=profile.calls,
                    rgb_sha256=profile.rgb.hexdigest(),body_state_sha256=profile.body.hexdigest(),
                    retained_sha256=checksum,compiled_body_calls=runner.calls if runner else 0)
                data['actual_control_ticks']+=len(row['actions']);data['rows'].append(record)
                _write(OUT,data)
                print(index,mode,plan['card']['id'],row['score']['learner'],len(row['actions']),
                    'CPU',record['cpu_seconds'],'body',profile.cpu['body'],flush=True)
                if index:
                    first=data['rows'][0]
                    equality={key:digest_json(row[key])==digest_json(first['row'][key])
                        for key in ('actions','events','placements','score','searches','memory','motor_audit')}
                    equality.update({key:record[key]==first[key] for key in
                        ('rgb_sha256','body_state_sha256','retained_sha256')})
                    equality['natural_end']=row['events'][-1]['kind']=='point'
                    record['parity']=equality;_write(OUT,data)
                    if not all(equality.values()):raise ValueError(f'Changed full ordinary play: {equality}')
            finally:
                actor.close()
                if camera.renderer._gl_context:camera.renderer._gl_context.make_current()
                camera.close();arena.close()
    sums={mode:sum(row['cpu_seconds'] for row in data['rows'] if row['mode']==mode)
        for mode in ('ordinary','compiled')}
    data.update(complete=True,whole_cpu_seconds=sums,
        cpu_reduction_fraction=1.-sums['compiled']/sums['ordinary'],
        measured_faster=sums['compiled']<sums['ordinary'])
    _write(OUT,data);print('complete',sums,'reduction',data['cpu_reduction_fraction'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('seal','run'))
    args=parser.parse_args();seal() if args.mode=='seal' else run()
