"""Transfer earned wrist-practice motor memories to unchanged exterior-only hardware."""
import argparse
from ast import literal_eval
from collections import Counter,deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import os
import sys
from time import monotonic,process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt38_joint_mpc as mpc
from . import tt42_learning_course as course
from . import tt46_continuous_season as season
from .tt54_training_speedups import enabled
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt183_wrist_memory_transfer')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'paired.json.gz'
HISTORY=Path('artifacts/tt75/forward-only/fresh-stock.json.gz')
SOURCE=Path('artifacts/tt93_open_wrist/live')
EXCLUSIONS=tuple(Path(p) for p in (
    'artifacts/tt85_wrist_overlap/protocol.json','artifacts/tt87_reaim_wrist/protocol.json',
    'artifacts/tt93_open_wrist/scouts.json.gz','artifacts/tt93_open_wrist/optical.json.gz',
    'artifacts/tt93_open_wrist/games.json.gz','artifacts/tt93_open_wrist/cone-pilot-partial-scouts.json.gz',
    'artifacts/tt42/learning-48.json.gz','artifacts/tt37/long-rgb.json',
    'artifacts/tt37/camera-time-school.json','artifacts/tt43_preparation/outgoing-risk.json'))
BANNED=('scripts.experimental.tt93_open_wrist_fixture','scripts.experimental.tt93_wrist_course',
        'scripts.experimental.tt93_wrist_games','scripts.experimental.tt93_live_course')


def ids(value):
    if isinstance(value,dict):
        yield from (v for k,v in value.items() if k=='id' and isinstance(v,int))
        for item in value.values():yield from ids(item)
    elif isinstance(value,list):
        for item in value:yield from ids(item)


def checkpoint(path):
    with np.load(path,allow_pickle=False) as saved:
        rows=list(zip(saved['states'],saved['goals'],map(literal_eval,saved['tags']),strict=True))
        serial=int(saved['serial'])
        shapes={k:list(saved[k].shape) for k in ('states','goals','tags')}
        if saved['states'].dtype!=np.float64 or saved['goals'].dtype!=np.float64:
            raise ValueError('Noncanonical source motor representation')
        if not np.isfinite(saved['states']).all() or not np.isfinite(saved['goals']).all():
            raise ValueError('Nonfinite earned source memory')
    memory=mpc.Fragments.__new__(mpc.Fragments);memory.online=deque(rows,maxlen=768)
    if shapes['states']!=[768,16] or shapes['goals']!=[768,21,6]:
        raise ValueError('Source differs from standard public query/reference-sequence ABI')
    return rows,serial,memory.digest(),shapes


def seal():
    if PLAN.exists():raise ValueError('Do not change the fixed memory-transfer comparison')
    old=_read(HISTORY);practice=_read(SOURCE/'protocol.json')
    if len(old['rows'])!=32 or len({c['id'] for c in old['cards']})!=32 or not old['complete_assigned_course']:
        raise ValueError('Need completed historical original32')
    if old['mode']!='frozen' or old['cap']!=240 or old['carry_sha256']!=_hash(season.CARRY):
        raise ValueError('Different historical starting bank or evaluation')
    if practice['home']!=old['ready'] or practice['source'][str(season.CARRY)]!=old['carry_sha256']:
        raise ValueError('Source-practice initial memory/home differs')
    if practice['source'][str(mpc.BANK)]!=_hash(mpc.BANK):raise ValueError('Different direct motor field')
    initial_rows,initial_serial,initial_digest,_=checkpoint(season.CARRY.with_suffix('').with_suffix('.npz'))
    used={r['card']['id'] for r in practice['cards']};exclusions=[]
    for path in EXCLUSIONS:
        found=set(ids(_read(path)));used.update(found)
        exclusions.append(dict(path=str(path),sha256=_hash(path),ids=sorted(found)))
    eligible=[i for i,c in enumerate(old['cards']) if c['id'] not in used]
    if len(eligible)<16:raise ValueError('Fewer than16 untouched eligible historical draws; need explicit new baseline')
    banks={};source_docs=[]
    for mode in ('stereo','fused'):
        path=SOURCE/(mode+'.json.gz');doc=_read(path)
        if not doc['complete'] or len(doc['rows'])!=24 or doc['tag']!=mode or doc['plan_sha256']!=_hash(SOURCE/'protocol.json'):
            raise ValueError('Need the complete final24 actual source games')
        parent=initial_digest
        for i,row in enumerate(doc['rows']):
            if row['id']!=practice['cards'][i]['card']['id'] or row['assignment']!=i or row['memory']['before']!=parent:
                raise ValueError('Broken actually carried source history')
            if not row['complete_point']:raise ValueError('Source practice game is incomplete')
            parent=row['memory']['after']
        weight=SOURCE/doc['checkpoint'];rows,serial,digest,shapes=checkpoint(weight)
        if _hash(weight)!=doc['checkpoint_sha256'] or digest!=parent or serial!=initial_serial+24:
            raise ValueError('Final source checkpoint/serial does not match actual paid practice')
        banks[mode]=dict(path=str(weight),sha256=_hash(weight),serial=serial,digest=digest,shapes=shapes,
            source_points=24,source_returns=sum(r['score']['learner'] for r in doc['rows']),
            source24_rows=sum(t[0]=='live' and isinstance(t[1],int) and t[1]>initial_serial for _,_,t in rows))
        source_docs.append(path)
    files=(HISTORY,SOURCE/'protocol.json',*source_docs,*[Path(v['path']) for v in banks.values()],
        *EXCLUSIONS,season.CARRY,season.CARRY.with_suffix('').with_suffix('.npz'),mpc.BANK,course.OPTIC,
        course.PRACTICE,season.fresh.RISK,Path(__file__))
    plan=dict(schema='tt183_wrist_practice_memory_transfer_v1',banks=banks,
        sources={str(p):_hash(p) for p in files},ready=old['ready'],eligible_slots=eligible,
        blocks=[eligible[:8],eligible[8:16]],excluded_ids=sorted(used),exclusion_evidence=exclusions,
        original_source_serial=initial_serial,original_source_digest=initial_digest,
        parity_slot=2,required_nice=4,cap=240,budget=28,
        rule='Exclusive migration of final earned motor states/goals/tags/true serial from the same24 paired actual TT93 games. Source open-bracket hardware, wrist camera fit/readout/fusion and fixture are never imported or instantiated by the evaluator. Original stock arm/model, standard exterior-only30Hz stereo and60Hz joint actor, original uniform continuous opponent, frozen source768-row memories. No further source training, checkpoint selection, source-body port, feature transform or wrist pass. First verify standard original-CARRY historical slot2/release9060 exact actions/events/PV/q/ref/planner/motor and forbidden wrist hooks. Test first8 eligible historical32 slots in fixed order, alternate stereo/fused execution order. Historical original CARRY is the third control. If fused strict total exceeds both block1 stereo and original totals and fused zeros<=stereo zeros, run next8 fixed slots, else stop. Historical TT75 draws were public before this study but were never used by these source practice banks or wrist/carry fitting; all actual prior practice/scout IDs are excluded. Full actual native rows/zeroes, first-arrival matches and every cost retained. Weights stay frozen; no runtime sensor/hardware alteration. One nice4 native worker, serial conditions.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,plan)
    print('eligible',eligible,'blocks',plan['blocks'],'banks',banks,flush=True)


def episode(plan,slot,bank_name):
    if any(name in sys.modules for name in BANNED):raise ValueError('Source wrist/fixture code entered stock evaluation process')
    history=_read(HISTORY);card=history['cards'][slot];reference=history['rows'][slot]
    arena=mpc.arena();camera,rig,stride,lo,hi=mpc.resources(arena)
    if any(arena.model.geom(i).name.startswith('tt93_') for i in range(arena.model.ngeom)):
        raise ValueError('Source wrist fixture was ported to original body')
    calls=Counter();frames=[];observations=[];nominees=[]
    def forbidden(*args,**kwargs):
        calls['forbidden_wrist']+=1;raise ValueError('Wrist pass is forbidden in this transfer test')
    rig.wrist=SimpleNamespace(at=forbidden)
    arena.render_wrist=forbidden
    capture=camera.capture
    def stereo():
        result=capture()
        if set(result)!={'left','right'}:raise ValueError('Non-exterior image supplied')
        h=sha256()
        for key in ('left','right'):h.update(result[key].tobytes())
        frames.append(dict(tick=arena.steps,rgb_sha256=h.hexdigest()));calls['exterior_stereo']+=1
        return result
    camera.capture=stereo
    with np.load(mpc.BANK) as saved:raw=mpc.DeepField(saved,'local')
    held={history['cards'][i]['id'] for block in plan['blocks'] for i in block}
    with patch.object(mpc,'Fragments',lambda b,e:course.Carried(b,e,practice=[course.PRACTICE],held=held)):
        actor=season.Player(mpc.BANK,raw,coverage=season.fresh.shot.Coverage(_read(season.fresh.RISK)),variant='elastic',budget=28)
    if bank_name=='original':
        weight=season.CARRY.with_suffix('').with_suffix('.npz');rows,serial,digest,_=checkpoint(weight)
    else:
        meta=plan['banks'][bank_name];weight=Path(meta['path']);rows,serial,digest,_=checkpoint(weight)
        if serial!=meta['serial'] or digest!=meta['digest']:raise ValueError('Checkpoint migration changed actual source memory')
    start=process_time();wall=monotonic()
    try:
        stub=dict(rows=[None]*(serial-1)+[dict(memory=dict(after=digest))],checkpoint_sha256=_hash(weight))
        course.resume(actor,weight,stub)
        if actor.serial!=serial or actor.priors.digest()!=digest:raise ValueError('Loaded source serial or memory differs')
        loaded=list(actor.priors.online)
        if not all(np.array_equal(a,s) and np.array_equal(b,g) and t==u for (a,b,t),(s,g,u) in zip(loaded,rows,strict=True)):
            raise ValueError('Migration did not preserve all earned rows exactly')
        actor.serial+=slot
        goal_provenance={}
        for _,goals,tag in loaded:
            key=sha256(goals.tobytes()).hexdigest();goal_provenance.setdefault(key,[]).append(tag)
        normal=actor.step;retrieve=actor.priors.priors
        def step(tick,eye,x,q,ref,base):
            observations.append(dict(tick=tick,prior=None if x is None else x.tolist(),encoders=q.tolist(),reference=ref.tolist()))
            return normal(tick,eye,x,q,ref,base)
        def priors(*args,**kwargs):
            answer=retrieve(*args,**kwargs)
            for goals,online in answer:
                if not online:continue
                tags=goal_provenance.get(sha256(goals.tobytes()).hexdigest(),[])
                nominees.append(dict(tick=len(observations)-1,tags=tags,
                    source24=any(t[0]=='live' and isinstance(t[1],int) and t[1]>plan['original_source_serial'] for t in tags)))
            return answer
        with patch.object(actor,'step',step),patch.object(actor.priors,'priors',priors):
            row=mpc.play(arena,camera,rig,stride,lo,hi,plan['ready'],card,reference['shot'],raw,actor,course.OPTIC,'frozen',240)
        if actor.priors.digest()!=digest:raise ValueError('Frozen source memory changed during transfer assessment')
        return dict(slot=slot,card=card,bank=bank_name,row=row,public_observations=observations,raw_stereo=frames,
            view_calls=dict(calls),source_bank_sha256=_hash(weight),source_bank_serial=serial,
            actual_actor_serial=actor.serial,assessment_prefix_offset=slot,exact_loaded_rows=True,
            source24_nominees=sum(n['source24'] for n in nominees),nominees=nominees,
            cpu_seconds=process_time()-start,wall_seconds=monotonic()-wall,
            source_modules_absent=not any(name in sys.modules for name in BANNED),
            stock_body=dict(nbody=arena.model.nbody,ngeom=arena.model.ngeom,source_tt93_geoms=False))
    finally:
        actor.close()
        if camera.renderer._gl_context:camera.renderer._gl_context.make_current()
        camera.close();arena.close()


def canonical(row):
    return {k:digest_json(row[k]) for k in ('actions','events','score','placements','searches','memory','motor_audit','field_ticks')}


def run():
    plan=_read(PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=plan['required_nice']:raise ValueError('Use one nice4 worker')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Frozen source changed')
    if OUT.exists():raise ValueError('No selected/repeated migration assessment')
    old=_read(HISTORY);out=dict(protocol_sha256=_hash(PLAN),rows=[],complete=False,actual_controls=0)
    cpu=process_time();wall=monotonic()
    with enabled(),mpc.centered(plan['ready']):
        proof=episode(plan,plan['parity_slot'],'original')
        out['actual_controls']+=len(proof['row']['actions'])
        expected=old['rows'][plan['parity_slot']]
        keys={k:canonical(proof['row'])[k]==canonical(expected)[k] for k in canonical(expected)}
        keys['planner_except_cpu']=digest_json({k:v for k,v in proof['row']['planner'].items() if k!='search_cpu_s'})==digest_json({k:v for k,v in expected['planner'].items() if k!='search_cpu_s'})
        keys['all_public_PV_q_ref']=proof['public_observations']==[{k:d[k] for k in ('tick','prior','encoders','reference')} for d in expected['forward_observer']['decisions']]
        keys['no_wrist_pass']=proof['view_calls'].get('forbidden_wrist',0)==0 and proof['source_modules_absent']
        out['parity']=dict(proof=proof,checks=keys);out.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-wall);_write(OUT,out)
        print('stock parity',keys,flush=True)
        if not all(keys.values()):raise ValueError('Original no-wrist historical stock parity failed')
        for block_index,slots in enumerate(plan['blocks']):
            for slot in slots:
                record=dict(slot=slot,arms={});out['rows'].append(record)
                for name in (('stereo','fused') if slot%2==0 else ('fused','stereo')):
                    result=episode(plan,slot,name);record['arms'][name]=result
                    out['actual_controls']+=len(result['row']['actions'])
                    out.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-wall);_write(OUT,out)
                    print('transfer',slot,name,old['cards'][slot]['id'],result['row']['score']['learner'],len(result['row']['actions']),flush=True)
                for name,result in record['arms'].items():
                    result['opening_match_to_original']={key:digest_json(result['row']['placements']['delivered'][0][key])==digest_json(old['rows'][slot]['placements']['delivered'][0][key])
                        for key in ('far_contact','near_bounce','receive_line')} if result['row']['placements']['delivered'] and old['rows'][slot]['placements']['delivered'] else None
                _write(OUT,out)
            if block_index==0:
                first=out['rows'];sums={name:sum(r['arms'][name]['row']['score']['learner'] for r in first) for name in ('stereo','fused')}
                sums['original']=sum(old['rows'][i]['score']['learner'] for i in slots)
                zeros={name:sum(r['arms'][name]['row']['score']['learner']==0 for r in first) for name in ('stereo','fused')}
                eligible=sums['fused']>max(sums['stereo'],sums['original']) and zeros['fused']<=zeros['stereo']
                out['block1_gate']=dict(totals=sums,zeros=zeros,advance=eligible);_write(OUT,out)
                if not eligible:out['stopped']='Frozen wrist-practice memory did not pass predeclared block1 transfer gate';break
    out.update(complete=True,cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-wall)
    _write(OUT,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('seal','run'))
    args=parser.parse_args();seal() if args.mode=='seal' else run()
