"""Fixed held physical falsifier for an early learned body correction."""
import argparse
from ast import literal_eval
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import os
from time import monotonic,process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt172_early_body as learned
from . import tt38_joint_mpc as mpc
from . import tt42_learning_course as course
from . import tt46_continuous_season as season
from .tt54_training_speedups import enabled
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=learned.ROOT
PLAN=ROOT/'protocol.json'
OUT=ROOT/'paired.json.gz'
SOURCE=Path('artifacts/tt46_season/learning-24.json.gz')
CASES=((9,0),(11,0),(20,0),(2,8),(14,7))


def load_bank(path):
    with np.load(path) as data:
        return list(zip(data['states'],data['goals'],map(literal_eval,data['tags']),strict=True)),int(data['serial'])


def bank_model(rows,serial):
    memory=mpc.Fragments.__new__(mpc.Fragments);memory.online=deque(rows,maxlen=768)
    return SimpleNamespace(priors=memory,serial=serial)


def seal():
    if PLAN.exists():raise ValueError('Do not alter frozen intervention')
    source=_read(SOURCE);bank,serial=load_bank(season.CARRY.with_suffix('').with_suffix('.npz'))
    cases={i:leg for i,leg in CASES};records={}
    for start in (0,12):
        final,clock=load_bank(Path(f'artifacts/tt46_season/learning-{start+12}.npz'))
        counts=[r['planner'].get('credited_fragments',0) for r in source['rows'][start:start+12]]
        total=sum(counts)
        if total>=768 or clock!=serial+start+12:raise ValueError('Insufficient exact memory overlap')
        prior=bank_model(bank,serial+start)
        if not all(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]) and a[2]==b[2]
                   for a,b in zip(bank[-(768-total):],final[:-total],strict=True)):
            raise ValueError('Broken actual checkpoint overlap')
        cursor=len(final)-total
        for i,count in enumerate(counts,start):
            row=source['rows'][i]
            if prior.priors.digest()!=row['memory']['before']:raise ValueError('Wrong actual pregame memory')
            if i in cases:
                target=ROOT/f'pregame-{i}.npz';checksum=course.save(prior,target)
                records[i]=dict(index=i,leg=cases[i],card=source['cards'][i],shot=row['shot'],
                    pregame=str(target),pregame_sha256=checksum,serial=prior.serial,
                    memory=prior.priors.digest())
            prior.priors.online.extend(final[cursor:cursor+count]);cursor+=count;prior.serial+=1
            if prior.priors.digest()!=row['memory']['after']:raise ValueError('Wrong recovered actual reward update')
        bank=list(prior.priors.online)
    gate_data=_read(learned.WARNING/'exam.json.gz')
    selected=[]
    for i,leg in CASES:
        case=records[i];case['expected_gate']=gate_data['games'][i]['examples'][leg]['cues']['0.65']
        case['diagnostic_original_paid']=gate_data['games'][i]['examples'][leg]['paid']
        selected.append(case)
    files=(SOURCE,learned.FIT,learned.ROOT/'fit.json',learned.WARNING/'readouts.npz',
           learned.WARNING/'train.json.gz',learned.WARNING/'exam.json.gz',
           season.CARRY,mpc.BANK,course.PRACTICE,course.OPTIC,Path(__file__),Path(learned.__file__))
    plan=dict(schema='tt172_early_body_transition_v1',cases=selected,ready=source['ready'],
        sources={str(p):_hash(p) for p in files},nice=3,
        parameters=dict(gain=learned.GAIN,bound_rad=learned.BOUND,window_controls=learned.WINDOW,
            warning_threshold=.5,warning_gate=.65,handoff_y=-.25),
        rule='One fixed true-reward-trained signed early body-velocity contrast, no classifier retraining. Initial2 exact held first-offer warnings on9230/15456. If neither produces >.005rad actual encoder separation before handoff AND >.02 normalized command separation within12controls, stop first-stage authority failure. Otherwise complete held first-offer11667, first false warning11242/leg8, and slow warning6903/leg7. All5 release IDs disjoint from48 training. This is a known-warning mechanism diagnostic, not new warning generalization. Every wrong warning, abstention, failure and cost counts. Both arms resume the exact source pregame768-row memory and standard actor, ordinary live credit until target opportunity. Baseline must reproduce archived source prefix; all pre-intervention actions and exact frozen classifier inputs must match. One intervention/game; no native event/shot/source label enters controller. Stop after target opportunity pays or natural miss; no retry/radius/duration/gain sweep. Compare actual same-offer far contact/table bounce/receive-line and legal own payment. Full ordinary closed loop runs throughout and resumes by12controls or observed y<=-.25 before stock late search. One nice3 native worker.')
    _write(PLAN,plan)


def episode(plan,case,mode):
    arena=mpc.arena();camera,rig,stride,lo,hi=mpc.resources(arena)
    with np.load(mpc.BANK) as saved:raw=mpc.DeepField(saved,'local')
    with patch.object(mpc,'Fragments',lambda b,e:course.Carried(b,e,practice=[course.PRACTICE],held={c['card']['id'] for c in plan['cases']})):
        actor=season.Player(mpc.BANK,raw,coverage=season.fresh.shot.Coverage(_read(season.fresh.RISK)),variant='elastic',budget=28)
    controller=learned.Correction(enabled=mode=='correction');observations=[]
    start=process_time();wall=monotonic()
    try:
        stub=dict(rows=[None]*(case['serial']-1)+[dict(memory=dict(after=case['memory']))],checkpoint_sha256=case['pregame_sha256'])
        course.resume(actor,Path(case['pregame']),stub)
        normal_step=actor.step;normal_exchange=arena.exchange
        def step(tick,eye,x,q,reference,base):
            original=normal_step(tick,eye,x,q,reference,base)
            output=controller.apply(tick,x,q,reference,original)
            observations.append(dict(tick=tick,x=None if x is None else x.tolist(),q=q.tolist(),
                reference=reference.tolist(),ordinary=original.tolist(),issued=output.tolist()))
            return output
        def exchange(*args,**kwargs):
            result=normal_exchange(*args,**kwargs)
            # Only the public scalar own-hit scaffold reaches the controller.
            controller.reward(any(e['kind']=='legal_return' and e['side']==1 for e in result[-1]['events']))
            return result
        with patch.object(actor,'step',step),patch.object(arena,'exchange',exchange):
            row=mpc.play(arena,camera,rig,stride,lo,hi,plan['ready'],case['card'],case['shot'],raw,actor,
                course.OPTIC,'live',2*(case['leg']+1))
        return dict(row=row,gates=controller.notes,correction_commands=controller.commands,
            handoff=controller.handoff,observations=observations,stride=stride.tolist(),
            cpu_seconds=process_time()-start,wall_seconds=monotonic()-wall)
    finally:
        actor.close()
        if camera.renderer._gl_context:camera.renderer._gl_context.make_current()
        camera.close();arena.close()


def contrast(case,arms,source):
    a,b=[arms[k] for k in ('stock','correction')];cold,warm=a['row'],b['row']
    old=source['rows'][case['index']]
    if cold['actions']!=old['actions'][:len(cold['actions'])]:raise ValueError('Stock source motion mismatch')
    expected=[e for e in old['events'] if e['time']<=cold['events'][-1]['time']+1.e-8]
    if digest_json(cold['events'])!=digest_json(expected):raise ValueError('Stock source native-event mismatch')
    gate=next((r for r in b['gates'] if r['acted']),None)
    if gate is None:return dict(acted=False,authority=False,cold=0,warm=0,reason='public warning abstained')
    expected=case['expected_gate']
    if gate['tick']!=expected['tick'] or gate['ball']!=expected['ball'] or gate['q']!=expected['q'] or gate['lag']!=expected['lag']:
        raise ValueError('Actual first-stage body/camera inputs do not match frozen warning source')
    first=next((i for i,(x,y) in enumerate(zip(cold['actions'],warm['actions'])) if x!=y),None)
    pre=all(x==y for x,y in zip(cold['actions'][:gate['tick']],warm['actions'][:gate['tick']],strict=True))
    if not pre:raise ValueError('Intervention changed a control before public warning')
    n=min(len(a['observations']),len(b['observations']),gate['tick']+learned.WINDOW+1)
    qdiff=np.asarray([b['observations'][i]['q'] for i in range(gate['tick'],n)])-np.asarray([a['observations'][i]['q'] for i in range(gate['tick'],n)])
    udiff=np.asarray(warm['actions'][gate['tick']:n])-np.asarray(cold['actions'][gate['tick']:n])
    offers=[next((v for v in r['placements']['delivered'] if v['leg']==case['leg']),None) for r in (cold,warm)]
    match=all(v is not None for v in offers) and all(digest_json(offers[0][k])==digest_json(offers[1][k]) for k in ('far_contact','near_bounce','receive_line'))
    qmax=float(np.max(abs(qdiff))) if qdiff.size else 0.;umax=float(np.max(abs(udiff))) if udiff.size else 0.
    return dict(acted=True,first_different_control=first,exact_prefix=pre,same_incoming=match,
        cold=int(bool(offers[0] and offers[0]['near_landed'])),warm=int(bool(offers[1] and offers[1]['near_landed'])),
        maximum_early_encoder_separation_rad=qmax,maximum_early_command_separation=umax,
        authority=bool(qmax>.005 and umax>.02),gate=gate,
        first_bounce_native_parity=bool(offers[0] and offers[1] and digest_json(offers[0]['near_bounce'])==digest_json(offers[1]['near_bounce'])))


def run():
    plan=_read(PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=3:raise ValueError('One nice3 worker required')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Frozen source changed')
    if OUT.exists():raise ValueError('Do not select/repeat intervention outcomes')
    source=_read(SOURCE);out=dict(protocol_sha256=_hash(PLAN),rows=[],complete=False,actual_controls=0)
    begun=process_time();wall=monotonic()
    with enabled(),mpc.centered(plan['ready']):
        for index,case in enumerate(plan['cases']):
            record=dict(case=case,arms={});out['rows'].append(record)
            for mode in (('stock','correction') if index%2==0 else ('correction','stock')):
                record['arms'][mode]=episode(plan,case,mode)
                out['actual_controls']+=len(record['arms'][mode]['row']['actions'])
                out.update(cpu_seconds=process_time()-begun,wall_seconds=monotonic()-wall)
                _write(OUT,out);print(index,case['card']['id'],mode,record['arms'][mode]['row']['score']['learner'],flush=True)
            record['contrast']=contrast(case,record['arms'],source);_write(OUT,out)
            print('contrast',record['contrast'],flush=True)
            if index==1 and not any(r['contrast']['authority'] for r in out['rows']):
                out['stopped']='Neither initial physical warning had early body authority';break
    out.update(complete=True,cpu_seconds=process_time()-begun,wall_seconds=monotonic()-wall)
    _write(OUT,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('seal','run'))
    a=parser.parse_args();seal() if a.mode=='seal' else run()
