"""Diverse matched actual motor practice, with frozen whole-game exams reserved."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt573_motor_practice as T,tt573_effect_choice as F
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A=T.A;ROOT=T.ROOT;OUT=ROOT/'expanded';PLAN=ROOT/'expanded-protocol.json';SEED=5736419


def records(path,role):
    z=_read(path)
    if not z['complete']:return []
    rows=[];parent=z['points'][0]['card']['id']
    for pi,q in enumerate(z['points']):
        for leg,d in enumerate(q['placements']['delivered'][:9]):
            if not d['near_bounce']or not d['far_contact']:continue
            r=A.receipts.pair_result(q,leg)
            if r is None:continue
            end=d['near_contact']or q['terminal']
            if end['step']<=d['far_contact']['step']:continue
            rows.append(dict(id=q['card']['id'],parent_id=parent,origin=str(path),origin_role=role,point=pi,leg=leg,
                width=q['card']['exposure'],early=d['far_contact']['step'],late=end['step'],arrival=r['incoming'],
                archived='paid'if r['legal']else q['terminal']['reason'],archived_next=r['next_legal'],
                archived_powered=r['powered'],recent=role.startswith('tt575')))
    return rows


def seal():
    if PLAN.exists():return check()
    p=T.check();source=A.check();deny={c['id']for c in p['practice']+p['held']}
    deny.update(c['id']for c in source['acquisition'])
    for c in source['retention']:
        deny.update(z['card']['id']for z in _read(Path(c['source']))['points'])
    for c in A.skill.check()['fit']+A.skill.check()['held']:deny.add(c['id'])
    paths=[]
    for directory,prefix,role in (
        ('tt556_relative_replication','fresh','learned'),('tt565_committed_course','train','tt553'),
        ('tt568_full_streaks','fresh','tt553'),('tt571_actuated_course','frozen-fresh','tt553')):
        paths.extend((Path('artifacts')/directory/f'{prefix}-{i:02}-{role}.json.gz','tt553')for i in range(24))
    # One actual recent learner per enrolled stream, chosen without its score.
    roles=('all','paid','frozen')
    paths.extend((Path('artifacts/tt575_fresh_fault_credit')/f'{roles[i%3]}-{i:02}.json.gz',f'tt575-{roles[i%3]}')for i in range(24))
    corpus=[r for f,role in paths for r in records(f,role)
            if r['id']not in deny and r['parent_id']not in deny]
    chosen=[];used=set();used_parent=set()
    def pick(candidates,n,tag,group):
        candidates=sorted(candidates,key=lambda c:digest_json([SEED,tag,c['parent_id'],c['id'],c['leg']]))
        n0=len(chosen)
        for c in candidates:
            if c['id']in used or c['parent_id']in used_parent:continue
            chosen.append(dict(c,lesson=group));used.add(c['id']);used_parent.add(c['parent_id'])
            if len(chosen)-n0==n:break
        return len(chosen)-n0
    enrollment=[]
    # Scarce genuinely successful deep approaches are reserved first.  Their
    # no-change and harmful alternatives have equal weight to actual repairs.
    for width in A.WIDTHS:
        pool=[c for c in corpus if c['width']==width and c['leg']>=2 and c['archived']=='paid'
              and c['archived_powered']and c['archived_next']]
        recent=pick([c for c in pool if c['recent']],4,('deep-recent',width),'deep_paid')
        n=pick(pool,8-recent,('deep-rest',width),'deep_paid')
        if recent+n!=8:raise ValueError(f'Only{recent+n} distinct {width} deep paid roots')
        enrollment.append(dict(group='deep_paid',width=width,recent=recent,total=8))
    for width in A.WIDTHS:
        pool=[c for c in corpus if c['width']==width and c['archived']!='paid']
        recent=pick([c for c in pool if c['recent']],4,('fault-recent',width),'actual_fault')
        n=pick(pool,8-recent,('fault-rest',width),'actual_fault')
        if recent+n!=8:raise ValueError(f'Only{recent+n} distinct {width} actual fault roots')
        enrollment.append(dict(group='actual_fault',width=width,recent=recent,total=8))
    # Remaining ordinary reaches are drawn without their eventual outcome.
    for width in A.WIDTHS:
        pool=[c for c in corpus if c['width']==width]
        n=pick(pool,16,('ordinary',width),'ordinary')
        if n!=16:raise ValueError(f'Only{n} remaining distinct {width} ordinary roots')
        enrollment.append(dict(group='ordinary',width=width,total=16))
    # Interleave the strata and widths so partial acquisition is also useful.
    chosen.sort(key=lambda c:digest_json([SEED,'order',c['id']]))
    for i,c in enumerate(chosen):c['index']=i
    with patch.multiple(A.roster,ROOT=ROOT,SEED=SEED,NEW={'fresh':24}):decks,n=A.roster.fresh_decks()
    exam=decks['fresh'];examids={c['id']for c in exam['assessment']}|set(exam['continuation_ids'])
    if examids&(deny|used|used_parent):raise ValueError('Whole-game exam overlaps acquired or previous held body states')
    old=[]
    for i,c in enumerate(source['retention']):
        baseline=A.ROOT/f'frozen-retention-{i:02}-tt553.json.gz';z=_read(baseline)
        if not z['complete']:raise ValueError('Old whole baseline incomplete')
        if{v['card']['id']for v in z['points']}&used:raise ValueError('Old whole retention enters practice')
        old.append(dict(c,index=i,baseline=str(baseline),score=z['returns']))
    files=[Path(__file__),T.PLAN,Path(T.__file__),F.PLAN,Path(F.__file__),A.PLAN,A.skill.MODEL,
           *[Path(c['origin'])for c in chosen],*[Path(c['baseline'])for c in old]]
    out=dict(schema='tt573-expanded-64-release-actual-paired-motor-effects-v1',seed=SEED,practice=chosen,
        initial_practice=p['practice'],permanently_held=p['held'],enrollment=enrollment,
        deck=exam,old=old,old_origins=source['retention_origins'],n_registry_files=n,
        pins={str(f):_hash(f)for f in files},names=T.NAMES,intents=T.INTENTS.tolist(),budget=T.BUDGET,
        selection='64 distinct attained games and target releases:16 deep paid-and-followed,16 actual faults, '
            '32 outcome-unconditioned remaining reaches, balanced by assigned width for acquisition only. '
            'Prefer up to4 recent TT575 learner roots per width in each enriched stratum. One TT575 '
            'actual role per stream chosen by indexmod3 without score. Every game contributes at most one '
            'target. No first-stage9held, prior TT571 matched root, old whole retention or source-model '
            'fit/held root enters the new64. All actual zero/gain/loss/following ties retained equally.',
        intervention='All13 unchanged fixed public-feedback options from TT573. Exact source signed prefix '
            'reconstructs actual pupil body. Newly actual zero is common paired comparator even if source '
            'was another online learner. No hypothetical candidate score or geometric outcome teaches '
            'payment. Full outward public samples and aligned base/issued controls saved once for both '
            'the discrete choice and independent continuous effect readout. Zero and first fork repeated '
            'per worker before reuse. No new camera or planner is in deployed actor.',
        resource_bound='832 actual suffixes, cap300 controls each; prefix once/root plus3duplicatezero proofs. '
            'Forecast from first130trials:~1100CPU seconds including prefixes, about6min on3cores; '
            'all elapsedCPU/wall charged. No gain/duration/sign sweep. All modes retained. '
            'Native 24fresh full streaks plus12old complete continuations per fitted candidate, exact '
            'TT553 fresh control (old verified scores reusable). Both candidates share same sealed deck. '
            'Natural endings/win-carry; no outcome-based exam truncation. Frozen exam first; later '
            'branchless point-end online carry requires a separate declared course.')
    OUT.mkdir(parents=True,exist_ok=True);_write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT573 expanded source changed:{f}')
    return p


class TimedMotor(T.Motor):
    def __init__(self,s,theta,old):
        super().__init__(s,theta,old);self.tick=s['cut']['t'];self.commands={}
    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        send=super().__call__(unused,x,q,ref,stride,lo,hi,u,prev)
        self.commands[self.tick]=dict(t=self.tick,base=u.tolist(),issued=send.tolist(),actual_delta=(send-u).tolist())
        self.tick+=1;return send


def dest(c,k):return OUT/f"acq-{c['index']:03}-{k:02}.json.gz"


def play(core,part,parts):
    p=check();os.sched_setaffinity(0,{core});old=_read(A.skill.MODEL)
    cpu,wall=process_time(),perf_counter();A.S.C.worker([core]);verified=False
    for c in p['practice']:
        if c['index']%parts!=part or all(dest(c,k).exists()for k in range(13)):continue
        with patch.object(A.S.M.C.core,'draw',A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            s=A.snapshot(c)
            if s is None:
                _write(OUT/f"unreached-{c['index']:03}.json",dict(case=c,reason='no_reached_public_cue',protocol=_hash(PLAN)))
                print('TT573 EXPANDED unreached',c['index'],c['id'],flush=True);continue
            _write(OUT/f"prefix-{c['index']:03}.json",dict(case=c,cut=s['cut'],prefix_cpu_s=s['prefix_s'],protocol=_hash(PLAN)))
            for k in range(13):
                f=dest(c,k)
                if f.exists():continue
                motor=None
                if k==0:z=A.branch(c,'zero',None,{},s)
                else:
                    motor=TimedMotor(s,T.INTENTS[k],old)
                    with patch.object(A.skill,'direct',motor):z=A.branch(c,'paired',None,{'paired':None},s)
                commands={}if motor is None else motor.commands
                z.update(protocol=_hash(PLAN),case=c['id'],intent_index=k,intent_name=T.NAMES[k],
                    intent=T.INTENTS[k].tolist(),primitive_trace=[]if motor is None else motor.trace,
                    command_trace=[commands.get(v['t'],dict(t=v['t'],base=u,issued=u,actual_delta=[0.]*6))
                                   for v,u in zip(z['public_suffix'],z['actual_suffix'],strict=True)])
                if not verified and k==0:
                    other=A.branch(c,'zero',None,{},s);fields=('actual_suffix','events','placements','target','public_suffix')
                    same={key:digest_json(z[key])==digest_json(other[key])for key in fields}
                    if not all(same.values()):raise ValueError('Expanded worker suffix restore differs')
                    _write(OUT/f'restore-proof-{part}.json',dict(case=c['id'],match=same,controls=len(other['actual_suffix']),
                        cpu_s=other['cpu_s'],protocol=_hash(PLAN)));verified=True
                _write(f,z)
                print('TT573 EXPANDED',c['index'],c['id'],c['lesson'],c['width'],T.NAMES[k],z['scorable'],z.get('target'),flush=True)
    _write(OUT/f'clock-{part}.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play'))
    a.add_argument('--core',type=int,default=1);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    q=a.parse_args()
    if q.task=='seal':
        p=seal();print(_hash(PLAN),Counter((c['lesson'],c['width'],c['recent'])for c in p['practice']),flush=True)
    else:play(q.core,q.part,q.parts)
