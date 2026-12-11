"""One-worker genuine new population and complete held older-skill comparison."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt585_episodic_memory as M,tt585_episodic_player as actor
from . import tt571_public_online as credit
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=M.ROOT;OUT=ROOT/'whole';PLAN=ROOT/'whole-protocol.json';ROLES=('base','repair','episodic');SEED=5850711
A=M.acquired.A


def seal():
    if PLAN.exists():return check()
    m=M.check();gate=_read(ROOT/'cheap-results.json')
    if not gate['native_gate']or gate['memory']!=_hash(M.MODEL):raise ValueError('No fixed episodic repair/paid admission')
    source=M.acquired.check();exp=_read(M.old.whole.PLAN)
    with patch.multiple(A.roster,ROOT=ROOT,SEED=SEED,NEW={'fresh':24}):decks,n=A.roster.fresh_decks()
    d=decks['fresh'];ids={c['id']for c in d['assessment']}|set(d['continuation_ids'])
    trained={v for c in m['cases']for v in (c['id'],c.get('parent_id',c['id']))}
    if ids&(set(m['excluded_ids'])|trained):raise ValueError('Fresh physical start overlaps practiced or held parent')
    other=_read(Path('artifacts/tt584_population_motor/protocol.json'))
    reserved={v for deck in other['decks'].values()for v in [*deck['continuation_ids'],*[c['id']for c in deck['assessment']]]}
    if ids&reserved:raise ValueError('TT584 population/reserve overlap')
    files=[Path(__file__),Path(actor.__file__),M.PLAN,M.MODEL,M.META,ROOT/'cheap-results.json',ROOT/'memory-audit.json',
           M.old.PLAN,M.old.whole.PLAN,Path(M.old.whole.__file__),Path(A.roi.__file__),Path(A.S.C.NEAR.local.partner.__file__)]
    p=dict(schema='tt585-frozen-earned-episodic-baseline-retention-v1',roles=ROLES,deck=d,old=source['old'],old_origins=source['old_origins'],
        registry_inputs=n,pins={str(f):_hash(f)for f in files},
        assessment='24 genuinely unused original continuous full starts,12perwidth, allthreefrozenroles '
            'baseTT553/frozenTT583centerrepair/episodiccompetition. Same originalTT478,30Hzstereo/60Hz '
            'encoders, exactTT546ROIandTT510runtime. Naturalwhole-streakfaultorlegitimatewin-carry '
            'on own16reservedserves. No actionfork, state reset insidepoint, teacher, fittedupdate or '
            'score-dependent stopping. All24run for eachrole regardless of result.',
        retention='All12previously earned complete oldgames are whole-parent excluded from memory. '
            'Actually replaybaseall12 with dense public logging; require originalactions/events/placements '
            'and completecount exact. Frozenepisodic plays all12. Verifiedhistoricalrepair38reused '
            'after one currentrole-parity sentinel. Practiced559receives/56parents not called heldoldskill.',
        input_proof='At each causally observed phase0cue, clone only the pre-command public baseline '
            'state. Query actualreferenceandzero-reference twins without actuating them. True-reference '
            'twin must equal the actually producedbaselinecommand bitforbit. Policy always matches '
            'using realreferenceandactualbaselineproposal. Dummy is diagnostic only. Store realpublic '
            'inputs, signedcommands, closest rewarded/failed episode provenance, actualownaward '
            'credit and per-window decisions. Baselineoldsuccessfuldecisions separately audited.',
        interpretation='Primary goal: genuine new paid/answered repairs with meaningful previousskill '
            'retention and whole new-population median/zero/continuation evidence. Report even if '
            'stockwins. Dense positive interpolation and cheapknowncounterfactuals are not fullgame '
            'proof. Nativeaction/clearanceproofs for actualnewgain and paidloss/retention as feasible.')
    OUT.mkdir(exist_ok=True);_write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'Changed TT585 frozen endpoint:{f}')
    return p


def path(stage,i,role):return OUT/f'{stage}-{i:02}-{role}.json.gz'


def context(p,stage,i):
    if stage=='fresh':return p['deck'],i,p['deck']['assessment'][i]['id']
    r=p['old'][i];return p['old_origins'][r['key']],r['original_index'],r['id']


def stream(p,memory,stage,i,role):
    d,k,ident=context(p,stage,i);f=path(stage,i,role)
    z=_read(f)if f.exists()else dict(protocol=_hash(PLAN),stage=stage,index=i,id=ident,role=role,points=[],returns=0,complete=False)
    if z['protocol']!=_hash(PLAN):raise ValueError('Another frozen endpoint owns this receipt')
    if z.get('censored'):return z
    A.S.match.verify_stream(z,d,k)
    while not z['complete']:
        j=len(z['points']);card,shot=A.S.match.serve(d,k,j);player=actor.Player(role,memory)
        q=M.old.whole.C.game.episode(card,shot,j,z['returns'],player)
        q['public_control']=player.public_rows
        feedback,ambiguity=credit.settle(q);q['public_reward_feedback']=feedback;q['ambiguous_reward_windows']=ambiguity
        q=A.S.C.servo.util.normalize(q);z['points'].append(q)
        if q['reason']=='timeout':z.update(censored=True,observed_returns=z['returns']+len(q['counted_times']))
        else:z.update(returns=q['closing_count'],complete=q['reason']=='arm_fault');A.S.match.verify_stream(z,d,k)
        _write(f,z)
        if z.get('censored'):break
    print('TT585 WHOLE',stage,i,ident,role,z['returns'],z['complete'],z.get('censored',False),flush=True)
    return z


def verify_old(p,z,i,role):
    f=Path(p['old'][i]['baseline'])if role=='base'else M.old.whole.path('old',i,'center')
    old=_read(f);same={key:digest_json([r[key]for r in z['points']])==digest_json([r[key]for r in old['points']])
                      for key in ('actions','events','placements','counted_times','terminal')}
    if not all(same.values())or z['returns']!=old['returns']:raise ValueError(f'Actual old {role} is not the original field: {same}')
    return dict(id=z['id'],role=role,source=str(f),sha256=_hash(f),score=z['returns'],match=same)


def play():
    p=check();os.sched_setaffinity(0,{1});cpu,wall=process_time(),perf_counter();A.S.C.worker([1]);memory=M.Memory();parity=[]
    # These actual complete protected baseline games also supply honest
    # true-reference/dummy diagnostics. They never update the frozen memory.
    for i in range(12):parity.append(verify_old(p,stream(p,memory,'old',i,'base'),i,'base'))
    sentinel=min(range(12),key=lambda i:_read(M.old.whole.path('old',i,'center'))['returns'])
    parity.append(verify_old(p,stream(p,memory,'old',sentinel,'repair'),sentinel,'repair'))
    _write(ROOT/'literal-parity.json',dict(protocol=_hash(PLAN),rows=parity))
    for i in range(24):
        order=ROLES[i%3:]+ROLES[:i%3]
        for role in order:stream(p,memory,'fresh',i,role)
    for i in range(12):stream(p,memory,'old',i,'episodic')
    _write(ROOT/'whole-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=1))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play'));q=a.parse_args()
    if q.task=='seal':p=seal();print(_hash(PLAN),[c['id']for c in p['deck']['assessment']],flush=True)
    else:play()
