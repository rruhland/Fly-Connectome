"""Genuinely online paired ordinary vs middle-low later practice with public capture."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import (tt328_continuous_feedback as control, tt335_middle_low_supply as base,
               tt338_natural_middle_low as supply)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt340_middle_low_practice')
PLAN=ROOT/'protocol.json'
GAME=base.GAME
SOURCE=base.native.SOURCE
ORIGINAL=base.ORIGINAL
SEED=340021226
N=8
REUSE=8
EXTRA_ORDINARY=6
PROB=.60
CAP=GAME.CAP
LATER_CAP=5  # far, own, target far, own, real powered follow-up
PRACTICE=('ordinary-live','mixed-live')


def tape(role):return ROOT/(role+'.json.gz')


def deck(kind):return ROOT/(kind+'-plan.json')


def composite(c,leg,fallback=True):
    if not leg or np.random.default_rng([int(c['reply_seed']),int(leg),SEED,42]).random()>=PROB:
        return ORIGINAL(c,leg,fallback)
    return supply.proposals(c,leg,fallback)


def later_evaluation(c,leg,fallback=True):
    return supply.proposals(c,leg,fallback) if leg==1 else ORIGINAL(c,leg,fallback)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['inputs'].items()):raise ValueError('Immutable actual training/assignment source changed')
    return p


def seal():
    if PLAN.exists():return checked()
    supply_plan=supply.checked();release=_read(supply.RELEASE)
    if (release['protocol_sha256']!=_hash(supply.PLAN) or release['screen_sha256']!=_hash(supply.SCREEN) or
        release['physical_sha256']!=_hash(supply.TAPES) or not release['summary']['advance']):
        raise ValueError('Practice requires actual independent physical middle-low supply')
    ref=base.low.pool; shots=ref.measured_launches(GAME.FEEDS)
    _,_,seeds,excluded,bounds,_=ref.reference.candidate_pool(); hist=set(GAME.manifests(before=340))
    hist.add(Path('artifacts/tt332_rejoin_diagnostic/prospective.json'))
    maybe=Path('artifacts/tt339_achieved_inverse/protocol.json')
    if maybe.exists():hist.add(maybe)
    for f in sorted(hist):
        for c in GAME.fresh.records(_read(f)):
            i=c.get('id',c.get('release'))
            if i in shots:excluded.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    excluded.update(c['id'] for c in supply_plan['frozen_invites'])
    old=control.checked(); reused=control.finished('stock')
    if reused['carry_sha256']!=_hash(SOURCE):raise ValueError('Reused ordinary before role must share exact FIFO entrance')
    excluded.update(c['id'] for c in old['assessment'])
    rng=np.random.default_rng(SEED)
    valid=sorted(ref.eligible(shots,excluded,bounds),key=lambda i:ref.rotate(shots[i])['pos_x'])
    groups=list(np.array_split(valid,4)); layouts={}
    def seed():
        while (r:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(r);return r
    for role,amount in [('practice',N),('new-later',N),('fresh-ordinary',EXTRA_ORDINARY)]:
        lengths=np.full(4,amount//4,dtype=int); lengths[:amount%4]+=1
        ids=[]
        for j,n in enumerate(lengths):
            selected=rng.choice(groups[j],n,replace=False);ids.extend(map(int,selected));groups[j]=np.setdiff1d(groups[j],selected)
        rng.shuffle(ids)
        cards=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
        layouts[role]=dict(cards=cards,shots={str(i):ref.rotate(shots[i]) for i in ids},measurements={str(i):shots[i] for i in ids})
    reused_cards=old['assessment'][:REUSE]
    layouts['reused-ordinary']=dict(cards=reused_cards,shots={str(c['id']):old['shots'][str(c['id'])] for c in reused_cards},
                                    existing_before_tape=str(control.tape('stock') if hasattr(control,'tape') else control.ROOT/'stock.json.gz'))
    pins=(supply.PLAN,supply.SCREEN,supply.TAPES,supply.RELEASE,Path(supply.__file__),Path(__file__),
          Path(GAME.opponent.__file__),Path(base.native.driver.__file__),GAME.opponent.ATLAS,GAME.opponent.ROUTES,*GAME.opponent.OFFER_SOURCES,
          SOURCE,GAME.weights(SOURCE),control.PLAN,control.ROOT/'stock.json.gz',GAME.FEEDS,GAME.COURSE.OPTIC)
    p=dict(schema='tt340-active-later-middle-low-learning',inputs={str(f):_hash(f) for f in pins},
           layouts=layouts,excluded_measurement_ids=sorted(excluded),historical_manifests_sha256={str(f):_hash(f) for f in sorted(hist)},
           source_ready=reused['ready'],seed=SEED,cap=CAP,later_cap=LATER_CAP,mixture_probability=PROB,
           course='Two real online full courses on eight fixed previously unallocated measured launches and independent new '
                  'opponent seeds. Both start from the exact TT296 FIFO, keep all starts and actual outcomes, and write '
                  'the ordinary joint/optical archive only on true legal own scores. No aim/teacher feature to the arm. '
                  'Changes apply only to independently seeded .60 of later proposal menus, preserving the ordinary first '
                  'flight and unmodified fallback suffix. No policy learns from the sealed held sets.',
           evaluations='Old paired ordinary first eight TT328 retain the original complete frozen same-entrance control. '
                       'Compare both new frozen trained banks to it; this is reused held, not unseen. Separately evaluate '
                       'all eight genuinely new later assignments with shared entrance policy until the first genuine own '
                       'score, then read the frozen trained or entry prior without resetting any native/public/planner state. '
                       'Forced independently drawn TT338 options on later leg 1, ordinary for remaining replies. Verify exact '
                       'actual later incoming identity and report both strict true contacts and complete uncensored flight. '
                       'If old cohort median and total both improve over entrance, open the sealed six entirely fresh '
                       'ordinary full points before any promotion. No shots added/replaced by outcome.',
           public_format='Per-control [tick,current causal stereo-derived six-vector/null,actual measured encoder vector,'
                         'actual issued normalized command,own previous issued actuator reference]. Legal score messages '
                         'are just [side,time]. Complete every visible/missed control on all training starts; native '
                         'positions, actual contact labels and referee outcomes live separately in verification tapes.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    for name in ('practice','new-later','reused-ordinary','fresh-ordinary'):
        layout=layouts[name];sub=dict(assessment=layout['cards'],shots=layout['shots'],
                     cap=LATER_CAP if name=='new-later' else CAP,source_protocol_sha256=_hash(PLAN))
        if name=='practice':sub.update(practice=layout['cards'],min_practice_starts=N,dose=10**8)
        _write(deck(name),sub)
    print({r:[c['id'] for c in v['cards']] for r,v in layouts.items()},flush=True)
    return p


def confirm(role):
    p=checked(); s=tape(role); d=_read(s); w=GAME.weights(s)
    if (d['cards']!=p['layouts']['practice']['cards'] or len(d['rows'])!=N or d['mode']!='live' or
        d['carry_sha256']!=_hash(SOURCE) or d['cap']!=CAP or d['plan_sha256']!=_hash(deck('practice')) or
        d['checkpoint_sha256']!=_hash(w)):
        raise ValueError('Training cannot advance from an incomplete or different course')
    proof=_read(SOURCE)['rows'][-1]['memory']['after']
    for r in d['rows']:
        if r['memory']['before']!=proof or _hash(Path(r['tt340_public']['path']))!=r['tt340_public']['sha256']:
            raise ValueError('Online history is not continuous or a public stream changed')
        proof=r['memory']['after']
    return d


def public_receipt(role,c,row,history):
    if len(history)!=len(row['actions']) or [v[0] for v in history]!=list(range(len(history))):
        raise ValueError('Missing actual live sensor ticks')
    rows=[[t,x,q,u,ref] for (t,x,q,ref),u in zip(history,row['actions'],strict=True)]
    d=dict(role=role,release=c['id'],card=c,control_dt=base.native.DT,source_protocol_sha256=_hash(PLAN),
           attained_mentor_bank_at_entrance=row['memory']['before'],actual_whole_game_bank_after=row['memory']['after'],
           controls=rows,official_legal_scores=[[x['side'],x['time']] for x in row['events'] if x['kind']=='legal_return'],
           actual_own_far_score=[row['score']['learner'],row['score']['opponent']],
           physical_command_sha256=digest_json(row['actions']))
    path=ROOT/'public'/role/(str(c['id'])+'.json.gz');path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and _read(path)!=d:raise ValueError('An existing same-source public history changed')
    if not path.exists():_write(path,d)
    return dict(path=str(path),sha256=_hash(path),controls=len(rows))


def run(role):
    p=seal(); s=deck('practice'); d=_read(s); orig=GAME.MP.play; law=composite if role=='mixed-live' else ORIGINAL
    scope=supply.teacher(law) if role=='mixed-live' else nullcontext()
    def measurements(f):
        if Path(f)!=GAME.FEEDS:raise ValueError('Changed original physical releases')
        return {int(k):v for k,v in d['shots'].items()}
    def capture(*a,**kw):
        c,pl=(a[k] for k in (7,10)); old=pl.step; buffer=[]
        def step(t,eye,x,q,ref,b):
            buffer.append([t,None if x is None else np.asarray(x,float).tolist(),np.asarray(q,float).tolist(),np.asarray(ref,float).tolist()])
            return old(t,eye,x,q,ref,b)
        with patch.object(pl,'step',step):r=orig(*a,**kw)
        if any(q['portfolio']!=law(c,q['leg']) for q in r['placements']['requested']):
            raise ValueError('Later reactive planning was not the sealed law')
        r['tt340_public']=public_receipt(role,c,r,buffer)
        return r
    with (scope,patch.object(GAME.MP,'measured_launches',measurements),patch.object(GAME.MP,'play',capture),
          patch.object(GAME,'checked',lambda:d),patch.object(GAME,'FORKS',()),
          patch.object(GAME.active,'Trace',supply.Trace),base.native.driver.enabled()):
        GAME.evaluate(role=role,plan=s,path=tape(role),source=SOURCE,draw_count=N,live=True)
    return confirm(role)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal',*PRACTICE));k=a.parse_args().stage
    if k=='seal':seal()
    else:run(k)
