"""Separate varied high experience from another equal-start practice course."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h, tt352_high_report as rr, tt354_shared_far_flight as fast
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt360_high_vs_ordinary')
PLAN=ROOT/'protocol.json'
TT356=Path('artifacts/tt356_surprise_insert/protocol.json')
HIGH=h.tape('live')
SOURCE=h.SOURCE
G=h.GAME
SEED=360021226
N=8
OLD_N=h.N
ORIGINAL={
 'ordinary-held-entry':h.tape('ordinary-entry'), 'ordinary-held-high':h.tape('ordinary-carried'),
 'later-held-entry':h.tape('later-entry'), 'later-held-high':h.tape('later-carried')}
JOBS={
    'ordinary-train':('ordinary-practice','practice',True,'ordinary','entry'),
    'reuse-ordinary-trained':('ordinary-carried','reuse-ordinary',False,'ordinary','ordinary'),
    'reuse-later-trained':('later-carried','reuse-later',False,'matched','ordinary'),
    'fresh-entry':('ordinary-entry','fresh-ordinary',False,'ordinary','entry'),
    'fresh-high-trained':('ordinary-carried','fresh-ordinary',False,'ordinary','high'),
    'fresh-ordinary-trained':('ordinary-carried','fresh-ordinary',False,'ordinary','ordinary'),
}


def tape(role):return ROOT/(role+'.json.gz')
def deck(role):return ROOT/(role+'-plan.json')

def bank(role):return {'entry':SOURCE,'high':HIGH,'ordinary':tape('ordinary-train')}[role]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Comparison or unchanged stock implementation changed')
        for k,v in p['decks'].items():
            if _read(deck(k))!=dict(v,protocol_sha256=_hash(PLAN)):raise ValueError('Sealed assessment layout changed')
        return p
    if any(tape(k).exists() for k in JOBS):raise ValueError('Must seal the new cohort before ordinary-only training or assessments')
    orig=h.seal(); pool=h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    if h.finished(HIGH,OLD_N)['cards']!=orig['layouts']['practice']['assessment']:
        raise ValueError('Wrong TT352 high-trained endpoint')
    reserve=_read(TT356)['fresh_unopened']; deny=set(orig['excluded_ids']); seeds=set()
    _,_,past,other,bounds,_=pool.reference.candidate_pool();deny.update(other);seeds.update(past)
    manifests=set(G.manifests(before=360));manifests.add(h.PLAN);manifests.add(TT356)
    for file in sorted(manifests):
        for row in G.fresh.records(_read(file)):
            ident=row.get('id',row.get('release'))
            if ident in raw:deny.add(ident)
            seeds.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    reserve_ids={c['id'] for c in reserve['assessment']}
    reserve_seeds={c[k] for c in reserve['assessment'] for k in ('seed','reply_seed')}
    deny.update(reserve_ids); seeds.update(reserve_seeds)
    pool_ids=sorted(pool.eligible(raw,deny,bounds),key=lambda i:pool.rotate(raw[i])['pos_x'])
    rng=np.random.default_rng(SEED); ids=[]
    for q in np.array_split(pool_ids,4):ids.extend(map(int,rng.choice(q,N//4,replace=False)))
    rng.shuffle(ids)
    def seed():
        while (i:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(i);return i
    fresh=dict(assessment=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                           for j,i in enumerate(ids)],shots={str(i):pool.rotate(raw[i]) for i in ids},cap=G.CAP)
    new_fingerprints={digest(v) for v in fresh['shots'].values()}; reserved_fingerprints={digest(v) for v in reserve['shots'].values()}
    new_seeds={c[k] for c in fresh['assessment'] for k in ('seed','reply_seed')}
    if (len(new_fingerprints)!=N or new_fingerprints & reserved_fingerprints or set(ids)&reserve_ids or new_seeds&reserve_seeds):
        raise ValueError('Leak versus TT356 reserve or duplicated physical launch')
    controls=[*ORIGINAL.values(),*(G.weights(f) for f in ORIGINAL.values()),
              *(rr.reference(c['id']) for c in orig['layouts']['later']['assessment'])]
    for data in controls:
        if not data.exists():raise ValueError('Verify reused controls before new execution')
    pins=[h.PLAN,Path(h.__file__),Path(rr.__file__),Path(fast.__file__),Path(__file__),TT356, G.FEEDS,G.COURSE.OPTIC,
          HIGH,G.weights(HIGH),SOURCE,G.weights(SOURCE),*controls,*[h.path_for(g) for g in ('practice','later','ordinary')]]
    s=dict(schema='tt360-physical-high-practice-causal-comparison-v1',seed=SEED,pins={str(f):_hash(f) for f in pins},
           decks={'practice':orig['layouts']['practice'],'reuse-ordinary':orig['layouts']['ordinary'],
                  'reuse-later':orig['layouts']['later'],'fresh-ordinary':fresh},
           reused_originals={k:str(v) for k,v in ORIGINAL.items()},
           fresh_assignment=dict(available_independent_releases=len(pool_ids),sealed_before_new_execution=True,
                   raw_fingerprints={str(i):digest(raw[i]) for i in ids},transformed_fingerprints=sorted(new_fingerprints),
                   tt356_reserved_ids=sorted(reserve_ids),tt356_reserved_rng=sorted(reserve_seeds),
                   tt356_reserved_fingerprints=sorted(reserved_fingerprints),model_source_digest=str(h.SOURCE)),
           older_assignment_seals={str(p):_hash(p) for p in sorted(manifests)},
           design='Use the same TT296 exact entrance, stock camera/encoder actor, identical six ordered measured releases '
                  'and their identical opening and later random seeds. Ordinary-only real FIFO writes from actual paid '
                  'returns on intact TT273 full points. No special high offers in this course. Reuse original high-trained '
                  'TT352 bank and entry/after ordinary plus shared later target controls, unchanged. Select eight actually '
                  'unplayed measured releases across four source lateral quartiles before first ordinary-only score. All '
                  'three frozen banks play these same independent ordinary TT273 assignments. No exposure- or outcome-based '
                  'dropping or replacements. No other TT352 assessment reruns. Compare high versus ordinary learning at '
                  'fixed six starts, not equal realized paid dose. Retain every failure, phase censor and changed play branch.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,s)
    for k,v in s['decks'].items():_write(deck(k),dict(v,protocol_sha256=_hash(PLAN)))
    print('TT360 fresh ordinary before training',ids,'TT356 reserve',sorted(reserve_ids),flush=True)
    return s


def digest(row):
    from .tt19_view_full_game import digest_json
    return digest_json({k:v for k,v in row.items() if k!='id'})


def verify_role(role):
    p=seal();alias,scope,learn,mode,body=JOBS[role];p2=_read(deck(scope)); f=tape(role); source=SOURCE if learn or mode=='matched' else bank(body)
    r=h.finished(f,len(p2['assessment']))
    if (r['cards']!=p2['assessment'] or r['plan_sha256']!=_hash(deck(scope)) or r['carry_sha256']!=_hash(source)
        or r['cap']!=p2['cap'] or r['mode']!=('live' if learn else 'frozen')):
        raise ValueError('Native complete role is not the sealed TT360 assignment')
    start=_read(source)['rows'][-1]['memory']['after']
    bank_digest=_read(bank(body))['rows'][-1]['memory']['after'] if not learn else None
    with np.load(G.weights(source)) as a,np.load(G.weights(f)) as b:
        if int(b['serial'])!=int(a['serial'])+len(r['rows']) or (not learn and any(not np.array_equal(a[k],b[k]) for k in ('states','goals','tags'))):
            raise ValueError('A physical point was lost or a frozen archive wrote')
    for c,z in zip(r['cards'],r['rows'],strict=True):
        if (z['shot']!=p2['shots'][str(c['id'])] or z['memory']['before']!=start or
            h.old.base.native.audit(z['events'],opening_side=1)!=z['score'] or
            any(q['portfolio']!=h.portfolio(mode,c,q['leg']) for q in z['placements']['requested']) or
            (mode=='matched' and z['tt352']['effective_later_digest']!=bank_digest)):
            raise ValueError('Changed carry, measured ball, pay or physical opponent')
        start=z['memory']['after']
    return r


def run(role):
    p=seal();alias,scope,learn,mode,body=JOBS[role]; chosen=bank(body)
    if body=='ordinary':verify_role('ordinary-train')
    original_tape=h.tape
    def output(r):
        if r=='live':return chosen
        if r==alias:return tape(role)
        return original_tape(r)
    stats=Counter(); speed=fast.enabled(stats) if mode=='matched' else nullcontext()
    with (patch.object(h,'seal',lambda:p),patch.object(h,'tape',output),patch.object(h,'path_for',deck),
          patch.object(h,'ROLES',{alias:(scope,learn,mode,mode=='matched')}),speed):
        h.run(alias)
    completed=verify_role(role)
    if mode=='matched':_write(ROOT/'retention-flight-cache.json',dict(enabled=True,counts=dict(stats),tape_sha256=_hash(tape(role))))
    return completed


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('role',choices=('seal',*JOBS)); k=a.parse_args().role
    (seal if k=='seal' else lambda:run(k))()
