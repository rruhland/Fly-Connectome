"""Keep the real TT273 opening, then independently invite proven stock, low or high replies."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt338_natural_middle_low as low, tt350_pooled_high as high
from . import tt352_high_learning as h, tt354_shared_far_flight as fast
from . import tt360_high_vs_ordinary as history
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt381_joint_height_opponent')
PLAN=ROOT/'protocol.json'
SOURCE=history.tape('ordinary-train')
G,OP=h.GAME,h.OP
BASE=high.ORIGINAL_PORTFOLIO
SEED=381021226
N=8
ROLES=('ordinary','lower','upper')
LOW_CASES=(10615,14836,10509,4564)
HIGH_CASES=(13259,3397)


def unaltered(card,leg):return 'ordinary'


def draw(card,leg):
    if not leg:return 'ordinary'
    value=np.random.default_rng([card['reply_seed'],int(leg),SEED]).random()
    return 'ordinary' if value<.40 else 'lower' if value<.70 else 'upper'


def portfolio(card,leg,mode,fallback=True):
    ordinary=BASE(card,leg,fallback)
    if not leg or mode=='ordinary':return ordinary
    if mode=='lower':return low.proposals(card,leg,fallback)
    if mode!='upper':raise ValueError('Unknown independent invitation')
    # The unchanged TT352 high menu, with its own original per-leg RNG.
    if leg==1:return high.variants(card,leg,fallback)
    rng=np.random.default_rng([card['reply_seed'],leg,high.SEED])
    goals=list(OP.atlas().route_goals('high_new',rng))
    return [dict(q,rank=j) for j,q in enumerate(goals+ordinary[3:])]


@contextmanager
def coach(select,counters):
    if OP is not low.OP or h.GAME.opponent is not OP:raise ValueError('Not the same powered opponent hardware and route module')
    def plan(c,j,fallback=True):return portfolio(c,j,select(c,j),fallback)
    # Install the TT352 high solver class first. The original TT338 lower
    # outgoing check wraps that *same* class, but handles only its original strata.
    with (patch.object(h,'enabled',lambda mode,c,j:select(c,j)=='upper'),
          patch.object(h,'portfolio',lambda mode,c,j,fallback=True:plan(c,j,fallback)),
          h.opponent('mixed'),low.teacher(plan),fast.enabled(counters)):
        yield


class Trace(low.STOCK_TRACE):
    def result(self,placements,events):
        observed=super().result(placements,events)
        for r,o in zip(observed,placements['delivered'],strict=True):
            path=low.base.timed_path(self,o,events)
            q=low.qualify(path)
            xyz=o['near_contact']['ball'] if o['near_contact'] else None
            low_contact=bool(xyz and abs(xyz[0])<=.25 and -1.55<=xyz[1]<=-1.40 and xyz[2]<1.)
            highs=[w for w in OP.atlas().scan(path) if w['cell'][1]>=25 and w['state'][3]>=1.25] if len(path) else []
            r['tt381']=dict(actual_arrival_sha256=h.arrival(events,o),lower_full_timed=q,upper_timed=highs,
                            native_center_at_contact=xyz,actual_deep_lower_contact=low_contact,
                            actual_upper_contact=bool(xyz and xyz[2]>=1.25),
                            actual_contact_before_end_of_deep_slab=bool(xyz and xyz[1]>-1.55 and not q),
                            actual_independent_route_witness=bool(r['all_independent_cells']),
                            end_observed_path=path[-1,1:4].tolist() if len(path) else None)
        return observed


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(s))!=sha for s,sha in p['pins'].items()):raise ValueError('Frozen opponent or commissioning source changed')
        return p
    history.verify_role('ordinary-train')
    if not _read(low.RELEASE)['summary']['advance']:
        raise ValueError('Require original commissioned physical lower supply')
    cases=[]; pins=[Path(__file__),Path(h.__file__),Path(low.__file__),Path(high.__file__),Path(fast.__file__),
                    Path(h.OP.__file__),low.PLAN,low.RELEASE,low.TAPES,low.PREFIX,high.PLAN,high.ACTUAL_LATER,
                    history.PLAN,SOURCE,G.weights(SOURCE),G.FEEDS,G.COURSE.OPTIC,OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES]
    for path,ids in [(low.PREFIX,LOW_CASES),(high.ACTUAL_LATER,HIGH_CASES)]:
        for ident in ids:
            c,row,ready=low.base.find(path,ident); case=low.base.feed_prefix(c,row,1)
            prior=None
            if ident in LOW_CASES[:2]:
                d=next(q for q in _read(low.TAPES)['rows'] if q['id']==ident and q['role']=='middle')
                if not d['chronologically_shaped_proven_middle']:raise ValueError('Missing historical real lower positive')
                prior=('lower',h.arrival(d['events'],d['actual_target_offer']))
            if ident in HIGH_CASES:
                src=high.ROOT/f'later-{ident}-pooled.json.gz';pins.append(src); prior_data=_read(src)
                if not prior_data['eligible'] or not prior_data['proofs']:raise ValueError('Missing historical real upper positive')
                o=next(x for x in prior_data['placements']['delivered'] if x['leg']==1)
                prior=('upper',h.arrival(prior_data['events'],o))
            cases.append(dict(id=ident,card=c,shot=row['shot'],ready=ready,prefix=case,archived=str(path),earlier_proven_offering=prior))
    ref=h.old.base.low.pool; raw=ref.measured_launches(G.FEEDS);_,_,seeds,denied,bounds,_=ref.reference.candidate_pool()
    excluded={}
    for f in G.manifests(before=381):
        excluded[str(f)]=_hash(f)
        for item in G.fresh.records(_read(f)):
            i=item.get('id',item.get('release'))
            if isinstance(i,int) and i in raw:denied.add(i)
            seeds.update(item[k] for k in ('seed','reply_seed') if isinstance(item.get(k),int))
    denied.update(c['id'] for c in cases)
    rng=np.random.default_rng(SEED); viable=[i for i in ref.eligible(raw,denied,bounds) if i%16==9]
    ids=[int(i) for i in rng.choice(viable,N,replace=False)]
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(v);return v
    cs=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    deck=dict(assessment=cs,shots={str(i):ref.rotate(raw[i]) for i in ids},cap=G.CAP)
    p=dict(schema='tt381-jointly-varied-powered-opponent',pins={str(f):_hash(f) for f in pins},causal_commission=cases,
           full_active=deck,unopened_physical_fingerprints={str(i):history.digest(raw[i]) for i in ids},
           prior_allocation_manifests=excluded,seed=SEED,eligible_new_measurements=len(viable),
           law='No change to stock opening at all. On each separately seeded later request independently choose '
               '40% literal ordinary, 30% existing TT338 deep-middle lower menu, 30% existing TT350/352 upper menu. '
               'Only earlier proven first three slots differ on a special invitation. Physical whole-body far planning, '
               'measured strike, legal crossing/table, same original fallback suffix and referee are never bypassed.',
           diagnostics='Use two historical physically lower-positive and two physically upper-positive genuine feeds plus one '
                       'fed comparison and one enrolled no-prior-award control. Replay each with its own real signed past '
                       'controls and earlier native events unchanged. Independently exercise all 3 menu options only on the '
                       'next request. After the genuine earlier award hold the original motor reference, rather than replacing '
                       'the ball. Verify both prior historical positive receipts remain exact if supported; no dropping failures. '
                       'A successful composition requires two actual lower and two actual upper histories on at least two '
                       'different sources each plus original opening/control invariance, not simultaneous feasibility on every feed.',
           active='All 8 new independent measured full games in each of ordinary and jointly varied, paired seeds, same frozen '
                  'six-game ordinary TT360 near actor. No requests screened or resampled, no near motor/score teaching. '
                  'Stage goals are audited separately from actual strict measured paths, true contacts, payout and powered next answer. '
                  'A physical coexistence claim needs different lower and upper actual receipts in the same completed game. '
                  'Strict low full-depth (z<1 in middle at y−1.40 to −1.55) and timed upper patch (z≥1.25) get separate '
                  'counts from actually verified deep-low/upper touch cohorts that might censor the rest of their approach. '
                  'No legal far delivery after eligible feed and no legal feed are distinct. Keep all misses, trajectories, '
                  'ordinary fallbacks, point terminations and inherited complete cap. This tests opponent variation, not learning.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT381 assigned',[(x['id'],x['prefix'] is not None) for x in cases],ids,flush=True)
    return p


def commission_one(case,role):
    ident=case['id']; f=ROOT/f'commission-{ident}-{role}.json.gz'; psha=_hash(PLAN)
    if f.exists():
        answer=_read(f)
        if answer['protocol']!=psha:raise ValueError('Different original roles')
        return answer
    card,source,ready=low.base.find(Path(case['archived']),ident); fixed=case['prefix']; clock=fixed['prefix_controls'] if fixed else len(source['actions'])
    mode=lambda c,j:role if j==1 else 'ordinary'
    counter=Counter(); ledger=[]; start=process_time()
    with (coach(mode,counter),h.old.base.native.driver.enabled(),low.base.native.centered(ready),closing(OP.arena()) as a):
        a.launch(source['shot'],card=card);a.partner.reset(seed=card['seed']);trace=Trace(a)
        with patch.object(a,'_contacts',trace.capture):
            for j in range(a.max_steps if fixed else clock):
                u=source['actions'][j] if j<clock else np.zeros(a.action_size)
                _,_,done,cap,_=a.exchange(u,np.zeros(5));ledger.append(list(u))
                if done or cap or fixed and j>=clock and a.rival_returns>=2 and a._last_hitter==1:break
        events=a.events; positions=a.point_placements(); assessed=trace.result(positions,events)
        src=lambda r:[e for e in r if e['time']<=clock*h.DT+1e-9]
        exact_prefix=(np.asarray(ledger[:clock],dtype=np.float64).tobytes()==
                      np.asarray(source['actions'][:clock],dtype=np.float64).tobytes() and
                      digest_json(src(events))==digest_json(src(source['events'])))
        opening=next((o for o in positions['delivered'] if o['leg']==0),None)
        old_first=next((o for o in source['placements']['delivered'] if o['leg']==0),None)
        if not exact_prefix or bool(opening)!=bool(old_first) or (opening and h.arrival(events,opening)!=h.arrival(source['events'],old_first)):
            raise ValueError('Stock opening or genuinely earned earlier score moved before the intervention')
        all_req={r['leg']:r for r in positions['requested']}
        if any(q['portfolio']!=portfolio(card,j,mode(card,j)) for j,q in all_req.items()):
            raise ValueError('Unsealed actual menu')
        o=next((o for o in positions['delivered'] if o['leg']==1),None); r=next((r for r in assessed if r['leg']==1),None)
        request=all_req.get(1)
        if o and not(request and request['commit_time_s'] is not None and request['commit_time_s']<o['far_contact']['time']):
            raise ValueError('Did not commit through a prospective physical strike')
        receipt=dict(id=ident,role=role,protocol=psha,fixed_signed_prefix=exact_prefix,prior_legal_feed=bool(fixed),
                     exact_original_opening=True,legal_delivery=bool(o),eligible_far_failure=bool(fixed and not o),
                     request=request,target_offer=o,target_native=r['tt381'] if r else None,
                     all_solver_attempts=[r for r in a.partner.reports if r['leg']==1],high_attempts=a.partner.high_log,
                     events=events,actions=ledger,positions=positions,optimization_cache=dict(counter),cpu_s=process_time()-start)
    _write(f,receipt)
    q=receipt['target_native'] or {}
    print('TT381 commission',ident,role,bool(fixed),bool(o),bool(q.get('lower_full_timed')),bool(q.get('upper_timed')),flush=True)
    return receipt


def commission():
    p=seal();records=[]
    for c in p['causal_commission']:
        for role in ROLES:records.append(commission_one(c,role))
    tall={k:Counter() for k in ROLES};success={k:[] for k in ('lower','upper')}; historical=[]
    for r in records:
        q=r['target_native'] or {}; role=r['role']; c=tall[role]; c['assigned']+=1
        c['no_valid_prior_feed']+=not r['prior_legal_feed'];c['physical_legal_delivery']+=r['legal_delivery']
        c['eligible_far_failure']+=r['eligible_far_failure'];c['confirmed_full_lower']+=bool(q.get('lower_full_timed'))
        c['confirmed_timed_upper']+=bool(q.get('upper_timed'))
        c['fallback_deliveries']+=bool(r['legal_delivery'] and role!='ordinary' and (r['request']['selected_index'] or 0)>=3)
        if role in success and q.get('lower_full_timed' if role=='lower' else 'upper_timed'):success[role].append(r['id'])
        target=next(v['earlier_proven_offering'] for v in p['causal_commission'] if v['id']==r['id'])
        if target and role==target[0]:historical.append(dict(id=r['id'],role=role,match=q.get('actual_arrival_sha256')==target[1]))
    advance=all(len(set(s))>=2 for s in success.values()) and all(v['match'] for v in historical)
    out=dict(protocol=_hash(PLAN),counts={k:dict(v) for k,v in tall.items()},successful_actual_heights=success,
             earlier_verified_receipts_retained=historical,advance=advance,complete=True,
             sources={f'{r["id"]}-{r["role"]}':_hash(ROOT/f'commission-{r["id"]}-{r["role"]}.json.gz') for r in records})
    _write(ROOT/'commission.json',out)
    print('TT381 commissioning decision',advance,out['counts'],flush=True)
    return out


def active(role):
    p=seal(); c=_read(ROOT/'commission.json')
    if c['protocol']!=_hash(PLAN) or not c['complete'] or not c['advance']:
        raise ValueError('The physical lower/upper compatibility gate did not pass')
    d=p['full_active']; sub=ROOT/'active-plan.json'
    if not sub.exists():_write(sub,dict(**d,protocol=_hash(PLAN)))
    elif _read(sub)!=dict(**d,protocol=_hash(PLAN)):raise ValueError('Frozen physical draws changed')
    dest=ROOT/f'{role}.json.gz'; bake=G.MP.play; select=draw if role=='mixed' else unaltered; cache=Counter()
    def shots(f):
        if Path(f)!=G.FEEDS:raise ValueError('Changed measured opening source')
        return {int(k):v for k,v in d['shots'].items()}
    def watch(*a,**kw):
        arena,card=a[0],a[7]; row=bake(*a,**kw)
        req=row['placements']['requested']; invitations=[dict(leg=q['leg'],mode=select(card,q['leg'])) for q in req]
        for q,tag in zip(req,invitations,strict=True):
            if q['portfolio']!=portfolio(card,q['leg'],tag['mode']):raise ValueError('Changed prospective route law')
        row['tt381']=dict(role=role,invitations=invitations,upper_search=getattr(arena.partner,'high_log',[]))
        return row
    with (coach(select,cache) if role=='mixed' else nullcontext(),patch.object(G,'checked',lambda:d),
          patch.object(G,'FORKS',()),patch.object(G,'CAP',d['cap']),patch.object(G.MP,'measured_launches',shots),
          patch.object(G.MP,'play',watch),patch.object(G.active,'Trace',Trace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt381-'+role,plan=sub,path=dest,source=SOURCE,draw_count=N)
    x=h.finished(dest,N)
    if x['cards']!=d['assessment'] or x['plan_sha256']!=_hash(sub) or x['carry_sha256']!=_hash(SOURCE) or x['mode']!='frozen':
        raise ValueError('Complete active panel is not the sealed fixed-bank comparison')
    return x


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('phase',choices=('seal','commission','ordinary','mixed'))
    step=cli.parse_args().phase
    if step=='seal':seal()
    elif step=='commission':commission()
    else:active(step)
