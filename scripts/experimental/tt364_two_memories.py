"""Protected proposal comparison between two physically acquired motor memories."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt284_transaction as transaction, tt352_high_learning as h
from . import tt360_high_vs_ordinary as courses, tt361_exact_transfer as exact
from .tt19_view_full_game import digest_json
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt364_two_memories')
PLAN=ROOT/'protocol.json'
G=h.GAME
HIGH=h.tape('live')
ORDINARY=courses.tape('ordinary-train')
EVIDENCE=Path('artifacts/tt362_practice_attribution/results.json')
SEED=364021226
N=8
ATTEMPTS=2
LIMIT=.48
CANDIDATES=128


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=sha for f,sha in p['pins'].items()):
            raise ValueError('A source checkpoint, experiment or physical setup changed')
        return p
    archive=_read(EVIDENCE)
    if not archive['complete'] or any(not(x['exact_target'] and x['exact_prev_award']) for x in archive['rows']):
        raise ValueError('Need actually demonstrated complementarity on the same physical arrivals')
    established=_read(exact.ROOT/'results.json')
    if not established['complete']:
        raise ValueError('Incomplete matched stock histories')
    readonly=[EVIDENCE,exact.ROOT/'results.json',exact.PLAN,h.PLAN,courses.PLAN,Path(__file__),Path(transaction.__file__),
              Path(h.__file__),Path(h.OP.__file__),G.COURSE.OPTIC,
              HIGH,ORDINARY,h.SOURCE,*(G.weights(x) for x in (HIGH,ORDINARY,h.SOURCE)),G.FEEDS]
    cases=[]
    for ident,origin,label in [(15745,'entry','high_fifo_rescue'),(6653,'carried','ordinary_fifo_rescue'),
                               (15745,'carried','protected_paid'),(6653,'entry','protected_paid')]:
        point=next(q for q in established['cases'] if (q['id'],q['source'])==(ident,origin))
        tape=h.tape('ordinary-'+origin); readonly.extend([tape,exact.ROOT/f'{ident}-from-{origin}.json.gz'])
        d=_read(tape); c,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==ident)
        cases.append(dict(id=ident,leg=point['leg'],card=c,shot=r['shot'],origin=origin,label=label,
                          actual_target=point['source_target']['arrival'],prefix_control=point['switch'],
                          original=str(tape),ancestor=str(exact.BANK[origin]),cap=2*point['leg']+3))
    pool=h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seeds,unavailable,bounds,_=pool.reference.candidate_pool()
    unseen={}
    for f in G.manifests(before=364):
        unseen[str(f)]=_hash(f)
        for item in G.fresh.records(_read(f)):
            i=item.get('id',item.get('release'))
            if isinstance(i,int) and i in raw:unavailable.add(i)
            seeds.update(item[k] for k in ('seed','reply_seed') if isinstance(item.get(k),int))
    available=[i for i in pool.eligible(raw,unavailable,bounds) if i%16==12]
    rng=np.random.default_rng(SEED)
    ids=[int(v) for v in rng.choice(available,N,replace=False)]
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(n);return n
    held=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    p=dict(schema='tt364-vote-protected-two-memories-v1',pins={str(f):_hash(f) for f in readonly},cases=cases,
           held=dict(assessment=held,shots={str(i):pool.rotate(raw[i]) for i in ids},cap=G.CAP),
           held_input_raw={str(i):courses.digest(raw[i]) for i in ids},allocation_manifests=unseen,
           eligible_raw_congruence='12 modulo 16',available_unplayed=len(available),seed=SEED,
           budget=dict(attempts_per_receive=ATTEMPTS,cpu_s_per_attempt=LIMIT,native_candidates=CANDIDATES),
           proposer='High FIFO was a fixed course-wide incumbent before combined replay. It alone rescues the exact '
                   '15745 third ball early at two perturbation votes. Ordinary-only FIFO has a later strong proposal on '
                   'the 6653 seventh ball. The runner sees no feature region or release ID. On any stock nominally legal '
                   'issued plan with fewer than two perturbation votes and no previously accepted two-vote plan on the '
                   'current receive, independently simulate the ordinary memory from pre-search optical, encoder, planner '
                   'and RNG state. Accept only an actually chosen legal two-vote finite lower-cost plan. Abstention keeps '
                   'the actual existing nominal plan and complete state. At most two shadow searches per receive. After '
                   'adoption only ordinary memory contributes to that receive until real public own score. No bank writes.',
           checks='Keep fixed same-entrance prefix through prior actually awarded own return on the two retrospective '
                  'rescue cases and two reciprocal previously paid protected arrivals. High-as-shadow placebo and '
                  'ordinary-as-shadow combined both run. Match exact option and state in same-bank placebo. Only if '
                  'both known saves are physically paid and answered and neither protected payment is lost, open '
                  'the presealed eight immutable measured full games. Compare both entire frozen source banks plus '
                  'combined under the unchanged ordinary TT273 law. Retain all legal feeds, no-feeds and point endings.',
           held_decision='Recommend broad continuation only with median whole-point count and ≥5 rate preserved versus '
                         'both pure controls, at least 1 actual newly answered exact receipt, no lost exact previously '
                         'paid+answered receipt, and shadow CPU not more than half the unchanged high-arm CPU. '
                         'Preserve estimates and all outcomes regardless.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT364 sealed before combined outcomes',ids,'eligible',len(available),flush=True)
    return p


def latest(player,n,tick):
    return player.notes[-1] if len(player.notes)>n and player.notes[-1]['tick']==tick else None


def choice(note):
    return bool(note and note.get('legal_trials') and note.get('chosen') and np.isfinite(note.get('score',np.inf)))


def stock_state(p):
    def goals(g):return None if g is None else digest_json(g.tolist())
    return dict(rng=digest_json(p.rng.bit_generator.state),best=goals(p.best),tick=p.tick,lease=p.lease,next=p.next,
                cache=[getattr(p.continuation,k) for k in ('hits','saved','audited')] if p.continuation else None,
                nnotes=len(p.notes),metrics={k:v for k,v in p.diag.items() if k!='search_cpu_s'})


class Selector:
    def __init__(self,player,alternate,placeholder=False):
        self.player=player; self.stock=player.search; self.alternate=alternate; self.placeholder=placeholder
        self.fork=None; self.reset(); self.epoch=0; self.enabled=False
        self.extra_cpu=0.;self.extra_wall=0.;self.records=[];self.searches=0;self.snapshot_count=0

    def reset(self):
        self.solid=False;self.adopted=False;self.attempts=0

    def paid(self):
        self.reset();self.epoch+=1

    def search(self,*args):
        p=self.player; tick=args[0]
        if not self.enabled:
            return self.stock(*args)
        self.searches+=1
        if self.adopted:
            with patch.object(p.priors,'online',self.alternate):return self.stock(*args)
        if self.solid or self.attempts>=ATTEMPTS:
            return self.stock(*args)
        cpu=process_time();wall=perf_counter()
        # The known-prefix measurement wrapper does not belong to the actor or
        # shadow. Exclude it from the strict fork audit while copying planner state.
        step_wrapper=p.__dict__.pop('step',None)
        try:
            if self.fork is None:
                self.fork=transaction.Fork(p,self.alternate)
            self.fork.sync_from(p);self.snapshot_count+=1
        finally:
            if step_wrapper is not None:p.step=step_wrapper
        setup_cpu,setup_wall=process_time()-cpu,perf_counter()-wall
        self.extra_cpu+=setup_cpu;self.extra_wall+=setup_wall
        n=len(p.notes); self.stock(*args); current=latest(p,n,tick)
        if not choice(current):return
        if current.get('robust')==2:
            self.solid=True;return
        self.attempts+=1;cpu=process_time();wall=perf_counter()
        after_primary=stock_state(p)
        stopped,count,inner=self.fork.search(*args,cpu_limit=LIMIT,candidates=CANDIDATES)
        candidate=latest(self.fork.other,n,tick)
        if stock_state(p)!=after_primary:
            raise ValueError('Speculative RNG, plan or continuation state escaped the sandbox')
        alt_state=stock_state(self.fork.other)
        if self.placeholder and not stopped and (candidate!=current or alt_state!=after_primary):
            raise ValueError('Same-bank shadow changed predictive proposal, RNG or native cache receipts')
        accept=bool(not stopped and choice(candidate) and candidate['robust']==2 and
                    candidate['score']<current['score'] and self.fork.other.best is not None and self.fork.other.tick==tick)
        if accept:
            self.fork.adopt(p);self.adopted=True
        spent=process_time()-cpu
        self.extra_cpu+=spent;self.extra_wall+=perf_counter()-wall
        self.records.append(dict(epoch=self.epoch,tick=tick,primary=current,ordinary=candidate,accept=accept,stopped=stopped,
                                 extra_candidates=count,extra_cpu_s=spent,search_cpu_s=inner,
                                 primary_signature=after_primary,shadow_signature=alt_state,
                                 optical=args[1].tolist(),joints=args[2].tolist(),command_ref=args[3].tolist()))

    def close(self):
        if self.fork is not None:self.fork.close()


def route(paths, deck, role, known=None):
    destination, plan=paths; source=Path(known['ancestor']) if known else ORDINARY if role=='ordinary' else HIGH
    s=dict(**deck,tt364_parent=_hash(PLAN))
    if not plan.exists():_write(plan,s)
    elif _read(plan)!=s:raise ValueError('Launch roster changed')
    high=h.load_rows(HIGH); ordinary=h.load_rows(ORDINARY)
    expected={str(f):_read(f)['rows'][-1]['memory']['after'] for f in (HIGH,ORDINARY)}
    orig=G.MP.play
    def instrument(*a,**kw):
        env,p=a[0],a[10]
        hi,lo=deque(high,maxlen=768),deque(ordinary,maxlen=768)
        original=p.priors.online
        for weights,f in [(hi,HIGH),(lo,ORDINARY)]:
            with patch.object(p.priors,'online',weights):
                if p.priors.digest()!=expected[str(f)]:raise ValueError('Different acquired movement memory')
        use_router=role in ('combined','placebo')
        selected=Selector(p,hi if role=='placebo' else lo,role=='placebo') if use_router else None
        step,exchange=p.step,env.exchange; tick=0; own=-1; boundary=None
        def decide(*b,**kw):
            if known and boundary is not None:
                with patch.object(p.priors,'online',hi):return step(*b,**kw)
            return step(*b,**kw)
        def actual(*b,**kw):
            nonlocal tick,own,boundary
            out=exchange(*b,**kw);tick+=1
            receipts=sum(e['kind']=='legal_return' and e['side']==1 for e in out[-1]['events'])
            if receipts:
                own+=receipts
                if selected and own>0:selected.paid()
                if known and own==known['leg'] and boundary is None:
                    boundary=tick
                    if selected:selected.enabled=True
            return out
        if selected and not known:selected.enabled=True
        try:
            with (patch.object(env,'exchange',actual),patch.object(p,'step',decide),
                  patch.object(p,'search',selected.search if selected else p.search)):
                r=orig(*a,**kw)
        finally:
            if selected:selected.close()
        if max(0,own)!=r['score']['learner'] or p.priors.online is not original:
            raise ValueError('Branches did not share actual own awards or changed frozen memory')
        for weights,f in [(hi,HIGH),(lo,ORDINARY)]:
            with patch.object(p.priors,'online',weights):
                if p.priors.digest()!=expected[str(f)]:raise ValueError('Frozen memory wrote during actual assessment')
        r['tt364']=dict(role=role,known_activation=boundary,archive_checked=bool(known),attempts=selected.records if selected else [],
                        total_searches=selected.searches if selected else 0,snapshots=selected.snapshot_count if selected else 0,
                        overhead_cpu_s=selected.extra_cpu if selected else 0.,overhead_wall_s=selected.extra_wall if selected else 0.)
        print('TT364',role,a[7]['id'],r['score']['learner'],r['score']['opponent'],
              [(z['tick'],z['accept']) for z in r['tt364']['attempts']],flush=True)
        return r
    def shots(file):
        if Path(file)!=G.FEEDS:raise ValueError('Reference launch law changed')
        return {int(k):v for k,v in s['shots'].items()}
    with (patch.object(G,'checked',lambda:s),patch.object(G,'CAP',s['cap']),patch.object(G,'FORKS',()),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.MP,'play',instrument),
          patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt364-'+role,plan=plan,path=destination,source=source,draw_count=len(s['assessment']))
    d=h.finished(destination,len(s['assessment']))
    if d['carry_sha256']!=_hash(source) or d['cards']!=s['assessment'] or d['plan_sha256']!=_hash(plan):
        raise ValueError('Replayed tape belongs to different sealed input')
    return d


def diagnostic():
    p=seal(); rows=[]
    for c in p['cases']:
        design=dict(assessment=[c['card']],shots={str(c['id']):c['shot']},cap=c['cap'])
        log={}; refs={}
        src=next(r for r in _read(Path(c['original']))['rows'] if r['shot']['id']==c['id'])
        changed_ref=(_read(exact.ROOT/f"{c['id']}-from-{c['origin']}.json.gz")['rows'][0]
                     if c['origin']=='entry' else src)
        for role in ('placebo','combined'):
            file=ROOT/f"{c['id']}-{c['origin']}-{role}.json.gz"
            d=route((file,ROOT/f"{c['id']}-{c['origin']}-plan.json"),design,role,c)
            found=d['rows'][0]; j=c['prefix_control'];bound=found['tt364']['known_activation']
            physical=lambda r:[z for z in r['events'] if z['time']<=j*h.DT+1e-9]
            aw=exact.info(found,c['leg']); other=exact.info(changed_ref,c['leg'])
            left=np.asarray(found['actions'][:j],dtype=np.float64).tobytes()
            right=np.asarray(src['actions'][:j],dtype=np.float64).tobytes()
            if bound!=j or left!=right or physical(found)!=physical(src) or aw['arrival']!=c['actual_target']:
                raise ValueError('Original signed commands, prior score and identical struck incoming are required')
            reference_commands=first_diff(found,changed_ref)
            # The archived reference may play beyond the deliberately capped trace.
            n=min(len(found['actions']),len(changed_ref['actions'])); matched=reference_commands in (None,n)
            events_match=found['events']==changed_ref['events'][:len(found['events'])]
            if role=='placebo' and (not matched or not events_match or aw!=other):
                raise ValueError('Exact high-as-shadow did not conserve actual physical behavior')
            refs[role]=dict(tape=str(file),sha256=_hash(file),checkpoint=_hash(G.weights(file)))
            log[role]=dict(**aw,changed_from_high_reference=reference_commands,matched_high_reference=matched and events_match,
                           scored=[found['score']['learner'],found['score']['opponent']],native_terminal=found['tt287'],
                           cpu_s=found['runtime_cpu_s'],**found['tt364'])
        rows.append(dict(id=c['id'],leg=c['leg'],prefix=c['origin'],role=c['label'],fixed_prior_award=c['prefix_control'],
                         physical_arrival=c['actual_target'],refs=refs,arms=log))
        _write(ROOT/'known.json',dict(protocol_sha256=_hash(PLAN),rows=rows,complete=False))
    passed=all(r['arms']['combined']['paid'] and r['arms']['combined']['answered'] for r in rows)
    _write(ROOT/'known.json',dict(protocol_sha256=_hash(PLAN),rows=rows,complete=True,passes=passed))
    print('TT364 known gate',passed,flush=True)
    return passed


def held(role):
    p=seal();fact=_read(ROOT/'known.json')
    if not fact['complete'] or not fact['passes'] or fact['protocol_sha256']!=_hash(PLAN):
        raise ValueError('Both exact complementary returns and both protected controls must pass first')
    return route((ROOT/f'held-{role}.json.gz',ROOT/'held-plan.json'),p['held'],role)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('seal','known','high','ordinary','combined'))
    k=parser.parse_args().stage
    if k=='seal':seal()
    elif k=='known':diagnostic()
    else:held(k)
