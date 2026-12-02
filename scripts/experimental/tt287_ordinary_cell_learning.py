"""One ordinary live reach-expanded TT273 course, with exact retained and in-point controls."""

from argparse import ArgumentParser, Namespace
from ast import literal_eval
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic
from unittest.mock import patch

import numpy as np

from . import tt273_cell_opponent as opponent, tt276_active_cells as active
from . import tt278_fresh_cell_transfer as fresh
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt109_course_gzip import CourseGzip
from .tt111_course_report import paired_delta
from .tt120_native_continuation import ContinuePlayer
from .tt258_matched_receives import arrival

ROOT = Path('artifacts/tt287_ordinary_cell_learning')
PLAN = ROOT/'protocol.json'
BOUNDARY = ROOT/'training-boundary.json'
LIVE = ROOT/'live.json.gz'
SOURCE = fresh.BANKS['after']
GAME, FEEDS = fresh.GAME, fresh.train.FEEDS
MP, COURSE = GAME.prior.mpc, GAME.prior.course
TT284 = Path('artifacts/tt284_protected_backup/protocol.json')
DOSE, N_HELD, PRACTICE_RESERVE, SEED, CAP = 64, 12, 32, 287021226, 240
FORKS = (0, 2)


def weights(file):
    return file.with_suffix('').with_suffix('.npz')


def fork_start(i):
    return ROOT/f'fork-{i+1:02}-start.json'


def manifests(before=287):
    prefix = re.compile(r'^tt(\d+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        if not folder.is_dir() or not (m := prefix.match(folder.name)) or int(m[1]) >= before:
            continue
        for f in sorted(folder.rglob('*.json')):
            if ('protocol' in f.stem or f.name in ('design.json','plan.json') or f.stem.endswith('-plan')):
                yield f


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        return checked()
    if not TT284.exists():
        raise ValueError('Wait for TT284 immutable assignment before choosing TT287 launches')
    origin = _read(SOURCE)
    if len(origin['rows'])!=40 or origin['checkpoint_sha256']!=_hash(weights(SOURCE)):
        raise ValueError('Wrong actual post-forty bank')
    earlier = _read(fresh.PLAN)
    old = {str(p):_hash(p) for p in manifests()}
    shoots = measured_launches(FEEDS)
    unavailable = set(earlier['excluded_recorded_release_ids']) | set(earlier['candidate_ids_sorted'])
    unavailable.update(k['id'] for k in origin['cards'])
    unavailable.update(_read(opponent.ATLAS)['source_releases'])
    seeds=set()
    for p in old:
        d=_read(Path(p))
        for row in fresh.records(d):
            ident=row.get('id',row.get('release'))
            if ident in shoots:
                unavailable.add(ident)
            seeds.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    exchanged=_read(TT284)['assessment']
    unavailable.update(c['id'] for c in exchanged)
    seeds.update(c[key] for c in exchanged for key in ('seed','reply_seed'))

    def fingerprint(i):
        return digest_json([v for k,v in sorted(shoots[i].items()) if k!='id'])

    seen={fingerprint(i) for i in unavailable if i in shoots}
    low, high = np.asarray(earlier['measurement_limits'])
    pool=[]
    for i,row in sorted(shoots.items()):
        axes=np.asarray([row[k] for k in fresh.KEYS])
        fp=fingerprint(i)
        if not np.all((axes>low)&(axes<high)) or i in unavailable or fp in seen:
            continue
        pool.append(i)
        seen.add(fp)
    if len(pool) < N_HELD + PRACTICE_RESERVE:
        raise ValueError(f'Need {N_HELD}+{PRACTICE_RESERVE} disjoint launches without physical screening; only {len(pool)}')
    rng=np.random.default_rng(SEED)
    selected=rng.choice(pool,N_HELD+PRACTICE_RESERVE,replace=False).tolist()

    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(v)
        return v

    def deck(ids):
        return [dict(card(int(i),'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                for j,i in enumerate(ids)]

    assessment=deck(selected[:N_HELD]); practice=deck(selected[N_HELD:])
    pinned=(SOURCE,weights(SOURCE),fresh.PLAN,FEEDS,opponent.ATLAS,opponent.ROUTES,*opponent.OFFER_SOURCES,
            Path(opponent.__file__),Path(active.__file__),TT284,MP.BANK,COURSE.OPTIC)
    with np.load(weights(SOURCE)) as s:
        serial=int(s['serial'])
    p=dict(schema='tt287-ordinary-full-cell-course-v1',seed=SEED,assessment=assessment,practice=practice,
           dose=DOSE,fork_ordinals=[i+1 for i in FORKS],min_practice_starts=max(FORKS)+1,normal_cap=CAP,
           inputs={str(f):_hash(f) for f in pinned},historical_manifests_at_assignment=old,
           available_unseen_recordings=len(pool),excluded_ids=sorted(unavailable),
           allocated_measurement_sha256={str(i):fingerprint(i) for i in selected},
           tt284_denied_ids=[p['id'] for p in exchanged],start_serial=serial,
           source_digest=origin['rows'][-1]['memory']['after'],measurement_bounds=earlier['measurement_limits'],
           training='Freeze this entire reserve before play. Exactly one live chronological ordinary TT273 pass from the '
                    'attained TT275 after-40 bank. Keep all measured starts and natural point outcomes or stock 240 '
                    'alternating cap. Once at least 64 resolved receiving offers and the two preassigned forks have '
                    'been reached, stop only at the completed point boundary. No truncation by training dose. Report '
                    'every overshoot, miss, zero, no legal feed and unsuccessful planner option. Reserve is not '
                    'opened because of a score. If exhausted, report not reached. No short arm or extra teaching.',
           held='Primary frozen paired retention after the actual live boundary. Same fresh twelve independently assigned '
                'physical measurements and seeds before/after. First stratum and all replies are ordinary seed-driven '
                'TT273 draws, not balanced or screened. Evaluation never conditions on physical deliveries or near '
                'success. No use of TT278 outcome pairs as fresh evidence. Median and >=5/15 are priority, plus both '
                'players, zeros, >=30/100, per-pair effects with/without largest absolute difference, immutable actual '
                'incoming matches and cell versus fallback activity.',
           probes='Ordinals 1 and 3 have exact attained entrance checkpoints, evaluated once frozen on the very same '
                  'practice release and opposing stream. First changed issued command and entire physical prefix '
                  'must agree until after a real in-game paid cue. A no-change early failure remains part of both '
                  'fixed probes. These are local learning checks, not a representative second held panel.')
    _write(PLAN,p)
    print('TT287 sealed fresh held', [c['id'] for c in assessment], 'first practice', [c['id'] for c in practice[:6]],
          'eligible',len(pool),flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(path))!=h for path,h in p['inputs'].items()):
        raise ValueError('A sealed learner, opponent, atlas, optical model or feed changed')
    return p


def resolved(r):
    offers=r['placements']['delivered']; endings=[e for e in r['events'] if e['kind'] in ('point','timeout','let')]
    if len(offers)!=r['score']['opponent'] or sum(q['near_landed'] for q in offers)!=r['score']['learner']:
        raise ValueError('Actual legal far offers or near rewards do not match physical referee')
    terminal=endings[-1]['kind'] if endings else None
    if terminal is None and r['score']['returns']<CAP:
        raise ValueError('Game did not play to a known natural endpoint or original cap')
    # Do not manufacture a completed failure out of a still-open final offer if
    # the stock time limit triggered. The actual tape and offer remain counted.
    unresolved=int(terminal in ('timeout','let') and bool(offers) and not offers[-1]['near_landed'])
    return dict(legal_offers=len(offers),resolved=len(offers)-unresolved,unresolved=unresolved,
                paid=r['score']['learner'],misses=len(offers)-unresolved-r['score']['learner'],
                physical_terminal=terminal,normal_cap=terminal is None)


def save_fork(i, model, p):
    start=fork_start(i)
    checksum=COURSE.save(model,weights(start))
    stub=dict(cards=p['practice'][:i],rows=[dict(memory=dict(after=model.priors.digest()))],
              serial=model.serial,checkpoint_sha256=checksum,ordinal=i+1,parent=_hash(PLAN))
    if start.exists() and _read(start)!=stub:
        raise ValueError('Existing prepoint physical memory differs')
    if model.serial!=p['start_serial']+i:
        raise ValueError('Prepoint motor serial does not match the chronology')
    if not start.exists():
        _write(start,stub)


class DoseBoundary(Exception):
    pass


def evaluate(*, role, plan, path, source, draw_count, live=False):
    p=checked(); orig=MP.play
    old=_read(path)['rows'] if path.exists() else []
    deck='practice' if live else 'assessment'
    if len(_read(plan)[deck])!=draw_count:
        raise ValueError('Requested deck length is not the full sealed roster')
    cursor=len(old)
    amount=sum(r['tt287']['resolved'] for r in old)
    start_digest=_read(source)['rows'][-1]['memory']['after']

    def play(*args, **kwargs):
        nonlocal cursor, amount
        if live and cursor>=p['min_practice_starts'] and amount>=p['dose']:
            raise DoseBoundary
        model=args[10]
        if live and cursor in FORKS:
            save_fork(cursor,model,p)
        trace=active.Trace(args[0]); wall=monotonic()
        with patch.object(args[0],'_contacts',trace.capture):
            r=orig(*args,**kwargs)
        physical=trace.result(r['placements'],r['events'])
        ledger=resolved(r)
        if (not live and (r['memory']['before']!=start_digest or r['memory']['after']!=start_digest)
            or len(physical)!=ledger['legal_offers'] or cursor>=draw_count):
            raise ValueError('Observer changed frozen state or physical game accounting')
        r['tt278']=physical  # Exact previously used audit schema, not a policy input.
        amount+=ledger['resolved']; cursor+=1
        r['tt287']=dict(ledger,role=role,ordinal=cursor,cumulative_resolved=amount,wall_s=monotonic()-wall)
        print(role,cursor,args[7]['id'],r['score']['learner'],r['score']['opponent'],amount,flush=True)
        return r

    a=Namespace(n=draw_count,mode='live' if live else 'frozen',deck=deck,
                              cap=CAP,feeds=FEEDS,resume=path.exists())
    if cursor == draw_count or (live and cursor>=p['min_practice_starts'] and amount>=p['dose']):
        return
    try:
        with (patch.object(GAME,'full',opponent),patch.object(MP,'play',play),
              patch.object(COURSE,'_checkpoint_writer',lambda _a:CourseGzip())):
            GAME.evaluate(a,source,plan,path,'full',ContinuePlayer)
    except DoseBoundary:
        if not live:
            raise


def train():
    p=checked()
    evaluate(role='practice', plan=PLAN,path=LIVE,source=SOURCE,draw_count=len(p['practice']),live=True)
    d=_read(LIVE); rows=d['rows']
    i=len(rows);n=sum(r['tt287']['resolved'] for r in rows)
    if i<p['min_practice_starts'] or (n<p['dose'] and i!=len(p['practice'])):
        raise ValueError('Unfinished practice is not an exit bank')
    with np.load(weights(LIVE)) as w:
        serial=int(w['serial'])
    if serial!=p['start_serial']+i or d['checkpoint_sha256']!=_hash(weights(LIVE)):
        raise ValueError('Physical point boundary and checkpoint no longer agree')
    digest=p['source_digest']
    for r in rows:
        if r['memory']['before']!=digest:
            raise ValueError('Ordinary online memory reset')
        digest=r['memory']['after']
    receipt=dict(plan_sha256=_hash(PLAN),tape_sha256=_hash(LIVE),weight_sha256=_hash(weights(LIVE)),
                final=digest,serial=serial,natural_dose_target=p['dose'],resolved=n,dose_reached=n>=p['dose'],
                overrun=max(0,n-p['dose']),last_point=d['cards'][i-1],own_on_last=rows[-1]['score']['learner'],
                actual_starts=i,unused_reserve_ids=[x['id'] for x in p['practice'][i:]])
    _write(BOUNDARY,receipt)
    print('TT287 real exit', receipt['actual_starts'],n,'overrun',receipt['overrun'],flush=True)


def complete_boundary():
    b=_read(BOUNDARY)
    if b['plan_sha256']!=_hash(PLAN) or b['tape_sha256']!=_hash(LIVE) or b['weight_sha256']!=_hash(weights(LIVE)):
        raise ValueError('Actual earned endpoint changed')
    return b


def turnover():
    """Check actual archive membership, not just a tally of paid strikes."""
    boundary=complete_boundary()
    r=_read(LIVE)
    inserts=[p['planner'].get('credited_fragments',0) for p in r['rows']]
    with np.load(weights(SOURCE)) as pre,np.load(weights(LIVE)) as post:
        start_stamp=int(pre['serial']); end_stamp=int(post['serial']); size=len(pre['tags'])
        new=[literal_eval(t) for t in post['tags']]
        replacement=sum(t[0]=='live' and t[1]>start_stamp for t in new)
        left=size-replacement
        if len(new)!=size or end_stamp!=boundary['serial'] or replacement!=min(sum(inserts),size):
            raise ValueError('Archive labels do not agree with actual credited fragment inserts')
        if left and not all(np.array_equal(pre[k][-left:], post[k][:left]) for k in ('states','goals','tags')):
            raise ValueError('Older retained FIFO rows do not match the exact original suffix')
        arrivals=Counter(t[1]-start_stamp for t in new if t[0]=='live' and t[1]>start_stamp)
    return dict(capacity=size,entrance_serial=start_stamp,exit_serial=end_stamp,
                exact_entrance_rows_retained=left,replaced_by_actual_new_rows=replacement,
                replacement_fraction=replacement/size,additional_insertions_until_complete_turnover=left,
                credited_per_completed_point=inserts,actual_insertions=sum(inserts),
                still_present_new_rows_by_course_ordinal=dict(sorted(arrivals.items())))


def reserve():
    """Reserve a disjoint wider held panel and the original unplayed suffix, without running either."""
    path=ROOT/'next-reserve.json'
    if path.exists():
        d=_read(path)
        if d['origin_plan_sha256']!=_hash(PLAN) or d['source_tape_sha256']!=_hash(LIVE):
            raise ValueError('A previously sealed reserve no longer matches the real endpoint')
        return d
    p=checked(); b=complete_boundary(); shots=measured_launches(FEEDS)
    keys=[c['id'] for k in ('practice','assessment') for c in p[k]]
    denied=set(keys)|set(p['excluded_ids']); prior_seeds={c[k] for deck in ('practice','assessment')
                                                        for c in p[deck] for k in ('seed','reply_seed')}
    histories={}
    for f in manifests(before=291):
        d=_read(f); histories[str(f)]=_hash(f)
        for row in fresh.records(d):
            ident=row.get('id',row.get('release'))
            if ident in shots:
                denied.add(ident)
            prior_seeds.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    def fp(i):
        return digest_json([v for k,v in sorted(shots[i].items()) if k!='id'])
    seen={fp(i) for i in denied if i in shots}
    low,high=np.asarray(p['measurement_bounds']); available=[]
    for i,row in sorted(shots.items()):
        v=np.array([row[k] for k in fresh.KEYS]); measured=fp(i)
        if i not in denied and measured not in seen and ((v>low)&(v<high)).all():
            available.append(i); seen.add(measured)
    if len(available)<12:
        raise ValueError('Fewer than twelve as-yet unassigned recorded wide launches. Do not silently reuse a held ID.')
    seed_number=287291026
    rng=np.random.default_rng(seed_number)
    selected=rng.choice(available,12,replace=False).tolist()
    def seed():
        while (u:=int(rng.integers(1,2**30))) in prior_seeds:
            continue
        prior_seeds.add(u)
        return u
    held=[dict(card(i,'full',j,seed()),profile='reach',opening='random',reply_seed=seed())
          for j,i in enumerate(selected)]
    suffix=p['practice'][b['actual_starts']:]
    if [c['id'] for c in suffix]!=b['unused_reserve_ids']:
        raise ValueError('Original unspent chronological reserve differs')
    out=dict(schema='tt287-reserved-for-tt291-only-v1',origin_plan_sha256=_hash(PLAN),
             source=str(LIVE),source_tape_sha256=_hash(LIVE),source_weights_sha256=_hash(weights(LIVE)),
             practice=suffix,assessment=held,seed=seed_number,measurement_bounds=p['measurement_bounds'],
             held_measurement_sha256={str(i):fp(i) for i in selected},
             available_under_frozen_wide_bounds=len(available),historical_manifests_at_reservation=histories,
             already_allocated_ids=sorted(denied),after_tt287=turnover(),original_prospective_practice_ordinal_start=b['actual_starts']+1,
             permitted_use='This is an assignment only. No game was evaluated to select it. Keep the exact untouched '
                           'practice suffix in order, with unchanged seeds and TT273 ordinary law. The twelve held entries '
                           'are distinct measured launches and draw fresh ordinary first and later strata. Reserve them '
                           'only for frozen before/after assessment of the future complete-turnover test, not training.')
    _write(path,out)
    print('TT291 unplayed practice suffix',len(suffix),'fresh held',selected,'eligible',len(available),flush=True)
    return out


def exam(role):
    p=checked()
    if role=='after':
        complete_boundary()
    evaluate(role=role,plan=PLAN,path=ROOT/(role+'.json.gz'),source=SOURCE if role=='before' else LIVE,
             draw_count=len(p['assessment']))


def forks():
    p=checked(); complete_boundary(); rows=_read(LIVE)['rows']
    for i in FORKS:
        start=fork_start(i); d=_read(start)
        if d['checkpoint_sha256']!=_hash(weights(start)) or d['rows'][-1]['memory']['after']!=rows[i]['memory']['before']:
            raise ValueError('Same-entrance fork archive differs from actual live start')
        plan=ROOT/f'fork-{i+1:02}-plan.json'
        sub=dict(assessment=p['practice'][i:i+1],parent=_hash(PLAN),ordinal=i+1,checkpoint=_hash(start))
        if plan.exists() and _read(plan)!=sub:
            raise ValueError('Prescheduled comparison changed')
        if not plan.exists():
            _write(plan,sub)
        evaluate(role=f'fork-{i+1:02}',plan=plan,path=ROOT/f'fork-{i+1:02}.json.gz',source=start,draw_count=1)


def same_offers(a,b):
    lookup={arrival(a['events'],v):v for v in a['placements']['delivered']}
    detail=[]
    for v in b['placements']['delivered']:
        h=arrival(b['events'],v)
        if h not in lookup:
            continue
        u=lookup[h]
        detail.append(dict(incoming_sha256=h,near_paid=[u['near_landed'],v['near_landed']],
                           near_touched=[u['near_contact'] is not None,v['near_contact'] is not None],
                           before_leg=u['leg'],after_leg=v['leg'],sector=v['selected_sector']))
    return detail


def matched_fork(i, a,b):
    if a['memory']['before']!=b['memory']['before']:
        raise ValueError('Same-entrance controls have different attained banks')
    changed=next((j for j,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
    if changed is None and (len(a['actions'])!=len(b['actions']) or a['events']!=b['events']):
        raise ValueError('Same-bank run differed without a changed command')
    paid=[]
    if changed is not None:
        prefix=[[e for e in r['events'] if e['step']<=changed] for r in (a,b)]
        if prefix[0]!=prefix[1]:
            raise ValueError('Exogenous physical trajectory diverged before the first changed command')
        paid=[s['landing'] for s in a['score']['shots'] if s['side']==1 and s['landing']<=changed*MP.DT+1e-8]
        if not paid:
            raise ValueError('Ordinary live actor changed before any real legal own landing allowed credit')
    return dict(ordinal=i+1,id=a['shot']['id'],own_frozen_live=[r['score']['learner'] for r in (a,b)],
                far_frozen_live=[r['score']['opponent'] for r in (a,b)],first_changed_control=changed,
                paid_landing_times_before_change=paid,exact_arrivals=same_offers(a,b),
                event_hashes=[r['tt243']['event_sha256'] for r in (a,b)])


def exposure(rows):
    groups=defaultdict(Counter); terminal=Counter(); per_release=[]
    for r in rows:
        ledger=r['tt287']; ending=r['events'][-1].get('reason') or ('cap' if ledger['normal_cap'] else ledger['physical_terminal'])
        terminal[ending]+=1
        per_release.append(dict(id=r['shot']['id'], **ledger, credited=r['planner'].get('credited_fragments',0)))
        for o in r['tt278']:
            group='opening' if o['leg']==0 else 'second_third' if o['leg']<=2 else 'after_third'
            sector=(o['selection'] or {}).get('sector','unplanned')
            origin='new_cell' if sector.startswith('cell:') else 'fallback' if sector!='unplanned' else sector
            for key in (group,group+'/'+origin,group+'/'+sector):
                groups[key]['legal']+=1;groups[key]['touched']+=o['touching'];groups[key]['paid']+=o['paid']
    return dict(phases={k:dict(v) for k,v in groups.items()},terminal=dict(terminal),by_release=per_release,
                credited=sum(v['credited'] for v in per_release),physical_cpu_s=sum(r['runtime_cpu_s'] for r in rows),
                wall_s=sum(v['wall_s'] for v in per_release))


def report():
    p=checked(); b=complete_boundary(); a=_read(LIVE)
    panels={r:_read(ROOT/(r+'.json.gz')) for r in ('before','after')}
    for role,d in panels.items():
        truth=p['source_digest'] if role=='before' else b['final']
        if d['cards']!=p['assessment'] or len(d['rows'])!=len(p['assessment']) or any(
            r['memory']['before']!=truth or r['memory']['after']!=truth for r in d['rows']):
            raise ValueError('Held panel incomplete or frozen bank differs')
    pairs=[]
    for c,u,v in zip(p['assessment'],panels['before']['rows'],panels['after']['rows'],strict=True):
        pairs.append(dict(id=c['id'],before=u['score']['learner'],after=v['score']['learner'],
                          far=[w['score']['opponent'] for w in (u,v)],first_actual_offer_available=[bool(w['tt278']) for w in (u,v)],
                          exact=same_offers(u,v)))
    exact_transition=defaultdict(Counter)
    for pair in pairs:
        for o in pair['exact']:
            change='_to_'.join(str(int(v)) for v in o['near_paid'])
            where='opening' if o['before_leg']==o['after_leg']==0 else 'later'
            for bucket in ('all',where,where+'/'+(o['sector'] or 'unknown')):
                exact_transition[bucket][change]+=1
    delta=[v['after']-v['before'] for v in pairs]
    def omit(i):
        subset=pairs[:i]+pairs[i+1:]
        return dict(id=pairs[i]['id'],delta=delta[i],paired=paired_delta(delta[:i]+delta[i+1:]),
                    retained={k:dict(median=float(np.median([r[k] for r in subset])),
                                     thresholds={str(x):sum(r[k]>=x for r in subset) for x in (5,15,30,100)})
                              for k in ('before','after')})
    largest=int(np.argmax(abs(np.asarray(delta))))
    model_results={role:dict(totals=fresh.tally(d['rows']),exposure=exposure(d['rows'])) for role,d in panels.items()}
    _write(ROOT/'results.json',dict(plan_sha256=_hash(PLAN),boundary=b,
           training=dict(totals=fresh.tally(a['rows']),exposure=exposure(a['rows']),turnover=turnover()),held=model_results,
           paired=paired_delta(delta), hold_by_preassigned_chronological_half=[paired_delta(delta[:N_HELD//2]),paired_delta(delta[N_HELD//2:])],
           largest_pair_removed=omit(largest),
           largest_positive_removed=omit(int(np.argmax(delta))) if max(delta)>0 else None,
           largest_negative_removed=omit(int(np.argmin(delta))) if min(delta)<0 else None,
           exact_matched_incoming_transitions={k:dict(v) for k,v in exact_transition.items()},
           pair_rows=pairs,forks=[matched_fork(i,_read(ROOT/f'fork-{i+1:02}.json.gz')['rows'][0],a['rows'][i]) for i in FORKS],
           sources={role:_hash(ROOT/(role+'.json.gz')) for role in panels}))


def verify():
    """At most one previously unseen paired gain; not another outcome screen."""
    results=_read(ROOT/'results.json')
    if results['plan_sha256']!=_hash(PLAN):
        raise ValueError('Verification requires complete frozen assigned comparisons')
    match=next((dict(id=r['id'],**o) for r in results['pair_rows'] for o in r['exact']
                if o['near_paid']==[False,True]),None)
    receipt=dict(pair_result_sha256=_hash(ROOT/'results.json'),match=match,replays={})
    if match is not None:
        for role in ('before','after'):
            d=_read(ROOT/(role+'.json.gz'))
            r=next(r for r in d['rows'] if r['shot']['id']==match['id'])
            proof=fresh.replay_record(role,d,r)
            if proof['clearance']['penetration_samples'] or proof['clearance']['samples']<=0:
                raise ValueError('Actual new paired return must clear the stock CAD check')
            receipt['replays'][role]=proof
    _write(ROOT/'native-witness.json',receipt)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','train','before','after','forks','report','verify','reserve'))
    mode=parser.parse_args().stage
    {'seal':seal,'train':train,'forks':forks,'report':report,'verify':verify,'reserve':reserve}.get(mode,lambda:exam(mode))()
