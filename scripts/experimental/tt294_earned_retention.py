"""Frozen equal-capacity replay of TT239 selection on the actual TT287/291 stream."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from . import tt239_streaming_coreset as earlier, tt279_wing_memory_cause as lineage
from . import tt287_ordinary_cell_learning as tt287, tt291_full_memory_course as tt291
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows


ROOT=Path('artifacts/tt294_earned_retention')
PLAN=ROOT/'protocol.json'
STREAM=ROOT/'earned-movement-stream.npz'
HISTORY=ROOT/'reconstruction.json'
DIAG=ROOT/'diagnostic-plan.json'
FIFO=tt291.LIVE
FILES={'fifo':FIFO,'coverage':ROOT/'coverage-bank.json','age_random':ROOT/'age-random-bank.json'}
OLDER,MID=LATE_START=tt287.SOURCE,tt287.LIVE
BANK=tt287.weights
N, SEED, DIAG_CAP=8,294021226,4
CASES=(11352,10756)
ROWS=768
EVALUATOR=('checked','resolved','evaluate','same_offers')


def stamp(path):
    with np.load(BANK(path)) as f:
        return int(f['serial'])


def reconstruct():
    base=load_rows(OLDER); start=stamp(OLDER)
    full=list(base); age=[0]*ROWS; ledger=[]; receipts=[]; origin=OLDER
    for name,source in (('ordinary287',tt287.LIVE),('turnover291',tt291.LIVE)):
        archive=_read(source); n=len(archive['rows']); end=load_rows(source)
        counts=[r['planner'].get('credited_fragments',0) for r in archive['rows']]
        new=sum(counts); overlap=ROWS-new
        if (len(base)!=ROWS or len(end)!=ROWS or not 0<overlap<ROWS
                or archive['carry_sha256']!=_hash(origin)
                or stamp(source)!=start+len(ledger)+n
                or not all(identical(a,b) for a,b in zip(full[-overlap:],end[:overlap],strict=True))):
            raise ValueError('Factual chronological segment does not reconstruct byte for byte')
        full.extend(end[-new:]); age.extend(j for j,m in enumerate(counts,len(ledger)+1) for _ in range(m))
        ledger.extend(archive['rows'])
        # The original TT239 check replays every actual FIFO digest boundary.
        actual_counts=earlier.verify_stream(full,np.asarray(age),{'rows':ledger},start,end)
        if actual_counts[-n:]!=counts:
            raise ValueError('Factual game write counts changed')
        receipts.append(dict(source=str(source),tape_sha256=_hash(source),bank_sha256=_hash(BANK(source)),
                             phase=name,after=start+len(ledger),changed_rows=new,overlap=overlap,starts=n,
                             updates_per_start=counts,legal_own=[r['score']['learner'] for r in archive['rows']]))
        origin=source
    if len(full)!=1552 or len(ledger)!=29 or sum(m['changed_rows'] for m in receipts)!=784:
        raise ValueError('Not the announced achieved post-TT287 + TT291 physical credit stream')
    age=np.asarray(age)
    if not STREAM.exists():
        earlier.write_motion(STREAM,full,age,start)
    frozen,f_age,f_start=earlier.read_motion(STREAM)
    if f_start!=start or not np.array_equal(age,f_age) or not all(identical(a,b) for a,b in zip(frozen,full,strict=True)):
        raise ValueError('Saved raw real movement vector differs')
    receipt=dict(start_serial=start,end_serial=start+len(ledger),same_bank_capacity=ROWS,movement_sha256=_hash(STREAM),
                 original_tape_sha256=_hash(OLDER),original_bank_sha256=_hash(BANK(OLDER)),
                 segments=receipts,verified_fifo_boundaries=len(ledger),replacements=784,
                 scope='Every entry acquired by factual physical FIFO training. Reconstructed selections are frozen '
                       'off-policy retention interventions and acquired no credits while using the new retention rule.')
    if HISTORY.exists() and _read(HISTORY)!=receipt:
        raise ValueError('Immutable reconstruction changed')
    _write(HISTORY,receipt)
    return full,age,start,receipt


def stratify(rows,age):
    # Outside the just-reconstructed era, separately mix entries actually
    # from TT275's forty wing exercises and its earlier entrant. Otherwise
    # match the coreset's age counts at every factual training game.
    older_boundary=stamp(lineage.BASE)
    return np.asarray([int(a) if a else (-1 if v[2][0]=='live' and v[2][1]>older_boundary else -2)
                       for v,a in zip(rows,age,strict=True)])


def selection(rows,age):
    b=earlier.CoverageBank(rows[:ROWS]); changes=[]
    for i in range(ROWS,len(rows)):
        dropped=b.offer(rows[i],i)
        if dropped is not None:
            changes.append([dropped,i])
    selected=b.indices()
    strata=stratify(rows,age)
    rng=np.random.default_rng(earlier.CONTROL_SEED)
    control=np.sort(np.concatenate([rng.choice(np.flatnonzero(strata==g),np.count_nonzero(strata[selected]==g),replace=False)
                                    for g in sorted(set(strata))]))
    return selected,control,strata,changes


def write_bank(k,rows,serial):
    source=FILES[k]
    model=lineage.frozen(rows,serial)
    h=tt287.COURSE.save(model,BANK(source))
    r=dict(cards=[],rows=[dict(memory=dict(after=model.priors.digest()))],serial=serial,checkpoint_sha256=h,
           original_verified_stream=_hash(HISTORY),scope='Frozen selection from factual physical FIFO experience.')
    if source.exists() and _read(source)!=r:
        raise ValueError('Changed fixed retention intervention')
    _write(source,r)


def build_banks():
    rows,age,start,receipt=reconstruct()
    c,a,groups,changes=selection(rows,age)
    fact=np.arange(len(rows)-ROWS,len(rows)); xs=np.asarray([earlier.descriptor(v) for v in rows]); stats={}
    for name,ids in (('fifo',fact),('coverage',c),('age_random',a),('mid',np.arange(306,306+ROWS))):
        x=xs[ids]; d=cdist(xs,x,'sqeuclidean').min(axis=1)**.5
        s=cdist(xs[:,:16],x[:,:16],'sqeuclidean').min(axis=1)**.5
        ids=ids.tolist()
        if name in ('coverage','age_random'):
            write_bank(name,[rows[i] for i in ids],receipt['end_serial'])
        phase=np.array([0 if g<=0 else 1 if g<=8 else 2 for g in groups])
        stats[name]=dict(indices=ids,phase_counts=np.bincount(phase[ids],minlength=3).tolist(),
                         exact_age_counts={str(j):int(v) for j,v in Counter(groups[ids]).items()},
                         distinct_paid_groups=len({rows[i][2] for i in ids}),
                         descriptor_p90=[float(np.quantile(d[phase==k],.9)) for k in range(3)],
                         context_p90=[float(np.quantile(s[phase==k],.9)) for k in range(3)])
    if stats['coverage']['exact_age_counts']!=stats['age_random']['exact_age_counts']:
        raise ValueError('Retained ages no longer match before measuring coverage effects')
    f=ROOT/'bank-selections.json'
    d=dict(factual_stream=_hash(HISTORY),record=stats,coverage_replacements=changes,
           earliest_fixed_group=['pre-TT275','TT275'],new_group='exact factual practice point',
           seed=earlier.CONTROL_SEED,descriptor='unchanged TT239 public query + issued relative joint reference at five knots')
    if f.exists() and _read(f)!=d:
        raise ValueError('Candidate generation was repeated with a different rule')
    _write(f,d)
    return f


def prior_manifests():
    label=re.compile(r'^tt(\d+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        m=label.match(folder.name)
        if not m or not folder.is_dir() or int(m[1])>=294:
            continue
        for f in sorted(folder.rglob('*.json')):
            if ('protocol' in f.stem or f.name in ('design.json','plan.json','next-reserve.json') or f.stem.endswith('-plan')):
                yield f


def make_fresh():
    old=tt287.checked()
    histories={str(p):_hash(p) for p in prior_manifests()}
    shots=measured_launches(tt287.FEEDS)
    denied=set(old['excluded_ids'])
    seen_seeds=set()
    for f in histories:
        for q in tt287.fresh.records(_read(Path(f))):
            i=q.get('id',q.get('release'))
            if i in shots:
                denied.add(i)
            seen_seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    def fp(i):
        return digest_json([v for k,v in sorted(shots[i].items()) if k!='id'])
    seen={fp(i) for i in denied if i in shots}
    low,high=np.asarray(old['measurement_bounds'])
    pool=[]
    for i,r in sorted(shots.items()):
        x=np.asarray([r[k] for k in tt287.fresh.KEYS]); identity=fp(i)
        if i not in denied and identity not in seen and np.all((x>low)&(x<high)):
            pool.append(i);seen.add(identity)
    rng=np.random.default_rng(SEED)
    def seed():
        while (i:=int(rng.integers(1,2**30))) in seen_seeds:
            pass
        seen_seeds.add(i)
        return i
    cards=[dict(card(int(i),'full',j,seed()),profile='reach',opening='random',reply_seed=seed())
           for j,i in enumerate(rng.choice(pool,N,replace=False))]
    return cards,histories,[fp(c['id']) for c in cards],len(pool)


def seal():
    if PLAN.exists():
        return checked()
    ROOT.mkdir(exist_ok=True,parents=True)
    selected=build_banks()
    cards,history,fingerprints,pool=make_fresh()
    diag_sources=(tt291.ROOT/'before.json.gz', tt287.ROOT/'after.json.gz')
    diagnoses=[]
    for ident,source in zip(CASES,diag_sources,strict=True):
        c=next(c for c in _read(source)['cards'] if c['id']==ident)
        diagnoses.append(c)
    _write(DIAG,dict(assessment=diagnoses,cap=DIAG_CAP,scope='Fixed known core miss and earlier outer gain. Never held.'))
    inputs=(*FILES.values(),*[BANK(f) for f in FILES.values()],OLDER,BANK(OLDER),MID,BANK(MID),HISTORY,STREAM,selected,
            DIAG,tt287.PLAN,tt291.PLAN,tt287.FEEDS,*diag_sources,tt291.ROOT/'after.json.gz',
            tt287.ROOT/'native-witness.json',tt287.opponent.ATLAS,tt287.opponent.ROUTES,*tt287.opponent.OFFER_SOURCES,
            Path(tt287.opponent.__file__),Path(tt287.active.__file__),Path(earlier.__file__),Path(__file__))
    p=dict(schema='tt294-factual-stream-coreset-age-match-frozen-v1',assessment=cards,history_at_assignment=history,
           fingerprints=fingerprints,eligible=f'{pool} not previously assigned distinct measurements',seed=SEED,cap=tt287.CAP,
           pinned={str(f):_hash(f) for f in inputs},evaluator={k:sha256(getsource(getattr(tt287,k)).encode()).hexdigest() for k in EVALUATOR},
           decision='One choice of each fixed bank from the exact 768+784 actual movement stream; no diagnostic '
                    'or held score may alter assignment, diversity or age match. Test three banks on eight whole '
                    'fresh TT273 starts, preserving all natural outcomes and blanks. Existing TT291 11352 and '
                    'TT287 10756 are separate short archived opening diagnostics with exact same physical cards. '
                    'Reuse stored mid and late core tapes and stored mid outer tape. Do not select a winning '
                    'deployment from these eight starts. Relative age control, actually matched payoff, and '
                    'whole-point median/tails have distinct interpretations. A positive screen can only motivate '
                    'a new prospective live retention course, not prove one already occurred.')
    _write(PLAN,p)
    print('TT294 sealed', [c['id'] for c in cards],pool,flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pinned'].items()):
        raise ValueError('Sealed archive, assignment or unchanged near/far rule differs')
    if any(sha256(getsource(getattr(tt287,k)).encode()).hexdigest()!=h for k,h in p['evaluator'].items()):
        raise ValueError('Physical evaluation callbacks changed')
    return p


def play(role,diagnostic=False):
    p=checked(); source=FILES[role]; end=ROOT/(('probe-' if diagnostic else 'held-')+role+'.json.gz')
    plan=DIAG if diagnostic else PLAN
    if diagnostic and role=='fifo':
        # The known late core fault already has one complete trusted tape.
        plan=ROOT/'probe-fifo-plan.json'
        subset=dict(assessment=_read(DIAG)['assessment'][1:])
        if plan.exists() and _read(plan)!=subset:
            raise ValueError('Changed sole unreplayed FIFO probe')
        if not plan.exists():
            _write(plan,subset)
    amt=len(_read(plan)['assessment'])
    if end.exists() and len(_read(end)['rows'])==amt:
        return
    orig=tt287.MP.play

    def trace(*args,**kw):
        m=args[10]
        examiner=lineage.Trace(m,stamp(OLDER)); original=m.search

        def peek(t,*inputs):
            current=sys.gettrace()
            try:
                sys.settrace(examiner.outer)
                return original(t,*inputs)
            finally:
                sys.settrace(current)

        with patch.object(m,'search',peek),patch.object(m.priors,'priors',examiner.retrieval):
            r=orig(*args,**kw)
        r['tt294_ancestry']=examiner.trace
        return r

    if diagnostic:
        with patch.object(tt287,'CAP',DIAG_CAP),patch.object(tt287.MP,'play',trace):
            tt287.evaluate(role='retention_probe_'+role,plan=plan,path=end,source=source,draw_count=amt)
    else:
        tt287.evaluate(role='retention_held_'+role,plan=plan,path=end,source=source,draw_count=amt)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','probe','held'))
    parser.add_argument('role',choices=FILES,nargs='?',default='fifo')
    a=parser.parse_args()
    seal() if a.stage=='seal' else play(a.role,a.stage=='probe')
