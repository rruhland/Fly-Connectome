"""Audit a functional write guard on already recorded public query lists. No plant runs."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import tt320_low_memory_interference as historical, tt360_high_vs_ordinary as newer
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt370_functional_guard')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
CASES=(2985,3129)
MODES=('before','after','append','evict')
OWN={'high':newer.HIGH,'ordinary':newer.tape('ordinary-train')}
EPS=1e-10
SEARCH_GROUP_LIMIT=48
PLAYER=historical.MP


def traced(case,role):return historical.ROOT/(f'{case}-{role}.json.gz')


def arrbytes(x):return np.ascontiguousarray(x,dtype='<f8').tobytes()


def signature(x):return sha256(arrbytes(x)).hexdigest()


def row_id(row):
    x,g,tag=row
    return sha256(arrbytes(x)+arrbytes(g)+repr(tag).encode()).hexdigest()


def rank_distance(rows,key):
    if len(rows)==0:return np.empty(0)
    return np.maximum(0.,np.linalg.norm(np.array([v[0] for v in rows])-key,axis=1)-.10)


@dataclass(frozen=True)
class Anchor:
    case:int
    tick:int
    key:np.ndarray
    cutoff:float
    locked:tuple
    lookup:tuple


@dataclass(frozen=True)
class Packet:
    course:str
    original:tuple
    label:tuple
    rows:tuple
    ball:str
    payload:str


def plan():
    originals=[historical.PLAN,newer.PLAN,newer.SOURCE,*OWN.values(),*[historical.WEIGHTS(x) for x in [newer.SOURCE,*OWN.values()]],
           *[traced(i,k) for i in CASES for k in MODES],Path(__file__),Path(PLAYER.__file__)]
    p=dict(schema='tt370-read-only-functional-shortlist-preservation-v1',ids=list(CASES),
          sources={str(f):_hash(f) for f in originals},old_row_capacity=768,no_new_simulation=True,
          exact_output_invariant='At each archived public query, retain every originally returned learned row exactly and in '
              'relative order. Admit a distinct new packet only if its best online distance exceeds the original seventh '
              'candidate distance by 1e-10. Existing static demos and original unchanged causal body/ball/planner state are '
              'assumptions. An unchanged exact query slate is not a physical measurement or a near-state generalization.',
          data='All recorded stock searches of both known previously paid TT320 receives before the actual initial near '
              'touch. Validate the observer against archived TT320 insertion / removal outcomes, then process all '
              'factual TT352-high and TT360-ordinary earned packets in both source orders. Retrospective distinct physical '
              'episodes are namespaced to avoid collisions. Deduplicate only exactly identical, physically matched '
              'packets. Both streams are already-recorded interaction evidence, not a newly played merged course.',
          replacement='Preserve the relative order of existing rows. Prefer the oldest eligible unprotected whole packet '
              'or deterministic first exact subset of at most the oldest 48 unprotected packets with equal row count. '
              'Reject if no exact replacement, or if the new packet could outrank any protected seven-candidate slate. '
              'Protection has no extra acting memory, reward detector, selector, or extra command-time search.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Functional proof sources or invariants changed')
    if not PLAN.exists():_write(PLAN,p)
    return p


def anchors(old):
    g=[]
    for i in CASES:
        row=_read(traced(i,'before'))['rows'][0]['tt320']; m=row['summary']
        if not m['paid'] or not m['reply']:raise ValueError('Must protect an actually paid and answered old action')
        for data in row['trace']:
            if data['tick']/60.>=m['hit']['time']:continue
            sky=data['public'];actual=data['retrieval_rank']; count=actual['returned'];picked=actual['actual'][:count]
            if count!=7 or len(picked)!=7 or len({tuple(a['tag']) for a in picked})!=7:
                raise ValueError('Guard requires exact archived stock seven-return semantics')
            k=PLAYER.query(*[np.asarray(sky[q]) for q in ('estimate','encoders','reference')])
            if not np.array_equal(k,sky['key']):raise ValueError('Public replay key evaluates differently')
            ds=rank_distance(old,k); locked=[]
            for x in picked:
                if not x['online']:continue
                j=x['slot'];m0=old[j]
                if (list(m0[-1])!=x['tag'] or signature(m0[1])!=x['sha256'] or
                    abs(x['dist']-ds[j])>EPS or any(z[-1]==m0[-1] and ds[k]<ds[j]-EPS for k,z in enumerate(old))):
                    raise ValueError('Archived public causal evidence cannot pin new-memory input')
                locked.append(j)
            g.append(Anchor(i,data['tick'],k,picked[-1]['dist'],tuple(locked),
                            tuple((x['sha256'],x['online']) for x in picked)))
    if len(g)!=6:raise ValueError('Expected every assigned causal stock search')
    return g


def grouped(rows):
    d={}
    for x in rows:d.setdefault(x[-1],[]).append(x)
    return d


def grade(rows,old,g):
    prior=set(map(row_id,old)); now=Counter(map(row_id,rows)); added=[x for x in rows if row_id(x) not in prior];out=[]
    for a in g:
        missing=[j for j in a.locked if row_id(old[j]) not in now]
        near=[i for i,z in enumerate(rank_distance(added,a.key)) if z<=a.cutoff+EPS]
        out.append(dict(id=a.case,tick=a.tick,must_change_or_decline=bool(missing or near),locked_rows_missing=missing,
                        competing_added_groups=[list(z) for z in sorted({added[j][-1] for j in near},key=repr)]))
    return out


def tape_paid_identity(row,o):
    t=o['near_contact']['time']; re=row['events']; side1=next(z for z in re if z['kind']=='legal_return' and z['side']==1 and z['time']>t)
    own=next(z for z in re if z.get('collider')=='learner_racket' and z['kind']=='separation' and t<=z['time']<=side1['time'])
    return digest_json([arrival(re,o),o['near_contact'],own,side1])


def payment_packets(old,serial):
    outputs={}; seen={}
    for stage,f in OWN.items():
        gained=load_rows(f); rec=_read(f); n=sum(q['planner'].get('credited_fragments',0) for q in rec['rows'])
        if (rec['carry_sha256']!=_hash(newer.SOURCE) or len(gained)!=len(old) or n<=0 or
            any(row_id(x)!=row_id(y) for x,y in zip(old[n:],gained[:-n],strict=True))):
            raise ValueError('Current two factual streams are not exact chronological descendants of entrance')
        bank=grouped(gained[-n:]); out=[]
        for g,rows in bank.items():
            origin=rec['rows'][g[1]-serial-1]; hits=[q for q in origin['placements']['delivered'] if q['near_landed']]
            if g[0]!='live' or not 1<=g[1]-serial<=len(rec['rows']) or not 1<=g[2]<=len(hits):
                raise ValueError('Invalid actual rewarded source movement')
            ball=tape_paid_identity(origin,hits[g[2]-1]); b=sha256(b''.join(arrbytes(x)+arrbytes(y) for x,y,_ in rows)).hexdigest()
            # Namespace every independent packet before deriving chronological cells. The suffix affects only
            # collision prevention for this retrospective merge; it is not a learned input or a selection preference.
            stable=seen.setdefault((ball,b),g+(stage,))
            out.append(Packet(stage,g,stable,tuple((x,y,stable) for x,y,_ in rows),ball,b))
        outputs[stage]=out
    return outputs


def replacement(groups,rows,lock):
    # Stable deterministic subset sum. An archive group is indivisible. Stop at the first feasible combination.
    available={0:()}
    for k,n in list((k,len(v)) for k,v in groups.items() if k not in lock)[:SEARCH_GROUP_LIMIT]:
        for q,r in list(available.items()):
            m=q+n
            if m>rows:continue
            available.setdefault(m,r+(k,))
            if m==rows:return available[m]
    return None


def audit_stream(old,packets,g,order):
    o=list(old); live_labels={v[-1] for v in o}; locks={old[i][-1] for k in g for i in k.locked}; known=set();notes=[]
    naive=[]
    for key in order:
        for p in packets[key]:
            if p.label not in {v[-1] for v in naive}:naive.extend(p.rows)
            why=[]
            if p.label in known:status='exact_paid_duplicate'
            else:
                known.add(p.label)
                for a in g:
                    if rank_distance(p.rows,a.key).min()<=a.cutoff+EPS:why.append([a.case,a.tick])
                evict=replacement(grouped(o),len(p.rows),locks) if not why else None
                if why:status='changes_protected_query'
                elif not evict:status='no_equal_unprotected_group_subset'
                else:
                    status='admitted'
                    evict=set(evict); o=[q for q in o if q[-1] not in evict]+list(p.rows)
                    if len(o)!=len(old) or not locks<={q[-1] for q in o}:
                        raise ValueError('Atomic protected packet replacement changed the capacity or guard groups')
            notes.append(dict(course=p.course,original_tag=list(p.original),trial_label=list(p.label),size=len(p.rows),
                              native_receipt_sha256=p.ball,state=status,blocked_public_keys=why))
    protected=grade(o,old,g)
    if any(a['must_change_or_decline'] for a in protected):raise ValueError('Guard accepted a known functional change')
    return dict(order=list(order),packets=dict(Counter(x['state'] for x in notes)),
                admitted_rows=sum(x['size'] for x in notes if x['state']=='admitted'),
                number_of_original_rows_remaining=sum(v[-1] in live_labels for v in o),
                grade=protected,naive_same_capacity_oldest_eviction_grade=grade((list(old)+naive)[-len(old):],old,g),
                timeline=notes,retained_sha256=digest_json(list(map(row_id,o))))


def run():
    t=process_time();p=plan(); membership,_,serial,_,_=historical.split();old=membership['before']
    if historical.SOURCE['before']!=newer.SOURCE:raise ValueError('Old protected physical cases use different entrance memory')
    g=anchors(old);facts={}
    for k in MODES:
        f=grade(membership[k],old,g)
        facts[k]=dict(checks=f)
        for i in CASES:
            q=_read(traced(i,k))['rows'][0]['tt320']; base0=_read(traced(i,'before'))['rows'][0]['tt320']['trace'][0]
            view=q['trace'][0]; paired=view['public']['key']==base0['public']['key']; r=dict(key_exact=paired,actual_paid=q['summary']['paid'])
            if paired:
                act=tuple((j['sha256'],j['online']) for j in view['retrieval_rank']['actual'][:view['retrieval_rank']['returned']]);
                incumbent=next(a for a in g if a.case==i and a.tick==base0['tick']);r['observed_ordered_slate_changed']=act!=incumbent.lookup
                risk=next(a for a in f if a['id']==i and a['tick']==base0['tick'])['must_change_or_decline'];r['functional_guard_declines']=risk
                if act!=incumbent.lookup and not risk:raise ValueError('A known exact initial changed slate escaped the guard')
            facts[k][str(i)]=r
    packets=payment_packets(old,serial)
    a,b=(Counter({p.original:len(p.rows) for p in packets[k]}) for k in ('high','ordinary'))
    result=dict(protocol_sha256=_hash(PLAN),new_native_games=0,new_rendered_frames=0,
                archive_anchors=[dict(case=v.case,tick=v.tick,locked_slots=list(v.locked),cutoff=v.cutoff) for v in g],
                protected_original_rows=len({j for a in g for j in a.locked}),
                colliding_original_group_labels=len(a.keys()&b.keys()),same_tag_row_multiplicity_overlap=sum((a&b).values()),
                exact_duplicate_packets=sum(p.course!=p.label[-1] for ps in packets.values() for p in ps),
                unprotected_factual_exits={k:grade(load_rows(f),old,g) for k,f in OWN.items()},
                archived_controls=facts,
                guarded_counterfactual_streams=[audit_stream(old,packets,g,o) for o in (('high','ordinary'),('ordinary','high'))],
                cpu_s=process_time()-t)
    _write(RESULT,result)
    print({q:result[q] for q in ('protected_original_rows','colliding_original_group_labels','exact_duplicate_packets','cpu_s')})
    print({k:{g:v for g,v in s.items() if g!='checks'} for k,s in facts.items()})
    for s in result['guarded_counterfactual_streams']:
        print(s['order'],s['packets'],s['admitted_rows'])


if __name__=='__main__':run()
