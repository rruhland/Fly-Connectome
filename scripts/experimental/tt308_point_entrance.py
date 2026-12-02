"""Freeze each original TT307 practice point at its own exact motor entrance."""
from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter
from hashlib import sha256
from inspect import getsource
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

from . import tt307_carried_transfer as source, tt294_earned_retention as retention
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import identical, load_rows
from .tt258_matched_receives import arrival

ROOT=Path('artifacts/tt308_point_entrance')
PLAN=ROOT/'protocol.json'
ENTRANCES=ROOT/'entrances.json'
SNAPS=ROOT/'prefix-checkpoints'
LIVE=source.tape('live')
ORIG=source.tape('frozen')
START=source.SOURCE
game=source.game
N=source.N
CAPACITY=768


def seal():
    p=source.seal()
    if PLAN.exists():
        v=_read(PLAN)
        if (v['practice']!=p['practice']
                or any(_hash(Path(s))!=h for s,h in v['inputs'].items())
                or any(sha256(getsource(getattr(game,k)).encode()).hexdigest()!=h
                       for k,h in v['evaluator'].items())):
            raise ValueError('Sealed entrance experiment changed')
        return p,v
    paths=(source.PLAN,START,game.weights(START),Path(source.__file__),game.COURSE.OPTIC,game.MP.BANK,
           game.opponent.ATLAS,game.opponent.ROUTES,*game.opponent.OFFER_SOURCES,
           Path(game.opponent.__file__),Path(game.active.__file__))
    v=dict(schema='tt308-exact-factual-entrance-freeze-v1',practice=p['practice'],card_shot_sha256=digest_json(p['shots']),
           inputs={str(f):_hash(f) for f in paths},
           evaluator={k:sha256(getsource(getattr(game,k)).encode()).hexdigest()
                      for k in ('evaluate','resolved','same_offers','matched_fork')},
           baseline='The original TT307 frozen entrance control always starts from exact TT296 recent FIFO. '
                    'TT308 controls hold fixed each point’s individually attained TT307 live entrance archive, '
                    'prohibiting only the reward writes from that point. The actual uninterrupted TT307 live '
                    'course gets both those retained earlier rows and new duly earned writes during the point.',
           test='Freeze all twelve entrance digests, cards and shot hashes before running any new control. '
                'Reuse the first TT307 frozen point, which already began at its own actual entrance. '
                'One natural ordinary TT273 launch per other frozen entrance, same recorded rotated feed, '
                'same streams, 240 alternating cap and stock controller. No known result or measurement '
                'changes roster, bank, action, or amount. Count all misses, zeros and far-delivery failures. '
                'Check both the score decomposition and every exact shared incoming. Between current-point '
                'live and own-entrance frozen, protect equality of physical prefix through the first '
                'changed command and require a genuine earlier own legal payment before each divergence.',
           historical='Assignment sealed while antecedent TT307 is running. Any retained prefix checkpoint '
                      'must agree with the paired atomic tape checksum and exact final native prefix. '
                      'Final overlap alone is preferred if all genuine writes can be reconstructed from it.')
    ROOT.mkdir(parents=True,exist_ok=True)
    SNAPS.mkdir(parents=True,exist_ok=True)
    _write(PLAN,v)
    return p,v


def sha(b):
    return sha256(b).hexdigest()


def decode(b):
    with np.load(BytesIO(b),allow_pickle=False) as f:
        n=int(f['serial'])
        rows=list(zip(f['states'],f['goals'],map(literal_eval,f['tags']),strict=True))
    if len(rows)!=CAPACITY:
        raise ValueError('Not a complete fixed-capacity bank')
    return n,rows


def stamp(model, serial):
    return retention.lineage.frozen(model,serial).priors.digest()


def snapshot(p=None):
    """Take only a checksum-aligned pair, tolerating a concurrent atomic write."""
    if p is None:
        p,_=seal()
    if not LIVE.exists() or not game.weights(LIVE).exists():
        return None
    d=_read(LIVE)
    n=len(d['rows'])
    if not n:
        return None
    payload=game.weights(LIVE).read_bytes()
    if sha(payload)!=d['checkpoint_sha256']:
        return None
    if d['cards']!=p['practice'] or d['carry_sha256']!=_hash(START):
        raise ValueError('Factual live course changed')
    s,rows=decode(payload)
    s0=retention.stamp(START)
    if s!=s0+n or stamp(rows,s)!=d['rows'][-1]['memory']['after']:
        raise ValueError('Checkpoint does not contain the attained complete point boundary')
    doc=SNAPS/f'prefix-{n:02}.json'
    weights=game.weights(doc)
    metadata=dict(through=n,serial=s,checkpoint_sha256=sha(payload),
                  prefix_sha256=digest_json(d['rows']),last_attained=d['rows'][-1]['memory']['after'],
                  original_plan_sha256=_hash(source.PLAN))
    if doc.exists():
        if _read(doc)!=metadata or _hash(weights)!=metadata['checkpoint_sha256']:
            raise ValueError('Historical checkpoint was not immutable')
    else:
        tmp=weights.with_name(weights.name+'.tmp')
        tmp.write_bytes(payload);tmp.replace(weights)
        _write(doc,metadata)
        print('stable prefix archived',n,s,flush=True)
    return n


def counts(d):
    return [r['planner'].get('credited_fragments',0) for r in d['rows']]


def bridge(older,newer,start,through,ranges):
    """One factual segment. No new row can have been fully evicted between snapshots."""
    k=sum(ranges)
    if not 0<=k<CAPACITY or len(older)!=CAPACITY or len(newer)!=CAPACITY:
        raise ValueError('Missing genuine overlapping observations across a turnover')
    l=CAPACITY-k
    if not all(identical(x,y) for x,y in zip(older[k:],newer[:l],strict=True)):
        raise ValueError('Retained physical states, goals or tags differ across adjacent checkpoints')
    out=[]; cursor=l
    for s,n in enumerate(ranges,start+1):
        rows=newer[cursor:cursor+n]
        if len(rows)!=n or any(x[2][:2]!=('live',s) for x in rows):
            raise ValueError('Actual movement count/date has an uncredited or lost row')
        cursor+=n
        out.append(rows)
    if cursor!=CAPACITY or start+len(out)!=through:
        raise ValueError('Segment does not reach exact serialized physical boundary')
    return out


def entrance_file(i):
    return ROOT/f'entrance-{i+1:02}.json'


def frozen_plan(i):
    return ROOT/f'assignment-{i+1:02}.json'


def tape(i):
    return ROOT/f'frozen-entrance-{i+1:02}.json.gz'


def build():
    p,v=seal()
    d=source.verify('live',p)
    if len(d['rows'])!=N:
        raise ValueError('Final factual tape not complete')
    s0=retention.stamp(START)
    old=load_rows(START); final=load_rows(LIVE); assigned=counts(d)
    n=sum(assigned)
    link={0:(s0,old,_hash(game.weights(START))),N:(retention.stamp(LIVE),final,_hash(game.weights(LIVE)))}
    if n>=CAPACITY:
        for f in sorted(SNAPS.glob('prefix-*.json')):
            q=_read(f); j=q['through']; data=game.weights(f)
            if (q['prefix_sha256']!=digest_json(d['rows'][:j])
                    or _hash(data)!=q['checkpoint_sha256']
                    or q['last_attained']!=d['rows'][j-1]['memory']['after']):
                raise ValueError('Saved intermediate snapshot not a valid factual prefix')
            k,b=decode(data.read_bytes())
            if k!=s0+j:
                raise ValueError('Intermediate checkpoint serial changed')
            link[j]=k,b,q['checkpoint_sha256']
    if link[N][0]!=s0+N:
        raise ValueError('Final serial does not belong to the chronological run')
    j=0; recovered=[]; segments=[]
    while j<N:
        has=[k for k in link if j<k and sum(assigned[j:k])<CAPACITY]
        if not has:
            raise ValueError(f'Need an exact intermediate validated checkpoint from live stopped before point {j+1}')
        k=max(has)
        recovered.extend(bridge(link[j][1],link[k][1],s0+j,s0+k,assigned[j:k]))
        segments.append(dict(from_point=j,through_point=k,retained_overlap=CAPACITY-sum(assigned[j:k]),
                             exactly_old=link[j][2],observed_new=link[k][2]))
        j=k
    path=list(old)
    layout=[]
    for i,r in enumerate(d['rows']):
        start=path[-CAPACITY:]
        before=stamp(start,s0+i)
        if before!=r['memory']['before']:
            raise ValueError(f'Incorrect own point entrance digest {i+1}')
        tags=[t[2] for _,_,t in recovered[i]]
        if tags!=sorted(tags) or any(not 1<=t<=r['score']['learner'] for t in tags):
            raise ValueError('Factual rows cannot be charged to an unearned payment')
        path.extend(recovered[i]);after=stamp(path[-CAPACITY:],s0+i+1)
        if after!=r['memory']['after']:
            raise ValueError(f'Incorrect own point after digest {i+1}')
        f=entrance_file(i); m=retention.lineage.frozen(start,s0+i)
        h=game.COURSE.save(m,game.weights(f))
        doc=dict(cards=[],rows=[dict(memory=dict(after=before))],checkpoint_sha256=h,serial=s0+i,
                 actual_card=p['practice'][i],ordinal=i+1,parent=_hash(PLAN),live_sha256=_hash(LIVE),
                 role='Factual TT307 entrance, verified before and after this chronological point')
        if f.exists() and _read(f)!=doc:
            raise ValueError('Already materialized point entrance changed')
        if not f.exists():
            _write(f,doc)
        sel=dict(assessment=p['practice'][i:i+1],ordinal=i+1,
                 whole_plan=_hash(PLAN),entrance=_hash(f))
        ff=frozen_plan(i)
        if ff.exists() and _read(ff)!=sel:
            raise ValueError('One-point evaluation assignment changed')
        if not ff.exists():
            _write(ff,sel)
        layout.append(dict(ordinal=i+1,id=p['practice'][i]['id'],serial=s0+i,before=before,after=after,
                           saved_bank_sha256=h,receipt_sha256=_hash(f),one_point_plan_sha256=_hash(ff),
                           inserted=assigned[i],known_original_frozen_reuse=(i==0)))
    if not all(identical(a,b) for a,b in zip(path[-CAPACITY:],final,strict=True)):
        raise ValueError('Verified boundary reconstruction did not reach actual saved final FIFO')
    out=dict(protocol_sha256=_hash(PLAN),source_live_sha256=_hash(LIVE),source_final_sha256=_hash(game.weights(LIVE)),
             chronological_trace=layout,segments=segments,capacity=CAPACITY,actual_writes=n)
    if ENTRANCES.exists() and _read(ENTRANCES)!=out:
        raise ValueError('Already sealed entrances changed')
    if not ENTRANCES.exists():
        _write(ENTRANCES,out)
    print('all entrances fixed',len(layout),n,'segments',segments,flush=True)
    return out


def prepare():
    p,_=seal()
    start=monotonic()
    while monotonic()-start<1100:
        if snapshot(p)==N:
            return build()
        sleep(2.)
    raise TimeoutError('Factual TT307 worker did not reach all twelve ordinary points')


def checked():
    p,v=seal(); much=_read(ENTRANCES)
    if (much['protocol_sha256']!=_hash(PLAN) or much['source_live_sha256']!=_hash(LIVE)
            or much['source_final_sha256']!=_hash(game.weights(LIVE)) or len(much['chronological_trace'])!=N):
        raise ValueError('Frozen assessment cannot change because of reported performance')
    for i,q in enumerate(much['chronological_trace']):
        if (q['receipt_sha256']!=_hash(entrance_file(i)) or q['saved_bank_sha256']!=_hash(game.weights(entrance_file(i)))
                or q['one_point_plan_sha256']!=_hash(frozen_plan(i))):
            raise ValueError('Physical entrance checkpoint was modified')
    return p,v,much


def verify_row(d,i,p,much):
    before=much['chronological_trace'][i]['before']
    r=d['rows'][0]
    if (len(d['rows'])!=1 or d['cards']!=p['practice'][i:i+1] or d['cap']!=game.CAP
            or d['checkpoint_sha256']!=_hash(game.weights(tape(i))) or d['carry_sha256']!=_hash(entrance_file(i))
            or d['plan_sha256']!=_hash(frozen_plan(i)) or r['memory']!=dict(before=before,after=before)
            or r['shot']!=p['shots'][str(p['practice'][i]['id'])] or r['planner'].get('credited_fragments',0)):
        raise ValueError('One full matched point did not remain frozen at its own factual entrance')
    return r


def run():
    p,_,much=checked()
    base=_read(ORIG)
    first=base['rows'][0]
    if (base['cards']!=p['practice'] or base['carry_sha256']!=_hash(START)
            or first['memory']['before']!=much['chronological_trace'][0]['before']
            or first['memory']['before']!=first['memory']['after']):
        raise ValueError('Reusing first frozen point requires proof of the exact same start')
    def measure(path):
        if Path(path)!=game.FEEDS:
            raise ValueError('Unexpected actual release source')
        return {int(k):v for k,v in p['shots'].items()}
    for i in range(1,N):
        dst=tape(i)
        with (patch.object(game.MP,'measured_launches',measure),
              patch.object(game,'FORKS',()),patch.object(game,'checked',lambda:p)):
            game.evaluate(role='own-factual-entrance',plan=frozen_plan(i),path=dst,
                          source=entrance_file(i),draw_count=1,live=False)
        verify_row(_read(dst),i,p,much)


def actual_change(a,b):
    return next((t for t,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)


def first_approach(a,b,case):
    c=case['first_changed_control']
    if c is None:
        return None
    ti=c*game.MP.DT
    prefix=lambda r:[e for e in r['events'] if e['time']<=ti+1e-9]
    if digest_json(prefix(a))!=digest_json(prefix(b)):
        raise ValueError('Different actual physics before the first changed control')
    found=[]
    for r in (a,b):
        deliveries=r['placements']['delivered']
        active=[o for o in deliveries if o['far_contact']['time']<=ti and
                (o['near_contact'] is None or ti<=o['near_contact']['time'])]
        if active:
            o=active[-1]; when='incoming'
        else:
            o=next((o for o in deliveries if o['far_contact']['time']>ti),None)
            when='upcoming'
        if o is None:
            found.append(None)
        else:
            dep=next((e for e in r['events'] if o['near_contact'] is not None and e['kind']=='separation'
                      and e.get('collider')=='learner_racket' and e['time']>=o['near_contact']['time']),None)
            next_ball=next((w for w in deliveries if w['leg']>o['leg']),None)
            found.append(dict(leg=o['leg'],arrival=arrival(r['events'],o),paid=o['near_landed'],
                              phase_at_first_difference=when,
                              far_contact=o['far_contact']['time'],
                              near_bounce=o['near_bounce']['time'],touch=o['near_contact'] is not None,
                              actual_near_departure=None if dep is None else dep['velocity'],
                              next_actual_near_bounce=None if next_ball is None else next_ball['near_bounce']['location']))
    return dict(time_s=ti,inputs=found,
                first_different_signed_commands=[a['actions'][c],b['actions'][c]],
                same_ensuing_actual_arrival=bool(all(found) and found[0]['arrival']==found[1]['arrival']))


def describe(rows):
    own=[r['score']['learner'] for r in rows]
    far=[r['score']['opponent'] for r in rows]
    failure=Counter()
    for r in rows:
        req=r['placements']['requested']; recv={v['leg'] for v in r['placements']['delivered']}
        ending=(r['events'][-1]['time']+1e-9)
        for i,q in enumerate(req):
            stop=req[i+1]['time_s'] if i+1<len(req) else ending
            legal=any(v['kind']=='legal_return' and v['side']==1 and q['time_s']<=v['time']<stop for v in r['events'])
            failure['eligible_far_no_legal_return']+=legal and q['leg'] not in recv
            failure['no_eligible_far_feed']+=not legal
    return dict(own=own,far=far,total_own=sum(own),total_far=sum(far),median=float(np.median(own)),
                zeros=own.count(0),at_least={str(k):sum(x>=k for x in own) for k in (5,15,30,100)},
                failures=dict(failure),physical_cpu_s=sum(r['runtime_cpu_s'] for r in rows))


def per_payment(much,actual):
    """Recover actual stored descendants of each legal event, not an inferred credit."""
    rows=load_rows(START); s0=retention.stamp(START); writes=[]
    for spec in much['segments']:
        j,k=spec['from_point'],spec['through_point']
        newer=load_rows(LIVE) if k==N else decode(game.weights(SNAPS/f'prefix-{k:02}.json').read_bytes())[1]
        moves=bridge(rows,newer,s0+j,s0+k,[r['inserted'] for r in much['chronological_trace'][j:k]])
        for i, q in enumerate(moves,j):
            jobs=Counter(t[2] for _,_,t in q)
            if any(not 1<=pay<=actual[i]['score']['learner'] for pay in jobs):
                raise ValueError('Unpaid movement appears in reconstruction')
            writes.append([jobs[pay] for pay in range(1,actual[i]['score']['learner']+1)])
        rows=newer
    if len(writes)!=N:
        raise ValueError('Not every prior physical credit could be audited')
    return writes


def compare(x,y,*,with_prefix=False,writes=None):
    a=[r['score']['learner'] for r in x];b=[r['score']['learner'] for r in y]
    g=[v-u for u,v in zip(a,b,strict=True)]
    details=[]
    for i,(l,r) in enumerate(zip(x,y,strict=True)):
        if with_prefix:
            f=game.matched_fork(i,l,r)
            info=first_approach(l,r,f)
            if info and not r['planner'].get('credited_fragments',0):
                raise ValueError('Control difference without any factual current-point credit')
            if writes is not None:
                f['actual_new_rows_by_payment']=writes[i]
                n=len(f['paid_landing_times_before_change'])
                f['actual_new_rows_before_difference']=sum(writes[i][:n]) if info else None
                if info and not f['actual_new_rows_before_difference']:
                    raise ValueError('Control difference before any actually retained factual paid write')
            f.update(first_changed_physical_approach=info)
        else:
            f=dict(ordinal=i+1,id=l['shot']['id'],own=[a[i],b[i]],far=[m['score']['opponent'] for m in (l,r)],
                   exact_arrivals=game.same_offers(l,r),first_changed_control=actual_change(l,r))
        details.append(f)
    transitions=Counter('->'.join(str(int(z)) for z in q['near_paid'])
                        for f in details for q in f['exact_arrivals'])
    phases={name:Counter('->'.join(str(int(z)) for z in q['near_paid']) for f in details for q in f['exact_arrivals']
                     if is_open==(q['before_leg']==q['after_leg']==0))
            for name,is_open in (('opening',True),('later',False))}
    remove=int(np.argmax(np.abs(g)))
    strongest=dict(index=remove+1,id=details[remove]['id'],delta=g[remove],
                   paired_after_removing=game.paired_delta(g[:remove]+g[remove+1:]),
                   medians_excluding=[float(np.median(v[:remove]+v[remove+1:])) for v in (a,b)])
    return dict(delta=g,paired=game.paired_delta(g),strongest_absolute_change=strongest,
                exact_arrival_pay=transitions,exact_by_phase=phases,details=details)


def report():
    p,_,much=checked()
    live=source.verify('live',p)['rows'];original=source.verify('frozen',p)['rows']
    own=[original[0],*(verify_row(_read(tape(i)),i,p,much) for i in range(1,N))]
    r=dict(protocol_sha256=_hash(PLAN),entrance_freeze_sha256=_hash(ENTRANCES),original_control_sha256=_hash(ORIG),
           actual_live_sha256=_hash(LIVE),individual_control_sha256=[_hash(ORIG),*[_hash(tape(i)) for i in range(1,N)]],
           groups={tag:describe(rows) for tag,rows in (('original_frozen',original),('own_entrance_frozen',own),('live',live))},
           carried=compare(original,own),current_point=compare(own,live,with_prefix=True,writes=per_payment(much,live)),
           total=compare(original,live))
    if [a+b for a,b in zip(r['carried']['delta'],r['current_point']['delta'],strict=True)]!=r['total']['delta']:
        raise ValueError('Arithmetic of the paired effects did not close')
    _write(ROOT/'results.json',r)
    print({k:v['own'] for k,v in r['groups'].items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','snapshot','prepare','build','run','report'))
    {'seal':seal,'snapshot':snapshot,'prepare':prepare,'build':build,'run':run,'report':report}[parser.parse_args().stage]()
