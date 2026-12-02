"""Audit actual TT326 deliveries, conserved reward receipts and frozen held transfer."""
from ast import literal_eval
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from sys import argv

import numpy as np

from . import tt326_supported_left_course as t
from . import tt326_verify_native as exact_native
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = t.ROOT
PLAN = ROOT/'analysis-plan.json'
ARCH = t.old.reference.ordinary.ROOT/'coverage'/'before.json.gz'
ROLES = ('entry', 'whole', 'trained')
WINGS = ('right', 'left')


def position(p):
    if p is None:
        return None
    x, _, z = p
    return ('left' if x<-.25 else 'right' if x>.25 else 'middle') + ('_low' if z<1 else '_not_low')


def summarized(r, c, stage, archived_primary=None):
    pos = r['placements']
    offers = {o['leg']:o for o in pos['delivered']}
    req = {q['leg']:q for q in pos['requested']}
    notes = {a['leg']:a for a in r['tt278']}
    if offers.keys()!=notes.keys() or any(j not in req for j in offers):
        raise ValueError('Physical delivery and request ledger differ')
    events = r['events']
    final = next((q for q in reversed(events) if q['kind'] in ('point','let','timeout')), None)
    raw = t.audit(events, opening_side=1)
    if raw!=r['score'] or raw['opponent']!=len(offers):
        raise ValueError('Native scores differ from the exact archived tape')
    paid = {j for j,o in offers.items() if o['near_landed']}
    if len(paid)!=raw['learner']:
        raise ValueError('Native owned award does not correspond to a delivered ball')
    no_offer=[]; receipts=[]
    for i,(j,q) in enumerate(req.items()):
        stop=pos['requested'][i+1]['time_s'] if i+1<len(req) else float('inf')
        feed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<stop for e in events)
        mode=t.old.mode(c,j) if stage=='live' or (stage=='mixed' and j) else ('opening' if not j else 'ordinary')
        if j not in offers:
            no_offer.append(dict(leg=j, mode=mode, eligible=feed, terminal=(final or {}).get('reason')))
            continue
        if not feed:
            raise ValueError('Delivered reply with no eligible legal feed')
        o=offers[j]; n=notes[j]; a=n.get('tt324'); h=o['near_contact']
        contact=h['ball'] if h else None
        selected=n['selection'] or {}
        part=selected.get('stratum','unknown')
        menu_choice=q.get('selected_index')
        left=t.actual_left(n) if a else None
        full=witness_sides(a,n)
        partial=bool(a and a['contact_censors_remaining_depth'])
        xyz=primary_position(a,n,contact,archived_primary,j)
        win=j in paid and j+1 not in offers and (final or {}).get('winner')==1
        next_time=offers[j+1]['far_contact']['time'] if j+1 in offers else (final or events[-1])['time']
        search_stop=h['time'] if h else next_time
        searches=([{k:s[k] for k in ('tick','contact_trials','legal_trials','chosen','robust','best_separation_m') if k in s}
                   for s in r['searches'] if o['far_contact']['time']<=s['tick']/60<=search_stop] if not j else None)
        receipts.append(dict(leg=j,mode=mode,selected=part,rank=menu_choice,known_primary=xyz,
                             primary_band=position(xyz),actual_left_footprint=left,
                             strict_contact=t.old.strict(contact),covered_full_depth=full,
                             archived_complete_depth_measurement_available=(a is not None or n.get('tt314_observed_full_depth') is not None),
                             early_touch_temporal_censor=partial,contact=contact,paid=j in paid,
                             paid_and_answered=j in paid and j+1 in offers,
                             paid_winner_without_answer=win,following_own_paid=j+1 in paid,
                             arrival=t.arrival(events,o), native_bounce=o['near_bounce']['location'],
                             opening_candidate_diagnostics=searches))
    actual_s=events[-1]['time'] if events else 0
    return dict(id=c['id'], own=raw['learner'], far=raw['opponent'], cpu_s=r['runtime_cpu_s'], actual_s=actual_s,
                wall_s=r['tt287']['wall_s'], controls=len(r['actions']),
                writes=r['planner'].get('credited_fragments',0), missing=no_offer,
                final=final, receipts=receipts, no_request=not req,
                unmatched_far_feed=[e for e in events if e['kind']=='legal_return' and e['side']==1
                    and not any(q['time_s']<=e['time']<(pos['requested'][i+1]['time_s'] if i+1<len(req) else float('inf'))
                                for i,q in enumerate(req.values()))])


def witness_sides(a,n):
    if a is not None:
        return list(a['strict_full_low'])
    legacy=n.get('tt314_observed_full_depth')
    if not legacy or not legacy['low']:
        return []
    return [side for side,(lo,hi) in t.old.X.items() if lo<=legacy['x'][0]<=legacy['x'][1]<=hi]


def primary_position(a,n,contact,archived_primary,j):
    if a is not None:
        return a['primary']
    if archived_primary is not None:
        return archived_primary.get(j)
    w=n.get('exact_new_cell') or n.get('physical_new_cell')
    if w:
        return w['state'][1:4]
    if contact is not None:
        return contact
    if n.get('all_independent_cells'):
        w=min(n['all_independent_cells'],key=lambda u:(u['state'][0],u['cell'],u['program']))
        return w['state'][1:4]
    return None


def load(path, cards, shots, stage, archive=None, frozen=None, native=None):
    d=_read(path)
    if d['cards']!=cards or len(d['rows'])!=len(cards):
        raise ValueError('Analysis needs the complete unchanged assigned roster')
    if frozen is not None:
        state=_read(frozen)['rows'][-1]['memory']['after']
        if d['carry_sha256']!=_hash(frozen) or any(r['memory']['before']!=state or r['memory']['after']!=state for r in d['rows']):
            raise ValueError('Assessment is not frozen at the nominated ancestry')
        if d['checkpoint_sha256']!=_hash(t.g.weights(path)):
            raise ValueError('Assessment checkpoint content changed')
    prev=None; records=[]
    for c,r in zip(cards,d['rows'],strict=True):
        if r['shot']!=shots[str(c['id'])] or r['opponent_seed']!=c['seed']:
            raise ValueError('Changed launch measurement or opponent draw')
        if prev and prev!=r['memory']['before']:
            raise ValueError('Game broke the carried chronology')
        prev=r['memory']['after']
        if native is not None:
            w=native[c['id']]
            if digest_json(r['events'])!=w['events_sha256'] or digest_json(r['placements'])!=w['placements_sha256'] or r['score']!=w['score']:
                raise ValueError('Inspected shadow trajectory differs from actual control')
            r=dict(r,tt278=w['trace'])
        records.append(summarized(r,c,stage,archive[c['id']] if archive else None))
    return records


def labels(q):
    return {k for k in [q['strict_contact'],*q['covered_full_depth']] if k}


def outcome(q):
    return 'paid' if q['paid'] else 'touch_fault' if q['contact'] is not None else 'no_touch'


def phase_summary(records):
    scores=np.asarray([r['own'] for r in records]); c=Counter(); m=Counter(); primary=Counter(); low=Counter()
    paid_widths=defaultdict(set); opportunities=defaultdict(set); transition=Counter(); sections=Counter()
    for r in records:
        c['opening_request_absent']+=r['no_request']
        c['unassigned_eligible_feeds']+=len(r['unmatched_far_feed'])
        c['final_'+(r['final'] or {}).get('kind','unknown')]+=1
        for q in r['missing']:
            c['eligible_far_delivery_fault' if q['eligible'] else 'request_without_legal_feed']+=1
            if q['leg']:
                m[(q['mode'],'eligible_far_delivery_fault' if q['eligible'] else 'no_legal_feed')]+=1
        former=None
        for q in r['receipts']:
            later=q['leg']>0
            grade=outcome(q); band=q['primary_band'] or 'unknown'
            primary[(band,grade)]+=1
            for j in labels(q):
                low[(j,grade)]+=1
            c['depth_censored_by_actual_touch']+=q['early_touch_temporal_censor']
            c['physical_primary_unknown']+=q['known_primary'] is None
            if not later:
                c['real_opening']+=1
                c['opening_paid']+=q['paid']
                c['opening_paid_and_powered_reply']+=q['paid_and_answered']
                c['opening_paid_won_without_answer']+=q['paid_winner_without_answer']
                c['opening_native_low_contact_paid']+=q['paid'] and q['contact'] is not None and q['contact'][2]<1
                c['opening_native_low_paid_and_answered']+=q['paid_and_answered'] and q['contact'] is not None and q['contact'][2]<1
            else:
                m[(q['mode'],'legal_delivery')]+=1
                m[(q['mode'],q['selected'])]+=1
                m[(q['mode'],'specialized_slot_selected')]+=q['selected'].startswith(('tt326-supported-left-','tt324-low-right'))
                m[(q['mode'], 'actual_left_footprint')]+=q['actual_left_footprint'] is not None
                m[(q['mode'], 'actual_strict_low_right')]+='right' in labels(q)
                if q['actual_left_footprint'] is not None:
                    opportunities['left'].add(r['id'])
                    sections[('left_later',grade)]+=1
                    if q['paid']:paid_widths['left'].add(r['id'])
                if 'right' in labels(q):
                    opportunities['right'].add(r['id'])
                    sections[('right_later',grade)]+=1
                    if q['paid']:paid_widths['right'].add(r['id'])
                if former and former['paid'] and former['leg']==q['leg']-1:
                    def type_of(x):
                        if x['actual_left_footprint'] is not None:return 'supported_left'
                        if 'right' in labels(x):return 'strict_low_right'
                        return x['primary_band'] or 'unresolved'
                    transition[(type_of(former),type_of(q),grade)]+=1
            former=q
    encode=lambda d:[[*k,v] for k,v in sorted(d.items()) if v]
    return dict(n=len(records),own=int(scores.sum()),far=sum(r['far'] for r in records),median=float(np.median(scores)),
                own_five=int(sum(scores>=5)), own_ten=int(sum(scores>=10)), max=int(max(scores)),
                simulated_s=sum(r['actual_s'] for r in records), simulation_wall_s=sum(r['wall_s'] for r in records),
                cpu_s=sum(r['cpu_s'] for r in records),
                controls=sum(r['controls'] for r in records), counters=dict(c), request_delivery=encode(m),
                primary_spatial=encode(primary), strict_low=encode(low), later_transitions_after_paid=encode(transition),
                exposed={s:dict(starts=sorted(opportunities[s]), paid_starts=sorted(paid_widths[s]),
                                offers=sum(v for (k,_),v in sections.items() if k==s+'_later'),
                                paid=sections[(s+'_later','paid')]) for s in WINGS}, records=records)


def comparison(a,b,wing=None):
    diff=[]; rows=[]; first=Counter(); exact=Counter(); rescue=[]; missed=[]
    held_count=Counter(); continuing=[]; continued_second=[]
    for u,v in zip(a,b,strict=True):
        if u['id']!=v['id']:raise ValueError('Not paired on assigned measured starts')
        delta=v['own']-u['own'];diff.append(delta)
        subsequent=[]
        receive={q['arrival']:q for q in u['receipts']}
        for q in v['receipts']:
            p=receive.get(q['arrival'])
            if not p:continue
            opened=not p['leg'] and not q['leg']
            k=(outcome(p),outcome(q))
            (first if opened else exact)[k]+=1
            pair=dict(legs=[p['leg'],q['leg']],arrival=q['arrival'],from_=p,to=q)
            if opened and p['paid'] and q['paid']:
                continuing.append((v['id'],delta))
                if p['paid_and_answered'] and q['paid_and_answered']:
                    continued_second.append([v['id'],p['following_own_paid'],q['following_own_paid']])
            if opened and wing:
                hit=lambda x: x['paid_and_answered'] and x['contact'] is not None and x['contact'][2]<1 and ((x['contact'][0]>.24) if wing=='right' else (x['contact'][0]<-.24))
                held_count['control_true_low_answered']+=hit(p)
                held_count['new_true_low_answered']+=hit(q)
                if not p['paid'] and hit(q):rescue.append(v['id'])
                if p['paid'] and not q['paid']:missed.append(v['id'])
            subsequent.append(pair)
        rows.append(dict(id=v['id'],previous=u['own'],new=v['own'],delta=delta,exact=subsequent))
    i=max(range(len(diff)),key=lambda h:abs(diff[h]))
    return dict(rows=rows,paired=t.g.paired_delta(diff),
                without_largest_absolute_delta=dict(id=rows[i]['id'],delta=diff[i],
                                                     paired=t.g.paired_delta(diff[:i]+diff[i+1:]) if len(diff)>1 else None),
                common_exact_opening=sum(first.values()),first=[[*k,v] for k,v in sorted(first.items())],
                common_exact_later=sum(exact.values()),later=[[*k,v] for k,v in sorted(exact.items())],
                after_both_paid_exact_opening=dict(starts=continuing,
                    paired=t.g.paired_delta([v for _,v in continuing]) if continuing else None,
                    second_own_payment_among_both_answered=continued_second),
                true_low_answered_count=dict(held_count), rescue=rescue, lost_exact_paid=missed)


def turnover(records):
    source=t.g.weights(t.old.SOURCE); new=t.g.weights(ROOT/'live.json.gz')
    with np.load(source) as aa,np.load(new) as bb:
        n=len(aa['tags']); old_serial=int(aa['serial']); inserts=sum(r['writes'] for r in records)
        kept=n-min(n,inserts)
        if len(bb['tags'])!=n or int(bb['serial'])!=old_serial+len(records):
            raise ValueError('Real training endpoint not exact physical point count')
        if kept and not all(np.array_equal(aa[k][-kept:],bb[k][:kept]) for k in ('tags','states','goals')):
            raise ValueError('Original ancestry has not followed the exact rolling FIFO')
        earned=[x for x in map(literal_eval,bb['tags']) if x[0]=='live' and x[1]>old_serial]
        if len(earned)!=n-kept:raise ValueError('Actual reward receipts and retained rows disagree')
    per=defaultdict(Counter)
    for x in earned:
        r=records[x[1]-old_serial-1]
        receipts=[q for q in r['receipts'] if q['paid']]
        if not 1<=x[2]<=len(receipts): raise ValueError('Retained label lacks a local accrued reward')
        q=receipts[x[2]-1]; b=per[r['id']]
        b['opening' if q['leg']==0 else 'later']+=1
        b['later_supported_left']+=q['leg']>0 and q['actual_left_footprint'] is not None
        b['later_strict_low_right']+=q['leg']>0 and 'right' in labels(q)
        b['later_strict_low_left']+=q['leg']>0 and 'left' in labels(q)
        b['later_strict_low_middle']+=q['leg']>0 and 'middle' in labels(q)
    if kept and any(sum(per[r['id']][k] for k in ('opening','later'))!=r['writes'] for r in records):
        raise ValueError('Per-point actual retained tags differ from writes')
    return dict(start_serial=old_serial,actual_inserts=inserts,entrance_retained=kept,
                retained_fragments=dict(sum(per.values(),Counter())),per_start={i:dict(v) for i,v in per.items()},
                biggest_point=max(records,key=lambda r:r['writes'])['id'],bank_sha256=_hash(new))


def promotion(live, exams, paired):
    dose={s:(q['offers']>=4 and len(q['starts'])>=3 and q['paid']>=2) for s,q in live['exposed'].items()}
    ordinary=all(exams['ordinary']['trained']['median']>=exams['ordinary'][k]['median'] for k in ('entry','whole'))
    wings={}
    for s in WINGS:
        entry=paired[s]['entry']; whole=paired[s]['whole']
        wings[s]=bool(not entry['lost_exact_paid'] and whole['rescue'] and all(
             d['true_low_answered_count'].get('new_true_low_answered',0)>=d['true_low_answered_count'].get('control_true_low_answered',0)
             for d in (entry,whole)))
    return dict(adequate_realized_dose=dose, protected_ordinary_median=ordinary, both_held_wings=wings,
                open_mixed=ordinary and all(dose.values()) and all(wings.values()))


def allocation(p):
    categories=dict(practice=dict(assessment=p['practice'],shots=p['shots']),
                    fresh_commission=dict(assessment=p['fresh'],shots=p['fresh_shots']), **p['assessment'])
    make=lambda k,x:f'{k}:{x}'
    def ledger(q):
        ids={c['id'] for c in q['assessment']}
        return (ids,
                {digest_json({k:v for k,v in q['shots'][str(i)].items() if k!='id'}) for i in ids},
                {make(k,c[k]) for c in q['assessment'] for k in ('seed','reply_seed')})
    return {'__'.join([a,b]):dict(shared_raw_ids=sorted(k[0]&w[0]),shared_measurement=len(k[1]&w[1]),
                                   shared_seed_fields=len(k[2]&w[2]))
            for a,b in combinations(categories,2) for k,w in ((ledger(categories[a]),ledger(categories[b])),)}


def continuation_witness(paths):
    """Post-hoc inspect 6397 as a diagnostic, not an assessment selection."""
    table={}; bank_rows={}
    for role,path in paths.items():
        r=next(r for r in _read(Path(path))['rows'] if r['shot']['id']==6397)
        o=r['placements']['delivered']; hittime=o[0]['near_contact']['time']; events=r['events']
        own_out=next(e for e in events if e['kind']=='separation' and e.get('collider')=='learner_racket' and e['time']>=hittime)
        paid_event=next(e for e in events if e['kind']=='legal_return' and e['side']==1 and e['time']>own_out['time'])
        detail=[]
        for b,n in zip(o,r['tt278'],strict=True):
            h=b['near_contact']
            if not h or not b['near_landed']:continue
            preceding=[q for q in r['searches'] if b['far_contact']['time']<=q['tick']/60.<=h['time'] and q.get('chosen')]
            detail.append(dict(leg=b['leg'],ball_contact=h['ball'],
                               contact_delay_s=h['time']-b['far_contact']['time'],
                               last_logged_prior=preceding[-1]['chosen'] if preceding else None,
                               last_logged_robust=preceding[-1].get('robust') if preceding else None,
                               actual_outgoing=next((e['velocity'] for e in events if e['kind']=='separation' and
                                    e.get('collider')=='learner_racket' and h['time']<=e['time']<=h['time']+.06),None),
                               physical_primary=(n.get('tt324') or {}).get('primary')))
        table[role]=dict(tape_sha256=_hash(Path(path)),score=[r['score']['learner'],r['score']['opponent']],
                         cpu_s=r['runtime_cpu_s'],simulated_s=events[-1]['time'],
                         first_arrival=t.arrival(events,o[0]), next_arrival=t.arrival(events,o[1]),
                         first_paddle=hittime,first_legal_departure=own_out,its_first_legal_bounce=paid_event,
                         next_far_contact=o[1]['far_contact'],all_paid_receipts=detail)
        bank_rows[role]=r['actions']
    pairs={k:next((i for i,(u,v) in enumerate(zip(bank_rows[k],bank_rows['trained'])) if u!=v),None)
           for k in ('entry','whole')}
    return dict(id=6397,first_control_divergence_tick=pairs,roles=table,
                interpretation='A common physical opening, but own legal departure, resulting body history and second '+                               'far reply differ. More downstream paid movement itself is real. Prior-source and delay '+                               'summaries do not attribute the extra returns to the inherited vs acquired row families. '+                               'No first paid event attribution is needed to count complete point performance.')


def report(only_practice=False):
    p=t.checked(); q=t.old.checked(); live_path=ROOT/'live.json.gz'
    cut=_read(t.GATE)
    if cut['tape']!=_hash(live_path) or cut['npy']!=_hash(t.g.weights(live_path)) or cut['complete_n']!=12:
        raise ValueError('Not the complete continuous training checkpoint')
    native={}
    if exact_native.OUT.exists() and _read(exact_native.OUT)['complete']:
        nv=_read(exact_native.OUT)
        for k,d in nv['roles'].items():
            if d['sha256']!=_hash(Path(d['path'])):raise ValueError('Physical control tape provenance changed')
            native[k]={g['id']:g for g in d['games']}
    elif not only_practice:
        raise ValueError('Finish the exact ordinary physical control audit')
    stock=load(t.old.BASE,p['practice'],p['shots'],'standard',native=native.get('standard'))
    treatment=load(live_path,p['practice'],p['shots'],'live')
    control=phase_summary(stock); actual=phase_summary(treatment)
    anchors=_read(ARCH)
    if anchors['source_sha256']!=_hash(Path(q['baselines']['ordinary']['entry'])):
        raise ValueError('Ordinary primary position used a different original native tape')
    original={r['id']:{q['leg']:q.get('xyz') for q in r['requests'] if q['delivery']} for r in anchors['games']}
    result=dict(protocol=_hash(t.PLAN),analysis=_hash(PLAN),report_source=_hash(Path(__file__)),
                archived_allocation_overlap=allocation(p),
                commencement={k:_read(f)['result'] for k,f in (('development',t.CAL),('fresh',t.TEST))},
                course=dict(standard=control,curriculum=actual,paired=comparison(stock,treatment),
                            actual_fifo=turnover(treatment),
                            archived_control_fifo=_read(t.old.reference.ROOT/'results.json')['actual_fifo']))
    pfile=ROOT/'practice-results.json'
    _write(pfile,result)
    if only_practice:
        print('TT326 practice',actual['own'],actual['median'],actual['exposed'],actual['counters'],result['course']['actual_fifo']['retained_fragments'])
        return
    exams={}; paired={}
    for s in ('right','left','ordinary'):
        rs=p['assessment'][s]; cards=rs['assessment']; shots=rs['shots']
        paths={**q['baselines'][s], 'trained':ROOT/(s+'-trained.json.gz')}; docs={}
        for b,f in paths.items():
            source={'entry':t.old.SOURCE,'whole':t.old.BASE,'trained':live_path}[b]
            docs[b]=load(Path(f),cards,shots,s,archive=original if s=='ordinary' and b=='entry' else None,frozen=source,
                         native=native.get('ordinary_whole') if s=='ordinary' and b=='whole' else None)
        exams[s]={b:phase_summary(d) for b,d in docs.items()}
        paired[s]={b:comparison(docs[b],docs['trained'],s if s in WINGS else None) for b in ('entry','whole')}
        if s in WINGS and any(d['common_exact_opening']!=len(cards) for d in paired[s].values()):
            raise ValueError('The original physically matched wing opening schedule did not reproduce')
    pick=promotion(actual,exams,paired)
    inspect=continuation_witness({**q['baselines']['right'],'trained':ROOT/'right-trained.json.gz'})
    _write(ROOT/'results.json',dict(**result,exams=exams,paired=paired,diagnostic_6397=inspect,
                                  qualifications=pick,open_mixed=pick['open_mixed']))
    print('TT326 decision',pick)
    for s,o in exams.items():
        for k,a in o.items(): print(s,k,a['own'],a['median'],a['counters'])


if __name__=='__main__':
    report('--practice' in argv)
