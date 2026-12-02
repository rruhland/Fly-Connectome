"""Audit TT356 actual paid fragments, exact receipt transfer and complete points."""
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import tt352_high_report as high_grade, tt356_surprise_insert as t
from .tt49_cumulative_memory import identical, load_rows
from .tt4_transfer_trial import _hash, _read, _write

h, G = t.h, t.G


def first_diff(a, b):
    x, y = (np.asarray(r['actions'], dtype=np.float64) for r in (a, b))
    n = min(len(x), len(y))
    if not n:
        return None if len(x) == len(y) else 0
    bits_equal = np.all(x[:n].view(np.uint64) == y[:n].view(np.uint64), axis=1)
    changed = np.flatnonzero(~bits_equal)
    return int(changed[0]) if len(changed) else n if len(x) != len(y) else None


def receipts(card, row, mode, inactive=None):
    native = row['placements']['delivered']
    seen = {v['leg'] for v in native}
    counts, each, failed = Counter(), [], []
    req = row['placements']['requested']
    for j, v in enumerate(req):
        leg = v['leg']
        later_high = h.enabled(mode, card, leg)
        counts['later_high_invitations'] += later_high
        counts['later_high_legal_delivery'] += later_high and leg in seen
        if leg in seen:
            continue
        end = req[j+1]['time_s'] if j+1 < len(req) else float('inf')
        eligible = any(e['kind'] == 'legal_return' and e['side'] == 1 and v['time_s'] <= e['time'] < end
                       for e in row['events'])
        counts['eligible_far_failures' if eligible else 'unfed_far_requests'] += 1
        failed.append(dict(leg=leg, eligible_feed=eligible, high_invited=later_high,
                           selected_sector=v['selected_sector'], actual_end=row['tt287']['physical_terminal']))
    for v, trace in zip(native, row['tt278'], strict=True):
        leg = v['leg']
        paid, contact = bool(v['near_landed']), v['near_contact']
        answered = paid and leg+1 in seen
        # The observer's plane witness may be censored by an actual earlier hit. Contact z alone cannot label a low path.
        m = trace['tt352']
        high_confirmed = bool(m['proofs'] or m['actual_high_contact'])
        check = high_grade.matched_grading(row,v,m,inactive) if inactive and leg == 1 else None
        independently_high = bool(check and check['inherit'])
        actual_low_touch = contact is not None and contact['ball'][2] < 1.
        censored = (row['tt287']['normal_cap'] or row['tt287']['unresolved']) and v is native[-1] and not paid
        grade = 'paid' if paid else 'censored' if censored else 'touched_fault' if contact else 'untouched'
        for name, flag in [('all', True), ('opening', leg == 0), ('later', leg > 0),
                           ('observed_high', high_confirmed), ('actual_high_contact', m['actual_high_contact']),
                           ('same_input_high',high_confirmed or independently_high),
                           ('actual_low_contact', actual_low_touch)]:
            if flag:
                for subtype, active in [('offered', True), ('paid', paid), ('paid_answered', answered),
                                        ('touched_fault', grade == 'touched_fault'),
                                        ('untouched', grade == 'untouched'), ('censored', grade == 'censored')]:
                    counts[name + '_' + subtype] += active
        incoming = h.arrival(row['events'], v)
        if incoming != m['separation_bounce_contact_sha256']:
            raise ValueError('Indexed native classifier does not attest the same actual offer')
        each.append(dict(leg=leg, paid=paid, answered=answered, grade=grade, arrival_sha256=incoming,
                         strike_control=int(v['far_contact']['step']),
                         native_contact_center=contact['ball'] if contact else None,
                         high_path_observations=len(m['proofs']), actual_high_contact=m['actual_high_contact'],
                         independent_same_target_high=independently_high,
                         actual_low_contact=actual_low_touch, next_far_eligible_failure=any(
                             k['leg'] == leg+1 and k['eligible_feed'] for k in failed)))
    exact_ref = h.old.base.native.audit(row['events'],opening_side=1)
    if exact_ref!=row['score'] or (counts['all_paid'], counts['all_offered']) != (exact_ref['learner'],exact_ref['opponent']):
        raise ValueError('Missing an actual score or native referee disagreement')
    return dict(id=card['id'], own=row['score']['learner'], far=row['score']['opponent'], observations=each,
                counts=dict(counts), absent_feeds=failed, end=row['tt287']['physical_terminal'], cap=row['tt287']['normal_cap'],
                elapsed_native_s=len(row['actions'])*t.DT, cpu_s=row['runtime_cpu_s'], wall_s=row['tt287']['wall_s'])


def exposure(rows):
    counts = Counter()
    for r in rows:
        counts.update(r['counts'])
    scores = [r['own'] for r in rows]
    return dict(n=len(rows), ids=[r['id'] for r in rows], own=scores, far=[r['far'] for r in rows],
                total=[sum(scores), sum(r['far'] for r in rows)], median=float(np.median(scores)),
                five_or_more=sum(s >= 5 for s in scores), maximum=max(scores),
                endings=dict(Counter(r['end'] or 'cap' for r in rows)), native_counts=dict(counts),
                elapsed_native_s=sum(r['elapsed_native_s'] for r in rows), cpu_s=sum(r['cpu_s'] for r in rows),
                wall_s=sum(r['wall_s'] for r in rows), rows=rows)


def matches(r0, r1, a, b):
    if r0['id'] != r1['id']:
        raise ValueError('Cannot pair different releases')
    first = first_diff(a,b)
    old = {(v['leg'], v['arrival_sha256']):v for v in r0['observations']}
    pairs = []
    for v in r1['observations']:
        u = old.get((v['leg'], v['arrival_sha256']))
        if u is None:
            continue
        now = v['strike_control']
        if now != u['strike_control']:
            raise ValueError('Exact identical arrivals cannot precede a different strike clock')
        paid = [x['paid'] for x in (u,v)]
        answered = [x['answered'] for x in (u,v)]
        pairs.append(dict(leg=v['leg'], incoming_sha256=v['arrival_sha256'], prior_signed_controls_equal=(
                first is None or first >= now), paid=paid, paid_answered=answered,
                lost_paid_answered=answered[0] and not answered[1], gained_answered=not paid[0] and answered[1],
                grade=[x['grade'] for x in (u,v)], center=[x['native_contact_center'] for x in (u,v)],
                no_powered_reply_with_far_failure=[x['next_far_eligible_failure'] for x in (u,v)]))
    return dict(id=r0['id'], scores=[r0['own'],r1['own']], same_real_receipts=pairs, first_changed_control=first)


def pair(d0, d1, e0, e1):
    if d0['cards'] != d1['cards']:
        raise ValueError('Assessment did not pair every sealed launch card')
    rows = [matches(x,y,a,b) for x,y,a,b in zip(e0['rows'],e1['rows'],d0['rows'],d1['rows'],strict=True)]
    plus = [r['scores'][1]-r['scores'][0] for r in rows]
    exact = [dict(id=r['id'],**p) for r in rows for p in r['same_real_receipts']]
    signed = [p for p in exact if p['prior_signed_controls_equal']]
    paid_pairs = lambda q: dict(Counter(''.join(str(int(v)) for v in e['paid']) for e in q))
    return dict(score_delta=G.paired_delta(plus), whole_point_deltas=plus,
                total_delta_without_largest_absolute_pair=sum(plus)-max(plus,key=abs),
                exact=len(exact), strict_exact=len(signed), exact_paid_transition=paid_pairs(exact),
                strict_exact_paid_transition=paid_pairs(signed), strong_gain=[p for p in signed if p['gained_answered']],
                strong_loss=[p for p in signed if p['lost_paid_answered']],
                exact_gain=[p for p in exact if p['gained_answered']],
                exact_loss=[p for p in exact if p['lost_paid_answered']], rows=rows)


def endpoint_overlap(path, start, end, new_rows):
    before, after = (load_rows(f) for f in (start,path))
    if len(after) != end['rows'][-1]['memory']['after']['rows']:
        raise ValueError('Stored motor arrays do not match ending bank size')
    n = len(after)-new_rows
    if n < 0 or not all(identical(a,b) for a,b in zip(before[len(before)-n:],after[:n],strict=True)):
        raise ValueError('Unchanged entering paid fragments did not survive exactly as claimed')
    with np.load(G.weights(start)) as f:
        initial = int(f['serial'])
    with np.load(G.weights(path)) as f:
        if int(f['serial']) != initial + len(end['rows']):
            raise ValueError('Practice serial does not represent the actual full scored points')
    return dict(entrance_fragments=len(before), exact_retained=n, genuinely_new=new_rows,
                actual_new_tags=Counter(str(x[2]) for x in after[n:])), initial


def credit(path, doc, cohort, treatment):
    written = sum(r['planner'].get('credited_fragments',0) for r in doc['rows'])
    bank, initial = endpoint_overlap(path,h.SOURCE,doc,written)
    if not treatment:
        return bank
    cursor, previous, tags, classes = t.Local(), _read(h.SOURCE)['rows'][-1]['memory']['after'], Counter(), {}
    for i,(r,c) in enumerate(zip(doc['rows'],cohort['rows'],strict=True),1):
        actual = r['tt356']
        if r['memory']['before'] != previous or actual['starting_local_digest'] != cursor.digest():
            raise ValueError('Continuous learner did not carry attained bank and experience history')
        if len(actual['outcomes']) != len(c['observations'])-r['tt287']['unresolved']:
            raise ValueError('Censored offers are not the same as resolved outcomes')
        for v,o in zip(actual['outcomes'],c['observations']):
            if v['offer_index'] != o['leg'] or v['paid'] != o['paid']:
                raise ValueError('Public memory gated a different outcome than the actual native referee')
            counts=classes.setdefault(v['reason'],Counter()); count=v['original_candidates']; write=v['written']
            expected = list(range(count)) if v['normal_credit'] else [(count-1)//2] if count else []
            tag = ['live',initial+i,v['offer_index']+1] if v['paid'] else None
            if v['tag'] != tag or len(expected)!=write or expected!=v['kept_native_indices'] or (not o['paid'] and write):
                raise ValueError('Unexpected kept fragment IDs or rewarded miss')
            if write:
                tags[str(tuple(tag))]+=write
            for label,b in [('all',True),('observed_high',o['high_path_observations'] or o['actual_high_contact']),
                            ('actual_low_contact',o['actual_low_contact']),('later',o['leg']>0)]:
                if b:
                    counts[label+'_resolved']+=1; counts[label+'_paid']+=v['paid']; counts[label+'_paid_answered']+=o['answered']
                    counts[label+'_available']+=count; counts[label+'_written']+=write
            cursor.append(v)
        if cursor.digest() != actual['ending_local_digest']:
            raise ValueError('Recorded local experience would require a future outcome')
        previous=r['memory']['after']
    if tags != bank['actual_new_tags']:
        raise ValueError('Native checkpoint motor rows with new reward tags were omitted or were never genuinely earned')
    return dict(**bank, classes={k:dict(v) for k,v in classes.items()}, terminal_public_history=cursor.digest())


def complete(path, cards, bank_path, switched=False, mode=None):
    d=h.finished(path,len(cards))
    enter = h.SOURCE if switched else bank_path
    desired = _read(enter)['rows'][-1]['memory']['after']
    if d['cards']!=cards or d['carry_sha256']!=_hash(enter):
        raise ValueError('Policy entrance or release does not match fixed intention')
    if mode:
        later=_read(bank_path)['rows'][-1]['memory']['after']
        for r in d['rows']:
            if (r['memory']!={'before':desired,'after':desired} or r['tt352']['mode']!=mode
                or r['tt352']['effective_later_digest']!=later or r['planner'].get('credited_fragments',0)):
                raise ValueError('Assessment used an altered frozen policy or wrong actual opponent law')
    return d


def report(practice_only=False):
    p=t.seal(); comparator=h.tape('live')
    paths={}; data={}; stats={}
    def use(label,path,cards,bank,mode, switch=False, frozen=False):
        d=complete(path,cards,bank,switch,mode if frozen else None)
        phase=label.split('_')[0]
        plan=t.ROOT/'practice-plan.json' if path==t.LIVE else h.path_for(phase)
        if d['plan_sha256']!=_hash(plan) or d['mode']!=('frozen' if frozen else 'live') or d['cap']!=_read(plan)['cap']:
            raise ValueError('Course tape was produced from a different assignment or score limit')
        paths[label]=path; data[label]=d
        stats[label]=exposure([receipts(c,r,mode,_read(high_grade.reference(c['id'])) if mode=='matched' else None)
                               for c,r in zip(cards,d['rows'],strict=True)])
    def compare(a,b):
        return pair(data[a],data[b],stats[a],stats[b])
    cards=p['practice']['practice']
    for label,path in [('practice_fifo',comparator),('practice_retained',t.LIVE)]:
        use(label,path,cards,h.SOURCE,'mixed')
        stats[label]['credit']=credit(path,data[label],stats[label],path==t.LIVE)
    practice=compare('practice_fifo','practice_retained')
    first=practice['rows'][0]['first_changed_control']
    practice['shared_first_point_entrance_verified']=G.matched_fork(0,data['practice_fifo']['rows'][0],
                                                                   data['practice_retained']['rows'][0])
    practice['first_command_change_after_at_least_one_resolved_own_award']=bool(first is not None and any(
        v['side']==1 and v['landing']<=first*t.DT+1e-8 for v in data['practice_retained']['rows'][0]['score']['shots']))
    out=dict(protocol_sha256=_hash(t.PLAN), practice_pair=practice, cohorts=stats)
    if not practice_only:
        comparisons={}
        for phase,deck in p['assessments'].items():
            cards=deck['assessment']; mode='matched' if phase=='later' else 'ordinary'
            use(phase+'_entry',h.tape(phase+'-entry'),cards,h.SOURCE,mode,frozen=True)
            use(phase+'_fifo',h.tape(phase+'-carried'),cards,comparator,mode,phase=='later',True)
            use(phase+'_retained',t.ROOT/(phase+'-retained.json.gz'),cards,t.LIVE,mode,phase=='later',True)
            comparisons[phase+'_relative_fifo']=compare(phase+'_fifo',phase+'_retained')
            comparisons[phase+'_relative_entry']=compare(phase+'_entry',phase+'_retained')
        x=comparisons['ordinary_relative_fifo']; y=comparisons['later_relative_fifo']; agg=stats['ordinary_retained']
        gate=dict(ordinary_relative_total_at_least_three=x['score_delta']['sum']>=3,
                  ordinary_at_least_three_paired_wins=x['score_delta']['better']>=3,
                  ordinary_median_retained=agg['median']>=max(stats[k]['median'] for k in ('ordinary_fifo','ordinary_entry')),
                  exact_prior_unreturned_now_paid_and_answered=bool(x['exact_gain'] or y['exact_gain']),
                  no_exact_paid_and_answered_lost=not(x['exact_loss'] or y['exact_loss']))
        out.update(comparisons=comparisons,promotion_gate=dict(criteria=gate,passed=all(gate.values())))
    out['inputs']={k:dict(path=str(path),tape_sha256=_hash(path),checkpoint_sha256=_hash(G.weights(path)))
                   for k,path in paths.items()}
    if not practice_only:
        proofs=[high_grade.reference(c['id']) for c in p['assessments']['later']['assessment']]
        out['matched_inactive_proofs_sha256']={str(f):_hash(f) for f in proofs}
    _write(t.ROOT/('practice-results.json' if practice_only else 'results.json'),out)
    for k,d in stats.items():
        print(k,d['own'],d['far'],d['median'],d['endings'])
    if not practice_only:
        print(out['promotion_gate'])
    return out


def confirm():
    """Open the distinct full ordinary panel only at the originally sealed advancement gate."""
    p=t.seal(); settled=_read(t.ROOT/'results.json')
    if settled['protocol_sha256']!=_hash(t.PLAN) or not settled['promotion_gate']['passed']:
        raise ValueError('The predetermined retention requirement did not justify opening the new games')
    deck=dict(**p['fresh_unopened'],protocol_sha256=_hash(t.PLAN)); plan=t.ROOT/'fresh-plan.json'
    if plan.exists() and _read(plan)!=deck:
        raise ValueError('New held games were altered')
    if not plan.exists():
        _write(plan,deck)
    def shots(path):
        if path!=G.FEEDS:
            raise ValueError('Different reference release recordings')
        return {int(i):v for i,v in deck['shots'].items()}
    scores={}; tapes={}; refs={}
    cards=deck['assessment']
    with (patch.object(G,'checked',lambda:deck),patch.object(G,'CAP',deck['cap']),patch.object(G,'FORKS',()),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.active,'Trace',h.HighTrace),
          h.old.base.native.driver.enabled()):
        for label,source in [('entrance',h.SOURCE),('fifo',h.tape('live')),('retained',t.LIVE)]:
            dest=t.ROOT/(f'fresh-{label}.json.gz')
            G.evaluate(role=f'tt356-fresh-{label}',plan=plan,path=dest,source=source,draw_count=len(cards))
            d=complete(dest,cards,source)
            digest=_read(source)['rows'][-1]['memory']['after']
            if any(r['memory']!={'before':digest,'after':digest} or r['planner'].get('credited_fragments',0) for r in d['rows']):
                raise ValueError('New test altered frozen policy')
            tapes[label]=d
            refs[label]=dict(path=str(dest),tape_sha256=_hash(dest),checkpoint_sha256=_hash(G.weights(dest)))
            scores[label]=exposure([receipts(c,r,'ordinary') for c,r in zip(cards,d['rows'],strict=True)])
    comparisons={label:pair(tapes[label],tapes['retained'],scores[label],scores['retained']) for label in ('entrance','fifo')}
    _write(t.ROOT/'fresh-results.json',dict(program_sha256=_hash(t.PLAN),deck_sha256=_hash(plan),sources=refs,
                                          cohorts=scores,comparison=comparisons))


if __name__=='__main__':
    from argparse import ArgumentParser
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--practice-only',action='store_true')
    cli.add_argument('--confirm',action='store_true')
    args=cli.parse_args()
    confirm() if args.confirm else report(args.practice_only)
