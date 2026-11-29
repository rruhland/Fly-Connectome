"""Compare actual TT187 live suffixes to TT194's identical-prefix earned freeze."""
import argparse
from collections import Counter
from pathlib import Path

from . import tt194_within_rally as paired
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt119_short_experience import bank_model

ROOT=Path('artifacts/tt202_later_updates')
PLAN=ROOT/'protocol.json'
REPORT=ROOT/'comparison.json'
WITNESS=ROOT/'exact-native-replay.json.gz'


def seal():
    base=_read(paired.PLAN)
    paths=[paired.PLAN,paired.DATA[1],paired.REPORT[1],paired.source.PLAN]
    for n in (0,12,24,36):
        f=paired.snapshot(n)
        paths.extend((f,paired.weights(f)))
    q=dict(schema='tt202-earliest-unfiltered-depth-three-live-extra-updates-v1',
           files={str(p):_hash(p) for p in paths},cap=base['cap'],cut=paired.AT,
           primary=base['blocks'][0],replication=base['blocks'][1],
           comparison='Same TT187 ordinary active track and TT194 third-score-earned bank frozen thereafter. '
                      'Use all eight assigned eligible points including zero remainders and any ordinary losses. '
                      'Verify original archived commands, native events, fixed opponent draws, public planner notes, '
                      'and actual earned bank at the fork. TT194 regenerated the causal RGB, body, RNG and public '
                      'planner history from release through the same third score. Do not replace or redraw a case.',
           extension='Require at least +8 native own suffix returns overall, at least three games with gains and '
                      'at least two more gains than losses. Otherwise do not run reserved cases. Reissue literal '
                      'tapes for at most the largest gain and loss; no new prospectively controlled game.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=q:raise ValueError('TT202 input evidence or assignment changed')
    if not PLAN.exists():_write(PLAN,q)
    return q


def terminal(r):
    return next((e for e in reversed(r['events']) if e['kind'] in ('point','timeout','let')),r['events'][-1])


def action_difference(a,b):
    x,y=a['actions'],b['actions']
    return next((i for i,(q,w) in enumerate(zip(x,y)) if q!=w),None if len(x)==len(y) else min(len(x),len(y)))


def reached_credit(r,bank,serial,new_entries):
    moves=paired.legal_own(r['events'])
    t=Counter(int(v[2][-1]) for v in new_entries)
    if sum(t.values())!=r['planner'].get('credited_fragments',0) or any(not 1<=k<=len(moves) for k in t):
        raise ValueError('Could not recover all earned updates from the active native bank snapshots')
    kind=bank_model(bank,serial)
    kind.priors.online.extend(v for v in new_entries if v[2][-1]<=paired.AT)
    prefix=kind.priors.digest()
    kind.priors.online.extend(v for v in new_entries if v[2][-1]>paired.AT)
    if kind.priors.digest()!=r['memory']['after']:
        raise ValueError('Reconstructed active receipt did not recover its original bank')
    return prefix,[dict(own=j+1,windows=t[j+1],step=e['step'],time=e['time']) for j,e in enumerate(moves)]


def departure(r,o):
    p=o['near_contact']
    if p is None:return None
    ceiling=next((e['time'] for e in r['events'] if e['kind']=='contact' and e['time']>p['time']),float('inf'))
    return next((e for e in r['events'] if p['time']<=e['time']<ceiling and
                 e['kind']=='separation' and e.get('collider')=='learner_racket'),None)


def paired_receives(frozen,active):
    a=frozen['placements']['delivered'];b=active['placements']['delivered']
    pairs=[];first_changed_reply=None
    for k,(u,v) in enumerate(zip(a,b)):
        if k<paired.AT:continue
        if k!=u['leg'] or k!=v['leg']:raise ValueError('Order of actual native replies changed')
        if not u['near_bounce'] or not v['near_bounce']:
            raise ValueError('An offer without a legal physical delivery entered opportunity statistics')
        matched=all(u[f]==v[f] for f in ('far_contact','near_bounce'))
        if not matched:
            if first_changed_reply is None:
                first_changed_reply=dict(own_receive=k+1,identical_goal=u['target']==v['target'],target=u['target'],
                    frozen=dict(far=u['far_contact'],bounce=u['near_bounce'],returned=u['near_landed']),
                    active=dict(far=v['far_contact'],bounce=v['near_bounce'],returned=v['near_landed']))
            continue
        n=min(s['near_contact']['step'] if s['near_contact'] else len(r['actions'])
              for s,r in ((u,frozen),(v,active)))
        t=u['far_contact']['step']-1
        entry=dict(own_receive=k+1,frozen=u['near_landed'],active=v['near_landed'],
                    incoming_sha256=digest_json([u['far_contact'],u['near_bounce']]),
                    changed_commands=frozen['actions'][t:n]!=active['actions'][t:n],
                    frozen_departure=departure(frozen,u),active_departure=departure(active,v),
                    next_leg_really_answered=dict(frozen=u['near_landed'] and len(a)>k+1,
                                                   active=v['near_landed'] and len(b)>k+1))
        pairs.append(entry)
    return pairs,first_changed_reply


def validate_prefix(spec,active,frozen,live_at_third,credit):
    t=spec['clock']
    stamp=frozen['landmark']
    orig_notes=[e for e in active['searches'] if e['tick']<=t]
    alt_notes=[e for e in frozen['searches'] if e['tick']<=t]
    fit=digest_json(orig_notes)
    if fit!=digest_json(alt_notes) or fit!=stamp['public']['search_receipt']:
        raise ValueError('Archived public optical feasibility/planner history changed in the reconstructed fork')
    if active['shot']!=frozen['shot'] or active['memory']['before']!=stamp['start'] or stamp['earned']!=live_at_third:
        raise ValueError('Changed launch, entrance, or genuinely earned bank at return three')
    if frozen['memory']['after']!=live_at_third or [j['windows'] for j in credit[:paired.AT]]!=stamp['fresh_at_own_returns']:
        raise ValueError('The TT194 control did not freeze the exact same actual bank')
    prior=[e for e in active['events'] if e['step']<=t+1]
    if digest_json(prior)!=spec['events'] or digest_json(active['actions'][:t+1])!=spec['actions']        or active['actions'][:t+1]!=frozen['actions'][:t+1]:
        raise ValueError('Historical native commands or court events changed before intervention')
    binding=stamp['placement_requests']
    if active['placements']['requested'][:len(binding)]!=binding or frozen['placements']['requested'][:len(binding)]!=binding:
        raise ValueError('An already requested opponent stroke was reset or changed')
    return dict(equal_search_note_sha256=fit,matched_searches=len(orig_notes),
                causal_rng_at_fork=stamp['public']['rng'],attained_native_sha256=stamp['attained_integration_sha256'],
                equal_entry_bank=stamp['start'],equal_third_bank=live_at_third)


def get_sources(plan):
    original=paired.history(_read(paired.PLAN),1)
    doc=_read(paired.DATA[1])
    if not doc['complete'] or any('invalid' in r for r in doc['rows']) or len(doc['rows'])!=paired.N:
        raise ValueError('Require all eight TT194 exact physical forks')
    w={n:load_rows(paired.snapshot(n)) for n in {s['source_block'] for s in plan['primary']}}
    for s,r in zip(plan['primary'],doc['rows'],strict=True):
        if r['spec']!=s:raise ValueError('Different preregistered case')
        o=original[s['index']]
        live=[row for row in w[s['source_block']] if row[2][:2]==('live',o['serial']+1)]
        yield s,o,r['retain'],live


def analyze():
    plan=seal()
    comparison=[];transitions=Counter()
    for s,ref,frozen,windows in get_sources(plan):
        active=ref['row'];card=s['card']
        for row in (active,frozen):paired.validate(card,row)
        earned,credit=reached_credit(active,ref['bank'],ref['serial'],windows)
        proof=validate_prefix(s,active,frozen,earned,credit)
        post=next((q for q in credit[paired.AT:] if q['windows']),None)
        tick=action_difference(active,frozen)
        if tick!=frozen['first_vs_factual']:
            raise ValueError('Action divergence disagrees with TT194 native recorder')
        prior=None
        if tick is not None:
            if post is None or tick<post['step']:
                raise ValueError('A control changed before an earned extra lesson could be used')
            before=lambda r:[e for e in r['events'] if e['step']<=tick]
            prior=digest_json(before(active))
            if prior!=digest_json(before(frozen)):
                raise ValueError('Causal divergence is not from common solved physical history')
        elif digest_json(active['events'])!=digest_json(frozen['events']):
            raise ValueError('Exact issued controls should produce identical native history')
        same,replies=paired_receives(frozen,active)
        for p in same:transitions[f"{int(p['frozen'])}_to_{int(p['active'])}"]+=1
        depart=next((p for p in same if p['frozen_departure']!=p['active_departure']),None)
        lost=next((p for p in same if p['frozen'] and not p['active']),None)
        kept=next((p for p in same if not p['frozen'] and p['active']),None)
        t0=frozen['landmark']['time']
        aend=terminal(active);bend=terminal(frozen)
        remain=dict(active=dict(own=active['score']['learner']-paired.AT,
                                opponent=active['score']['opponent']-frozen['landmark']['opponent'],
                                seconds=aend['time']-t0,terminal=aend),
                    frozen=dict(frozen['remainder'],terminal=bend))
        if min(remain['active']['own'],remain['active']['opponent'],remain['active']['seconds'])<0:
            raise ValueError('Negative physical suffix')
        comparison.append(dict(slot=s['index']+1,release=card['id'],proof=proof,exact_actions_until=tick,
              first_different_action_tick=tick,physical_prefix_at_divergence=prior,
              first_extra_positive_credit=post,active_credit_ledger=credit,
              matched_leg_opportunities=same,first_matched_ball_with_changed_departure=depart,
              first_different_native_reply=replies,first_same_arrival_loss=lost,first_same_arrival_rescue=kept,
              delta=remain['active']['own']-remain['frozen']['own'],**remain))
    values=[r['delta'] for r in comparison]
    roll=paired.paired_delta(values)
    arms={k:{j:paired.distribution([r[k][j] for r in comparison]) for j in ('own','opponent','seconds')}
          for k in ('active','frozen')}
    needed=[]
    for sign in (1,-1):
        win=max(comparison,key=lambda r:sign*r['delta'])
        if sign*win['delta']>0:needed.append(win['slot'])
    recommend=roll['sum']>=8 and paired.qualify(values)
    _write(REPORT,dict(protocol=_hash(PLAN),pairs=len(values),ordinary_minus_frozen=roll,
              matched_flight_status=dict(transitions),arms=arms,rows=comparison,
              qualifying_replication=recommend,literal_replays=needed))
    print('Paired',roll,'same exact flights',dict(transitions),'replicate',recommend,
          'literal proof slots',needed,flush=True)


def verify():
    plan=seal();d=_read(REPORT)
    if d['protocol']!=_hash(PLAN):raise ValueError('Different comparison plan')
    rows=[(s,ref,f) for s,ref,f,_ in get_sources(plan) if s['index']+1 in d['literal_replays']]
    out=dict(protocol=_hash(PLAN),comparison=_hash(REPORT),rows=[])
    if WITNESS.exists():
        out=_read(WITNESS)
        if out['protocol']!=_hash(PLAN) or out['comparison']!=_hash(REPORT):
            raise ValueError('Cannot resume changed native witnesses')
    done={(p['slot'],p['arm']) for p in out['rows']}
    ready=_read(paired.PLAN)['ready']
    with paired.enabled(cameras=False),paired.mpc.centered(ready):
        a=paired.mpc.arena(width=64,height=48)
        g=paired.GripClearance(a.model,stock=True)
        try:
            for spec,ref,frozen in rows:
                s=spec['index']+1
                for mark,r in (('active',ref['row']),('frozen',frozen)):
                    if (s,mark) in done:continue
                    c=spec['card']
                    a.sample_clearance(False)
                    a.launch(r['shot'],card=c)
                    a.partner.reset(seed=c['seed'])
                    for t,u in enumerate(r['actions']):
                        if t==spec['clock']+1:
                            if paired.native_fingerprint(a)!=frozen['landmark']['attained_integration_sha256']:
                                raise ValueError('Literal tape failed to reproduce whole fork integration state')
                            paired.guarded(a,g)
                        a.exchange(u,paired.mpc.FAR_COMMAND)
                    cad=a.clearance_result()
                    places=a.point_placements()
                    results=paired.audit(a.events,opening_side=1)
                    if cad['penetration_samples'] or digest_json(a.events)!=digest_json(r['events'])                        or digest_json(places)!=digest_json(r['placements']) or digest_json(results)!=digest_json(r['score']):
                        raise ValueError('Literal tape failed exact post-fork native legality, partner response or CAD')
                    out['rows'].append(dict(slot=s,release=c['id'],arm=mark,events=digest_json(a.events),
                         actual_score=results,clearance=cad))
                    _write(WITNESS,out)
                    print(s,mark,results['learner'],results['opponent'],cad['samples'],flush=True)
        finally:a.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','analyze','verify'))
    stage=p.parse_args().stage
    {'seal':seal,'analyze':analyze,'verify':verify}[stage]()
