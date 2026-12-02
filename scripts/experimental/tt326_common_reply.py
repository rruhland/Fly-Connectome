"""Compare frozen banks after an identical real paid opening and measured next reply."""
from argparse import ArgumentParser
from collections import deque
from copy import copy
from pathlib import Path
from unittest.mock import patch

from . import tt326_supported_left_course as t
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash, _read, _write

ROOT=t.ROOT/'common-reply'
PLAN=ROOT/'protocol.json'
BANKS={'entry':t.old.SOURCE,'mixed':t.ROOT/'live.json.gz'}
CAP=4


def reference():
    return Path(t.old.checked()['baselines']['ordinary']['entry'])


def receipts(r):
    return {o['leg']:o for o in r['placements']['delivered']}


def seal():
    p=t.checked(); arch=reference(); ref=_read(arch); ordinary=p['assessment']['ordinary']
    if ref['cards']!=ordinary['assessment']:raise ValueError('Different existing ordinary assigned positions')
    options=[]
    for c,r in zip(ref['cards'],ref['rows'],strict=True):
        a=receipts(r); qualifies=bool(0 in a and a[0]['near_landed'] and 1 in a)
        options.append(dict(id=c['id'],physical_second_possible=qualifies))
    ids=[d['id'] for d in options if d['physical_second_possible']][:4]
    if len(ids)!=4:raise ValueError('Need four original eligible fixed prefix games')
    cards=[c for c in ref['cards'] if c['id'] in ids]
    paths=(t.PLAN,arch,t.GATE,Path(__file__),
           *BANKS.values(),*(t.g.weights(x) for x in BANKS.values()))
    d=dict(parent=_hash(t.PLAN),source='unchanged TT307 ordinary entry before the first legal score',
           comparison='Control keeps entry, treatment replaces only the frozen motor bank after the first official own score. '
               'Leave all physical/public present-state and planner state live. Measure the very next identical actual receipt.',
           cap=CAP,assessment=cards,shots={str(i):ordinary['shots'][str(i)] for i in ids},closed_diagnostics=True,
           all_archived_invitations=options,eligibility='Fixed ordinary-assessment order. Archived entry opening was '
               'actually paid and elicited a second legal powered far reply. The new scheduled replays retain every '
               'processed point including no eligible feed, a far fault, mismatched next flight or a near miss. '
               'Stop at the genuine second near resolve (four total legal returns or a natural miss), not a full-point score.',
           pins={str(x):_hash(x) for x in paths})
    ROOT.mkdir(parents=True,exist_ok=True)
    audit_note=ROOT/'unscored-initial-trigger'/'reason.json'
    if audit_note.exists():
        old=ROOT/'unscored-initial-trigger'/'protocol.json'
        initial=_read(old)
        if initial['assessment']!=d['assessment'] or initial['shots']!=d['shots']:
            raise ValueError('Clock correction changed a sealed invitation')
        d['rejected_initial_trigger']={'archived_reason':_hash(audit_note),'archived_original':_hash(old),
                                      'count_official':True,'scope':'Original measured launcher events never count as an arm award.'}
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Cannot adapt the fixed common reply cases')
    if not PLAN.exists():_write(PLAN,d)
    print('TT326 shared replies',ids,flush=True)
    return d


def run(role):
    p=seal(); bank=BANKS[role]; proof=_read(bank)['rows'][-1]['memory']['after']
    rows=load_rows(bank); orig=t.g.MP.play
    def game(*a,**kw):
        arena,c,model=(a[i] for i in (0,7,10));decide=model.step;exchange=arena.exchange
        alt=copy(model.priors)
        alt.online=deque(rows,maxlen=len(rows))
        if hasattr(alt,'stamp'):alt.stamp=None
        if alt.digest()!=proof:raise ValueError('Alternate exact paid archive is not loaded')
        tick=0; armoff=None
        def controller(*a,**kw):
            if armoff is None or role=='entry':
                return decide(*a,**kw)
            with patch.object(model,'priors',alt):
                return decide(*a,**kw)
        def trajectory(*a,**kw):
            nonlocal tick,armoff
            q=exchange(*a,**kw);tick+=1
            if armoff is None:
                for e in q[-1]['events']:
                    if (e['kind']=='legal_return' and e['side']==1 and
                             t.audit(arena.events,opening_side=1)['learner']==1):
                        armoff=tick
                        break
            return q
        with patch.object(model,'step',controller),patch.object(arena,'exchange',trajectory):
            r=orig(*a,**kw)
        if alt.digest()!=proof:raise ValueError('A frozen alternate motor archive changed')
        r['tt326_common']=dict(bank=proof,switch_tick=armoff,role=role,assigned_start=c['id'])
        return r
    def shotfile(f):
        if Path(f)!=t.g.FEEDS:raise ValueError('Changed shot source')
        return {int(k):v for k,v in p['shots'].items()}
    path=ROOT/(role+'.json.gz')
    with (patch.object(t.OP,'portfolio',t.old.ORDINARY),t.old.driver.enabled(),
          patch.object(t.g,'checked',lambda:p),patch.object(t.g,'CAP',CAP),
          patch.object(t.g.MP,'measured_launches',shotfile),patch.object(t.g.MP,'play',game),
          patch.object(t.g.active,'Trace',t.old.Trace)):
        t.g.evaluate(role='tt326-common-reply-'+role,plan=PLAN,path=path,source=BANKS['entry'],draw_count=len(p['assessment']))
    d=_read(path)
    if d['cards']!=p['assessment'] or d['carry_sha256']!=_hash(BANKS['entry']) or d['plan_sha256']!=_hash(PLAN):
        raise ValueError('Wrong shared initial body/policy course')


def report():
    p=seal(); roles=['entry','mixed']; docs={a:_read(ROOT/(a+'.json.gz')) for a in roles}
    ref={r['shot']['id']:r for r in _read(reference())['rows']}
    ledger=[]
    for c,u,v in zip(p['assessment'],docs['entry']['rows'],docs['mixed']['rows'],strict=True):
        i=c['id']; a0=ref[i]; report=[]
        tick=u['tt326_common']['switch_tick']
        if v['tt326_common']['switch_tick']!=tick:raise ValueError('Physical first award alignment changed')
        cut=tick if tick is not None else len(u['actions'])
        event_prefix=lambda x:[e for e in x['events'] if e['time']<=cut/60+1.e-8]
        exact_commands=u['actions'][:cut]==v['actions'][:cut]==a0['actions'][:cut]
        exact_events=digest_json(event_prefix(u))==digest_json(event_prefix(v))==digest_json(event_prefix(a0))
        score_before=lambda r:t.audit(event_prefix(r),opening_side=1)['learner']
        if tick and (not exact_commands or not exact_events or any(score_before(x)!=1 for x in (u,v,a0))):
            raise ValueError('Different actual shared command/body/reward prefix')
        for k,r in zip(roles,(u,v)):
            a=receipts(r);o=a.get(1);note=next((w for w in r['tt278'] if w['leg']==1),None)
            report.append(dict(role=k,issued_own_returns=r['score']['learner'],issued_far_returns=r['score']['opponent'],
                first_received_hash=t.arrival(r['events'],a[0]) if 0 in a else None,
                scored_first=bool(0 in a and a[0]['near_landed']),next_received_hash=t.arrival(r['events'],o) if o else None,
                scored_next=bool(o and o['near_landed']),touched_next=bool(o and o['near_contact']),
                contact_center=(o['near_contact'] or {}).get('ball') if o else None,
                next_primary=(note['tt324'] or {}).get('primary') if note else None,
                no_eligible_far_feed=not (0 in a and a[0]['near_landed']),
                eligible_but_far_did_not_deliver=bool(0 in a and a[0]['near_landed'] and not o),
                first_control_difference=next((j for j,(x,y) in enumerate(zip(u['actions'],r['actions'])) if x!=y),None),
                terminal=r['events'][-1],cpu_s=r['runtime_cpu_s']))
        exact_next=bool(report[0]['next_received_hash'] and report[0]['next_received_hash']==report[1]['next_received_hash'])
        ledger.append(dict(id=i,matched_prefix_tick=tick,exact_prefix_controls=exact_commands,exact_prefix_events=exact_events,
                           exact_actual_next_ball=exact_next,branches=report))
    same=[r for r in ledger if r['exact_actual_next_ball']]; matrix={}
    for x in same:
        k='/'.join('paid' if r['scored_next'] else 'fault' if r['touched_next'] else 'miss' for r in x['branches'])
        matrix[k]=matrix.get(k,0)+1
    out=dict(plan=_hash(PLAN),roles={role:_hash(ROOT/(role+'.json.gz')) for role in roles},
             actually_compared=len(same),matched_second_payment=matrix,rows=ledger,assessment_transfer='none; shared-prefix diagnostic')
    _write(ROOT/'results.json',out)
    print('TT326 common reply',len(same),'of',len(ledger),matrix,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','entry','mixed','report'));k=a.parse_args().stage
    if k=='seal':seal()
    elif k=='report':report()
    else:run(k)
