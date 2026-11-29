"""Independently check the exact predictor gate and score/cache receipts."""

from argparse import ArgumentParser

import numpy as np

from . import tt156_risk_action as t
from .tt4_transfer_trial import _hash,_read,_write


def original_gate():
    with np.load(t.risk.FIT) as f:
        states,missed=f['states'],f['missed']; original_credit_threshold=float(f['threshold'])
    out={}; sources={}
    for name in ('teacher','ordinary'):
        path=t.comparison.ROOT/f'{name}.json.gz'; sources[str(path)]=_hash(path)
        fixed=t.risk.Risks(states,missed); updated=t.risk.Risks(states,missed); records=[]
        archive=_read(path)
        for c,r in zip(archive['cards'],archive['rows'],strict=True):
            last=0; slots=[x for x in r['placements']['delivered'] if x.get('near_bounce')]
            circles={round(e['time']*480):e['step'] for e in r['events'] if e['kind']=='legal_return' and e['side']==1}
            earned=[circles[round(s['landing']*480)] for s in r['score']['shots'] if s['side']==1]
            for j,((key,paid),offer) in enumerate(zip(t.risk.experiences(r),slots,strict=True)):
                end=earned[j] if paid else len(r['actions'])
                old=[z for z in r['searches'] if last<=z['tick']<end]
                cue=next((z for z in old if z['p'][1]<=t.TRIGGER_Y),None)
                last=end
                if cue is None:raise ValueError('A nominal high-risk example had no literal observed decision clock')
                # The evaluator contact time never selects the sensor cue.
                lead=None if not offer['near_contact'] else offer['near_contact']['time']-cue['tick']*t.MP.DT
                records.append(dict(id=c['id'],leg=j,tick=cue['tick'],paid=bool(paid),contact_lead_s=lead,
                                    fixed=fixed.probability(key),prequential=updated.probability(key)))
                updated.add(key,paid)
        scope={}
        for version in ('fixed','prequential'):
            elig=[z for z in records if z[version]>=t.THRESHOLD]
            contact=[z['contact_lead_s'] for z in elig if z['contact_lead_s'] is not None]
            scope[version]=dict(high=len(elig),high_failed=sum(not z['paid'] for z in elig),
                                with_physical_contact=len(contact),precontact=sum(x>0 for x in contact),
                                lead_s_quartiles=np.quantile(contact,[0.,.25,.5,.75,1.]).tolist())
        out[name]=dict(offers=len(records),scope=scope,records=records)
    _write(t.ROOT/'original-public-risk-gate.json.gz',dict(prior_cutoff_for_retention=original_credit_threshold,
               precontact_action_threshold=t.THRESHOLD,source={**sources,str(t.risk.FIT):_hash(t.risk.FIT)},
               observation='First ordinary stock search note with public y ≤ −0.88 m. All actual physical outcomes measured only in evaluator after the frozen forward clock.',data=out))
    print({k:{'offers':v['offers'],'scope':v['scope']} for k,v in out.items()},flush=True)


def compact():
    d=_read(t.OUT); p=_read(t.PLAN); summary=t.progress(d); rows=[]
    for c,r in zip(p['cards'][:len(d['rows'])],d['rows'],strict=True):
        a,b=r['active'],r['control']; t.proof(a,c)
        if b is not None:
            t.proof(b,c)
            if t.compare(a,b)!=r['match']:raise ValueError('Failed exact same-offer verification')
        early=[]; q=r['probe']; physical=None
        if q is not None and q['issued']:
            fork=q['issued'][0]['tick']; m=r['match']
            target=a['placements']['delivered'][m['leg']] if m.get('leg') is not None else {}
            at=target.get('near_contact')
            early=[z for z in q['issued'] if at is None or z['tick']*t.MP.DT<at['time']]
            if m.get('matched'):
                physical={}
                for name,arm in (('active',a),('stock',b)):
                    offer=arm['placements']['delivered'][m['leg']]
                    ne=offer['near_contact']
                    physical[name]=dict(touched=ne is not None,paid=offer['near_landed'],
                        seconds_from_actual_command_to_contact=None if ne is None else ne['time']-fork*t.MP.DT,
                        received_plane=offer['receive_line'],last_event=arm['events'][-1]['kind'],
                        terminal_reason=arm['events'][-1].get('reason'))
        rows.append(dict(id=c['id'],active=a['score']['learner'],stock=None if b is None else b['score']['learner'],
                         chosen=None if q is None else q['option'],high_cues=sum(v['risk']>=t.THRESHOLD for v in r['cues']),
                         actual_early_commands=len(early),first_match=r['match'], physical_at_fork=physical))
    _write(t.ROOT/'summary.json',dict(protocol=_hash(t.PLAN),tape=_hash(t.OUT),snapshot=summary,comparisons=rows,
            complete_initial=d['complete_initial'],complete_full=d['complete']))
    print(summary,flush=True)


def replay():
    from .tt19_view_full_game import digest_json
    from .tt29_endurance import audit
    from .tt37_opponent_audit import CourtClearance, guarded, verify_clearance, contact_observer
    from .tt54_training_speedups import enabled

    d=_read(t.OUT); p=_read(t.PLAN); ready=_read(t.MP.BANK.with_suffix('.json'))['ready']; results=[]
    if not d['complete_initial']:
        raise ValueError('Finish the actual initial assessment before physical replay')
    with enabled(cameras=False),t.MP.centered(ready):
        a=t.MP.arena(width=64,height=48); cad=t.MP.arena(width=64,height=48,detail='cad')
        clearance=CourtClearance(cad.model,articulated=True)
        try:
            for c,r in zip(p['cards'][:len(d['rows'])],d['rows'],strict=True):
                m=r['match']; b=r['control']
                if not (m and b is not None and m.get('matched') and m.get('precontact')):continue
                if not (m['rescue'] or (r['active']['events'][-1].get('reason')!=b['events'][-1].get('reason') and
                                      r['active']['events'][-1].get('reason')=='fixture_contact')):continue
                for mode in ('active','control'):
                    row=r[mode]; a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);guarded(a,clearance)
                    contacts=[]
                    with contact_observer(a,contacts):
                        for x in row['actions']:a.exchange(x,t.MP.FAR_COMMAND)
                    keys=('events','placements','score')
                    now=dict(events=a.events,placements=a.point_placements(),score=audit(a.events,opening_side=1))
                    h=dict((k,digest_json(now[k])) for k in keys)
                    if any(h[k]!=digest_json(row[k]) for k in keys):raise ValueError('Issued physical replay diverged')
                    verify_clearance(a)
                    checks=a.clearance_result()
                    results.append(dict(id=c['id'],mode=mode,physical_check=checks,events_sha256=h,
                                        contacts=len(contacts),terminal_reason=a.events[-1].get('reason')))
                    print('TT156 exact replay',c['id'],mode,checks,flush=True)
        finally:
            cad.close();a.close()
    _write(t.ROOT/'native-replay.json',dict(source=_hash(t.OUT),scope='Matched new legal rescues and changed-to-fixture terminal cases. Geometry reports actual body penetration independent of ball touching a fixture.',rows=results))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('original','compact','replay'))
    {'original':original_gate,'compact':compact,'replay':replay}[p.parse_args().stage]()
