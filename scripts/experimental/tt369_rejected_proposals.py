"""Physically issue an existing rejected stock proposal at two fixed exact receives."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt364_two_memories as incumbent, tt352_high_learning as h
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt356_surprise_report import first_diff

ROOT=Path('artifacts/tt369_rejected_proposals')
PLAN=ROOT/'protocol.json'
STOCK=incumbent.ROOT/'held-high.json.gz'
EVIDENCE=incumbent.ROOT/'results.json'
G=h.GAME
H=G.MP.HORIZON


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Fixed actor or source changed')
        return p
    d=h.finished(STOCK,incumbent.N);census=_read(EVIDENCE)['terminal_fault_search_evidence']['high']['offered_faults']
    grouped={'forecast_contact':[],'forecast_gap_only':[]}; paid=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        by={v['leg']:v for v in r['placements']['delivered']}
        def grade(o):
            earlier=by.get(o['leg']-1)
            start=(earlier['near_contact'] or {}).get('time',0.) if earlier else 0.
            paid_before=[q['landing'] for q in r['score']['shots'] if q['side']==1 and start<=q['landing']<o['far_contact']['time']]
            q=h.arrival(r['events'],o)
            return dict(id=c['id'],leg=o['leg'],card=c,shot=r['shot'],fingerprint=q,far_strike_control=o['far_contact']['step'],
                        earlier_own_awards=paid_before,allocation=digest_json(['TT369 mechanism hold',q]),cap=2*o['leg']+3)
        for e in [o for o in census if o['id']==c['id'] and o['category']=='searched_but_zero_nominal_legal']:
            o=by[e['leg']]; notes=[s for s in r['searches'] if s['tick']>=o['far_contact']['step']]
            if o['near_contact'] or o['near_landed'] or any(s['legal_trials'] for s in notes):
                raise ValueError('A different terminal miss or public forecast')
            touches=[s for s in notes if s['contact_trials']>0]
            if touches:
                group='forecast_contact';note=touches[0]
            else:
                group='forecast_gap_only';note=min(notes,key=lambda x:x['best_separation_m'])
            grouped[group].append(dict(**grade(o),group=group,archived_search=note))
        for j,o in by.items():
            if j==0 or not o['near_landed'] or j+1 not in by:continue
            near=o['near_contact']; notes=[s for s in r['searches'] if o['far_contact']['step']<=s['tick']<int(np.ceil(near['time']*60))]
            if notes and all(s['legal_trials'] for s in notes) and notes[0].get('robust')==2:
                paid.append(dict(**grade(o),group='already_powered',archived_search=notes[0]))
    misses=[min(offers,key=lambda q:q['allocation']) for offers in grouped.values()]
    cases=misses+[min((q for q in paid if q['id'] not in {v['id'] for v in misses}),key=lambda q:q['allocation'])]
    paths=[EVIDENCE,STOCK,G.weights(STOCK),incumbent.HIGH,G.weights(incumbent.HIGH),incumbent.PLAN,Path(__file__),
           Path(G.MP.__file__),G.COURSE.OPTIC,G.FEEDS,Path(h.OP.__file__)]
    p=dict(schema='tt369-public-rejected-stock-candidate-reissue',pins={str(f):_hash(f) for f in paths},cases=cases,
           untouched_candidates_not_selected=[q for v in grouped.values() for q in v if q not in misses],
           design='Retrospective diagnostic after TT364 evaluation, not a new held test. Fix one missed independent ball '
                  'in each public terminal forecast category by hash, reserve all remaining cases. If any actual stock '
                  'search predicts contact, use the first such clock. If all search batches predict no contact, use '
                  'the stock minimum-separation clock. Include one unrelated actual powered receive as a protected control. '
                  'At that clock run the exact stock search, capture the existing candidates and choose one. Never '
                  'reconstruct or alter their targets. Prefer a final long-tested candidate with contact and positive '
                  'outgoing y velocity, then a final tested contact regardless of sign, then a short contact rejected '
                  'before the final slate, then finite minimum nominal separation. Within contact buckets use unchanged '
                  'stock cost. On any accepted nominal legal search abstain. Apply at most one stock horizon of the exact '
                  'candidate through the untouched native command limiter, returning to stock on new outbound observation '
                  'or when horizon ends. No gradients, changed world or new action generation. Preserve native score '
                  'history and actual arriving trajectory bit for bit. Primary decisive outcome is new real pay and '
                  'powered far reply, not model improvement or mere touch. Include never issued/planner abstention.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT369 fixed diagnostic',[(v['id'],v['leg'],v['group'],v['archived_search']['tick']) for v in cases],flush=True)
    return p


def choose(rows,stock_note):
    if stock_note.get('legal_trials'):
        return None,'incumbent_had_nominal_legal'
    valid=[r for r in rows if not r['legal'] and np.isfinite(r['distance']) and np.isfinite(r['cost'])]
    marked={r['goals_sha256'] for r in rows if r['long']}
    groups=[('long_positive_touch',lambda r:r['long'] and r['contact'] and r['outgoing_y']>.32),
            ('long_touch',lambda r:r['long'] and r['contact']),
            ('short_touch_not_long_evaluated',lambda r:not r['long'] and r['contact'] and r['goals_sha256'] not in marked)]
    for label,accept in groups:
        subset=[r for r in valid if accept(r)]
        if subset:return min(subset,key=lambda r:r['cost']),label
    return (min(valid,key=lambda r:r['distance']), 'geometry_only') if valid else (None,'no_measured_proposal')


def attempt(case):
    ident,leg=case['id'],case['leg']; key=f'{ident}-{leg}'; file=ROOT/(key+'.json.gz'); plan=ROOT/(key+'-plan.json')
    setup=dict(assessment=[case['card']],shots={str(ident):case['shot']},cap=case['cap'],protocol=_hash(PLAN))
    if plan.exists() and _read(plan)!=setup:raise ValueError('Connected case assignments moved')
    if not plan.exists():_write(plan,setup)
    archived=next(r for r in _read(STOCK)['rows'] if r['shot']['id']==ident)
    original=G.MP.play; start=case['archived_search']['tick']
    def instrument(*a,**kw):
        actor=a[10]; stock=actor.search; trial=actor.trial
        book=[]; decision={}; active_until=None
        def audited(*go,**kwargs):
            goals=go[0]; loss,legal,tr,y,f=trial(*go,**kwargs)
            for j,g in enumerate(goals):
                book.append(dict(goals=np.asarray(g,dtype=np.float64).tolist(),
                                 goals_sha256=digest_json(np.asarray(g,dtype=np.float64).tolist()),
                                 batch=j,long=bool(kwargs.get('long')),trace=bool(kwargs.get('traces')),
                                 legal=bool(legal[j]),cost=float(loss[j]),distance=float(f[j,0]),
                                 contact=bool(f[j,1]>0),outgoing_y=float(f[j,3])))
            return loss,legal,tr,y,f
        def seek(tick,x,q,ref,base):
            nonlocal active_until
            if active_until is not None and tick<active_until:
                return
            if tick!=start:
                return stock(tick,x,q,ref,base)
            n=len(actor.notes)
            with patch.object(actor,'trial',audited):stock(tick,x,q,ref,base)
            if len(actor.notes)!=n+1 or actor.notes[-1]!=case['archived_search']:
                raise ValueError('The public stock search was different before any candidate intervention')
            item,reason=choose(book,actor.notes[-1]); prev=digest_json(actor.best.tolist()) if actor.best is not None else None
            decision.update(tick=tick,camera=x.tolist(),joints=q.tolist(),reference=ref.tolist(),stock=actor.notes[-1],
                            stock_pending_goal_sha256=prev,rejected=item,reason=reason,n_candidates=len(book))
            if item is not None:
                desired=np.asarray(item['goals']);
                if desired.shape!=(H,len(base)) or not np.all(np.isfinite(desired)):
                    raise ValueError('Rejected candidate is not an exact stock direct-joint sequence')
                actor.best=desired;actor.tick=tick;actor.lease=H;active_until=tick+H
        with patch.object(actor,'search',seek):
            out=original(*a,**kw)
        out['tt369']=dict(override=decision,batches=book)
        return out
    def shots(path):
        if Path(path)!=G.FEEDS:raise ValueError('Changed launch records')
        return {ident:case['shot']}
    with (patch.object(G,'checked',lambda:setup),patch.object(G,'CAP',case['cap']),patch.object(G,'FORKS',()),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.MP,'play',instrument),
          patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt369',plan=plan,path=file,source=incumbent.HIGH,draw_count=1)
    d=h.finished(file,1); out=d['rows'][0]; prev=incumbent.exact.info(archived,leg); after=incumbent.exact.info(out,leg)
    cut=lambda r:[e for e in r['events'] if e['time']<=start*h.DT+1e-9]
    def signed(r):return np.asarray(r['actions'][:start],dtype=np.float64).tobytes()
    if (out['tt369']['override'].get('tick')!=start or signed(out)!=signed(archived) or cut(out)!=cut(archived) or
        prev['arrival']!=case['fingerprint'] or after['arrival']!=case['fingerprint'] or d['carry_sha256']!=_hash(incumbent.HIGH)):
        raise ValueError('Invalid same history or unidentical actual incoming')
    change=first_diff(archived,out); overlap=min(len(archived['actions']),len(out['actions']))
    matched=change in (None,overlap) and out['events']==archived['events'][:len(out['events'])]
    if case['group']=='already_powered' and (not matched or prev!=after or out['tt369']['override']['rejected'] is not None):
        raise ValueError('Protected incumbent did not abstain or still pay')
    award=[e['landing'] for e in out['score']['shots'] if e['side']==1 and e['landing']<case['far_strike_control']*h.DT]
    if len(award)!=leg:raise ValueError('No verified preceding actual paid prefix')
    q=out['tt369']['override']; r=dict(id=ident,leg=leg,group=case['group'],prefix_signed=True,actual_input_same=True,
           original=prev,actual=after,proposal=q,changed_control=change,changed_actor=change is not None and change<overlap,
           entirely_same_native_prefix=matched,earlier_awards=award,score=[out['score']['learner'],out['score']['opponent']],
           referee_end=out['tt287'],tape=str(file),tape_sha256=_hash(file),checkpoint_sha256=_hash(G.weights(file)))
    print('TT369 selected real candidate',ident,leg,q['reason'],r['changed_control'],after['touched'],after['paid'],after['answered'],flush=True)
    return r


def run():
    p=seal(); rows=[]
    for case in p['cases']:
        rows.append(attempt(case));_write(ROOT/'results.json',dict(protocol=_hash(PLAN),rows=rows,complete=len(rows)==len(p['cases'])))
    return rows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','run'))
    seal() if p.parse_args().stage=='seal' else run()
