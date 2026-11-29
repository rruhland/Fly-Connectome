"""Regrade the single held correction, then replay any new physical witness."""

from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np

from . import tt162_causal_gap as t
from . import tt162_gap_policy as live
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent_audit import CourtClearance,guarded,contact_observer,verify_clearance
from .tt54_training_speedups import enabled


def ordinary_gain():
    atlas=t.Atlas(_read(t.PRACTICE)['rows'])
    pred=[]
    for r in atlas.data:
        src=_read(t.PRACTICE)['rows']; k=r['axis']; v=r['response']; query=r['context']
        old=[z['response'] for z in atlas.data if z['axis']==k and z['id']!=r['id']]
        rho=t.Atlas([u for u in src if u['case']['id']!=r['id']]).at(query)[0][:,k]
        pred.append(np.array([np.linalg.norm(np.eye(5)[:,k]-v),np.linalg.norm(np.mean(old,axis=0)-v),np.linalg.norm(rho-v)]))
    return np.mean(pred,axis=0).tolist()


def report():
    p=_read(live.TRIAL); rows=[]
    for r in p['rows']:
        a,b=r['stock'],r['active']; ca=a['causal_action'];cb=b['causal_action']; choice=r['first_changed_command']
        if choice is not None and ca['tick']!=cb['tick']:raise ValueError('Different public choice clocks')
        n=r['case']['leg']; t0=None if choice is None else choice*t.DT
        hits=[g['placements']['delivered'][n]['near_contact'] for g in (a,b)]
        gaps=None; near_gaps=None
        if ca is not None and cb is not None:
            def optical_gap(clock):
                h=cb['tick']+clock
                good=all(hit is None or (hit['time']>h*t.DT) for hit in hits)
                rows_h=[next((z for z in q['gap_trace'] if z['tick']==h),None) for q in (a,b)]
                if good and all(z is not None and z['pv'] is not None and z['pv'][4]<-1. for z in rows_h):
                    return [(1000*(np.asarray(z['pv'][:3])-z['center'])).tolist() for z in rows_h]
                return None
            gaps=optical_gap(cb['span'])
            if cb.get('near_clock') is not None:near_gaps=optical_gap(cb['near_clock'])
        rows.append(dict(id=r['case']['id'],prior_touch=bool(hits[0]),actual_touch=bool(hits[1]),
                        gained=r['added_touch'],paid=r['paid'],answered=r['real_next_answer'],
                        changed_tick=choice,changed_to_contact_s=None if t0 is None or hits[1] is None else hits[1]['time']-t0,
                        projected_precontact_gap_mm=gaps,near_plan_clock_gaps_mm=near_gaps,alternative=cb))
    s=dict(trials=len(rows),issued=sum(r['changed_tick'] is not None for r in rows),
           added_touch=sum(r['gained'] for r in rows),new_legal=sum(r['paid'] for r in rows),
           new_powered=sum(r['paid'] and r['answered'] for r in rows),
           actual_paired_optical_gap=sum(r['projected_precontact_gap_mm'] is not None for r in rows),
           gate=any(r['gained'] for r in rows) and any(r['paid'] and r['answered'] for r in rows))
    _write(t.ROOT/'physical-summary.json',dict(scope='Prespecified held historical exact offers, not complete rally scores.',
               evidence=_hash(live.TRIAL),complete=p['complete'],summary=s,rows=rows,
               leave_release_out_response_norm_error_rad_per_rad=dict(zip(('unit_Kinematic','static_measured_mean','local_measured'),ordinary_gain(),strict=True))))
    print(s,flush=True)


def replay():
    book=_read(live.TRIAL); p=t.checked(); old=_read(t.SOURCE); out=[]
    with enabled(cameras=False),t.MP.centered(old['ready']):
        a=t.MP.arena(width=64,height=48);cad=t.MP.arena(width=64,height=48,detail='cad');cl=CourtClearance(cad.model,articulated=True)
        try:
            for r in book['rows']:
                if not (r['added_touch'] or r['paid']):continue
                c=r['card']
                for tag in ('stock','active'):
                    point=r[tag]; a.launch(point['shot'],card=c);a.partner.reset(seed=c['seed']);guarded(a,cl)
                    contacts=[]; patches=[]
                    with contact_observer(a,contacts):
                        original=a._racket_contact
                        def observe_patch(side,location,inc):
                            if side==1:
                                blade=a._racket_ids[1]
                                center=a.data.geom_xpos[blade].copy(); face=a.data.geom_xmat[blade].reshape(3,3)[:,2].copy()
                                d=np.asarray(location)-center
                                patches.append(dict(time=float(a.data.time),radius_mm=float(1000*np.linalg.norm(d-(d@face)*face)),
                                     center=center.tolist(),normal=face.tolist(),low_from_center_mm=1000*float(d[2])))
                            return original(side,location,inc)
                        with patch.object(a,'_racket_contact',observe_patch):
                            for u in point['actions']:a.exchange(u,t.MP.FAR_COMMAND)
                    comparison=[a.events,a.point_placements(),audit(a.events,opening_side=1)]
                    sha=[digest_json(d) for d in comparison]
                    if sha!=[digest_json(point[k]) for k in ('events','placements','score')]:raise ValueError('Native qualification did not replay')
                    verify_clearance(a);clear=a.clearance_result()
                    out.append(dict(id=c['id'],arm=tag,events_placements_score_digest=sha,CAD=clear,contacts=len(contacts),
                                    target_touched=bool(r[tag]['placements']['delivered'][r['case']['leg']]['near_contact']),blade_contact_patches=patches))
                    print(c['id'],tag,clear,flush=True)
        finally:a.close();cad.close()
    _write(live.PROOF,dict(held_archive=_hash(live.TRIAL),clamps='Unchanged original stock',rows=out))
    idx=[r for r in book['rows'] if r['added_touch']]
    if idx:
        _write(t.ROOT/'first-touch-tapes.json.gz',dict(protocol=_hash(t.PLAN),original_body=True,ready=old['ready'],
             source=_hash(live.TRIAL),purpose='Literal first acquired contacts. These are not paid unless independently scored.',rows=idx))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--replay',action='store_true')
    replay() if p.parse_args().replay else report()
