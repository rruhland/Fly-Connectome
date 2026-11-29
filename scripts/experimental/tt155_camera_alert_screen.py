"""Offline causal eligibility of TT160 warning-only or fixed inbound camera activation."""

from pathlib import Path

import numpy as np
from scipy.special import expit

from . import tt155_camera_duty_confirmation as confirm
from .tt159_early_error_warning import basis
from .tt4_transfer_trial import _hash, _read, _write
from .tt75_dense_fit import DenseFlight

ROOT = confirm.ROOT
WARN = Path('artifacts/tt160_incoming_warning')
OUT = ROOT / 'selective-camera-screen.json'
READOUT = WARN / 'readouts.npz'


def stock_cues(row, parameters):
    """Use exactly ordinary motion variables at the scheduled 30 Hz clock."""
    reset = {e['step'] for e in row['events'] if e['kind'] == 'legal_return' and e['side'] == 1}
    seen = False
    for d in row['forward_observer']['decisions']:
        j = d['tick']
        if j in reset:
            seen = False  # Events during the prior exchange are already public.
        x = d['prior']
        if seen or j % 2 or x is None or not (.37 < x[1] <= .65 and x[4] < -.9):
            continue
        seen = True
        q = np.asarray(d['encoders'][:5]); ref = np.asarray(d['reference'][:5])
        z = np.r_[x, q, ref - q]
        risk = float(expit(basis(z[None], parameters[0], parameters[1]) @ parameters[2])[0])
        yield dict(tick=j, risk=risk, alert=risk >= .5)


def cue_for(offer, cues, end):
    hit = offer['near_contact']
    t0 = offer['far_contact']['time']
    t1 = hit['time'] if hit else end
    return next((q for q in cues if t0 - 1e-8 <= q['tick']/60 <= t1 + 1e-8), None)


def fit(points, settings, now, activate_at):
    d = DenseFlight(1/120, settings)
    used = 0
    for sample in points:
        t = sample['time']
        # An exposure exactly on a controller boundary preceded its decision.
        if t <= activate_at + 1e-8:
            continue
        if t > now + 1e-8:
            break
        p = sample['point']
        d.ingest(t, None if p is None else np.asarray(p))
        used += 1
    f = d.fit(now)
    if f is None:
        return None, used
    (x,w), est = f
    if not (x[4] < -.85 and 0 <= now-est.time <= .245 and np.isfinite(x).all() and np.isfinite(w).all()):
        return None, used
    return (x,w,est.bounce), used


def run():
    a,p = _read(confirm.OUT), _read(confirm.PLAN)
    r = _read(confirm.REPORT)
    if not a['complete'] or r['actual'] != _hash(confirm.OUT) or len(a['rows']) != 16:
        raise ValueError('Selective optics screen requires the sealed full independent result')
    stock = _read(confirm.SOURCES['ordinary'])
    tr,held = (_read(WARN / (split + '.json.gz')) for split in ('train','exam'))
    train_ids = {g['id'] for g in tr['games']}
    held_ids = {g['id'] for g in held['games']}
    with np.load(READOUT) as f:
        parameters = [f['0.65-body-'+k] for k in ('mean','scale','weights')]
    assignments = [q for b in p['blocks'] for q in b['cards']]
    comparisons = [q for b in r['blocks'] for q in b['contrasts']['ordinary']['paired_comparisons']]
    rows = []
    for spec,new,contrast in zip(assignments,a['rows'],comparisons,strict=True):
        ident=spec['card']['id']; old=stock['rows'][spec['control_slot']]
        cues=list(stock_cues(old,parameters))
        if ident in train_ids:
            raise ValueError('TT160 warning fit and new physical releases overlap')
        labels=[]
        for offer in old['placements']['delivered']:
            if not (offer['far_contact'] and offer['near_bounce']):
                continue
            q=cue_for(offer,cues,old['events'][-1]['time'])
            labels.append(dict(leg=offer['leg'], paid=bool(offer['near_landed']), cue=q))
        branch=contrast['first_branch_offer']; j=contrast['first_different_control']
        measure=None
        if branch and branch['same_incoming'] and j is not None:
            q=next((s['cue'] for s in labels if s['leg']==branch['leg'][0]),None)
            full=new['forward_observer']['decisions'][j]
            measure=dict(leg=branch['leg'][0], fork_tick=j, landed=branch['landed'],
                         cue=q, alert_before_divergence=bool(q is not None and q['alert'] and q['tick']<j),
                         any_inbound_cue_before_divergence=bool(q is not None and q['tick']<j),
                         actual_candidate_used_dense=full['source']=='dense')
            if q is not None and q['tick'] < j and full['source']=='dense':
                pts=new['forward_observer']['public_points']; now=j*(1./60)
                check,_=fit(pts,p['settings'],now,float('-inf'))
                if check is None or not np.array_equal(check[0],full['dense_pv']) or not np.array_equal(check[1],full['dense_spin']):
                    raise ValueError(f'Archived actual full crop support did not reconstruct at {ident}/{j}')
                cold,n=fit(pts,p['settings'],now,q['tick']*(1./60))
                measure.update(inbound_retained_exposures=n,optimistic_inbound_support=cold is not None)
                if cold is not None:
                    measure['optimistic_inbound_exact_packet']=all(np.array_equal(x,y) for x,y in zip(cold,check))
                    measure['max_xyz_delta_m']=float(np.max(np.abs((cold[0]-check[0])[:3])))
                    measure['max_v_delta_mps']=float(np.max(np.abs((cold[0]-check[0])[3:])))
                    measure['max_spin_delta_radps']=float(np.max(np.abs(cold[1]-check[1])))
        rows.append(dict(id=ident, ordinary_returns=old['score']['learner'], duty_returns=new['score']['learner'],
            train_release=False, warning_exam_release=ident in held_ids, observed_offers=labels,
            first_changed_shared_offer=measure))
    all_offers=[q for row in rows for q in row['observed_offers']]
    gain=[r for r in rows if r['duty_returns']>r['ordinary_returns']]
    clocks=dict(offers=len(all_offers), missed=sum(not q['paid'] for q in all_offers),
        observed=sum(q['cue'] is not None for q in all_offers),
        alerts=sum(bool(q['cue'] and q['cue']['alert']) for q in all_offers),
        true_miss_alerts=sum(not q['paid'] and bool(q['cue'] and q['cue']['alert']) for q in all_offers),
        gained_complete_games=len(gain), strict_shared_control_fork_gains=sum(bool(r['first_changed_shared_offer']) for r in gain),
        gains_alert_before_fork=sum(bool(r['first_changed_shared_offer'] and r['first_changed_shared_offer']['alert_before_divergence']) for r in gain),
        gains_inbound_before_fork=sum(bool(r['first_changed_shared_offer'] and r['first_changed_shared_offer']['any_inbound_cue_before_divergence']) for r in gain),
        gains_inbound_preserved_dense_packet=sum(bool(r['first_changed_shared_offer'] and r['first_changed_shared_offer'].get('optimistic_inbound_exact_packet')) for r in gain))
    _write(OUT,dict(files={str(f):_hash(f) for f in (confirm.OUT,confirm.REPORT,confirm.PLAN,*confirm.SOURCES.values(),READOUT,WARN/'train.json.gz',WARN/'exam.json.gz')},
         threshold='Unmodified frozen TT160 individual 0.65-body alert, 0.50 at first standard even tick with vy < -.9 and .37 < y <= .65 before the actual incoming contact, one cue after the previous actual scalar own payment. The window alone is the unconditional inbound comparison.',
         scope='Offline causal eligibility only on actual shared prefixes. A fitted packet by first action difference is an optimistic deadline because earlier opt-in beliefs could already change internal plans while retaining identical clipped actuator commands. TT172 early motor offsets are never used. Fit cold-start is deliberately optimistic because it reuses RGB centers actually obtained with an already running retina; a new cold camera could aim differently. A changed stroke and downstream earned chain are not mathematical counterfactual improvements, nor do they prove these optics are necessary. No native launches.', counts=clocks, rows=rows))
    print(clocks,flush=True)


if __name__=='__main__':
    run()
