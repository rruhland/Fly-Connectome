"""Rank the TT313 progression gate without completing a missing optical label."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt313_shadow_forecast as trial
from .tt4_transfer_trial import _hash,_read,_write


def mean(a):
    return float(np.mean(a)) if a else None


def p95(a):
    return float(np.percentile(a,95)) if a else None


def summarize(c,d,archived):
    f=d.get('forecast'); z=d.get('actual'); x=None if not z else z['observer']
    paid=d.get('native_paid') if z is None else z['physical_paid']
    r=dict(id=c['id'],role=c['role'],scope=c['tag'],decision=c['fork'],offered=bool(z or d.get('native_offered')),
           paid=paid,native_touch=None if z is None else z['physical_touch'],recognised=None if x is None else x['label'],
           n_candidates=len(f['items']) if f else 0,wall_ms=None if f is None else f['wall_ms'])
    if not f:
        return dict(**r,reason=d.get('reason','no_original_nominee'))
    current=next(t for t in f['items'] if t['is_actual_nominee'])
    c2=next((t for t in f['items'] if not t['is_actual_nominee']),None)
    next0=current['one_lease']; next1=None if c2 is None else c2['one_lease']
    status=next(n for n in archived['searches'] if n['tick']==c['fork'])
    changed=bool(status['robust']<=1 and next1 and next1['supported'] and next1['robust']>=1 and
                 (not next0['supported'] or (next1['robust']>=next0['robust'] and next1['stock_loss']+.25<next0['stock_loss'])))
    obs=None if not x or x['label']!='timed_deflection' else x['observed']['outbound']
    pv=None if not z else z['physical_outgoing']; y=next0['exit_mps'] if next0['supported'] else None
    def err(pred,truth): return None if pred is None or truth is None else float(np.linalg.norm(np.subtract(pred,truth)))
    return dict(**r,reason=next0['reason'],causal_prospective_choice_would_change=changed,
                stock_robust=status['robust'],nominal_exit=current['open_exit_mps'],one_lease_exit=y,
                optical_exit=obs,native_exit=pv,
                nominal_native_error=err(current['open_exit_mps'],pv),one_lease_native_error=err(y,pv),
                nominal_optical_error=err(current['open_exit_mps'],obs),one_lease_optical_error=err(y,obs))


def stage_summary(rows):
    used=[r for r in rows if r.get('one_lease_optical_error') is not None]
    paired_wall=[r['wall_ms'] for r in rows if r['n_candidates']==2]
    result=dict(assigned=len(rows),offered=sum(r['offered'] for r in rows),paired_observed_count=len(used),
                support_lost_paid_count=sum(r['paid'] and bool(r.get('nominal_exit')) and r.get('one_lease_exit') is None for r in rows),
                prospective_choices_changed=sum(bool(r.get('causal_prospective_choice_would_change')) for r in rows),
                two_candidate_slate_count=len(paired_wall),
                wall_ms_two_candidates_p95=p95(paired_wall),
                wall_ms_all_p95=p95([r['wall_ms'] for r in rows if r['wall_ms'] is not None]),
                nominal_optical_error=mean([r['nominal_optical_error'] for r in used]),
                one_lease_optical_error=mean([r['one_lease_optical_error'] for r in used]),
                nominal_native_error=mean([r['nominal_native_error'] for r in used]),
                one_lease_native_error=mean([r['one_lease_native_error'] for r in used]),
                nominal_optical_p90=float(np.percentile([r['nominal_optical_error'] for r in used],90)) if used else None,
                one_lease_optical_p90=float(np.percentile([r['one_lease_optical_error'] for r in used],90)) if used else None,
                reasons=dict(Counter(r['reason'] for r in rows)))
    result['check']={
        'sample':len(used)>=5,
        'optical_mean':bool(used and result['one_lease_optical_error']<=.85*result['nominal_optical_error']),
        'native_mean':bool(used and result['one_lease_native_error']<=.85*result['nominal_native_error']),
        'optical_tail':bool(used and result['one_lease_optical_p90']<=result['nominal_optical_p90']),
        'available_paid':result['support_lost_paid_count']==0,
        'runtime':bool(paired_wall and result['wall_ms_two_candidates_p95']<=60.),
        'different_choice':result['prospective_choices_changed']>0}
    return result


def run():
    p=trial.seal(); all_rows={}
    for tag in ('development','held'):
        docs={f:_read(Path(f)) for f in {k['archive'] for k in p[tag]}}
        results=[]
        for c in p[tag]:
            d=_read(trial.ROOT/f'{tag}-{c["id"]}-{c["role"]}.json.gz')
            if d['plan_sha256']!=_hash(trial.PLAN):
                raise ValueError('Unrecognised shadow replay')
            results.append(summarize(c,d,docs[c['archive']]['rows'][c['index']]))
        all_rows[tag]=dict(rows=results,summary=stage_summary(results))
    gate=all(all_rows['held']['summary']['check'].values())
    _write(trial.ROOT/'results.json',dict(plan_sha256=_hash(trial.PLAN),**all_rows,proceed_to_physical_ab=gate))
    print({k:v['summary'] for k,v in all_rows.items()},flush=True)


if __name__=='__main__':
    run()
