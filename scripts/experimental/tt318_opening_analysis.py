"""Archived matched-zero control and precise reward-dilution accounting for TT318."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt318_paired_reward_search as t
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

OUT=t.ROOT/'pilot-archived-stock-analysis.json'


def pair_summary():
    p=t.checked(); report=_read(t.PILOT); d=_read(t.earlier.ROOT/'frozen.json.gz'); zero={r['shot']['id']:r for r in d['rows']}
    ledger=[]; from_to=Counter(); motions=[]; physical_losses=[];gains=[];opened=Counter(); leads=[]
    for z in report['paired']:
        ref=zero[z['id']]; offers=ref['placements']['delivered']; first=offers[0];
        if (arrival(ref['events'],first)!=z['receipt'] or ref['memory']['before']!=p['source_memory'] or
                ref['memory']['after']!=p['source_memory']):
            raise ValueError('Historical stock must use exactly the same frozen checkpoint and arrived physical ball')
        control=bool(first['near_landed'] and len(offers)>1); h=first['near_contact'];
        scope=lambda v:bool(v['low_touch'] and v['reward'])
        values=[z[v] for v in ('minus','plus')]
        flags=[v['reward'] for v in values]
        opens=[scope(v) for v in values]
        for v in values:
            from_to[f'{int(control)}_to_{v["reward"]}']+=1; opened['strict_low_answers']+=scope(v)
            if v['no_eligible_answer']:opened['paid_no_powered_answer']+=1
        if control and flags!=[1,1]:physical_losses.append(z['id'])
        if not control and any(flags):gains.append(z['id'])
        if z['encoder_blade_trajectory_difference_m'] is not None:
            motions.append(z['encoder_blade_trajectory_difference_m'])
        t0=min((w['tick'] for w in ref['searches'] if 'p' in w),default=None)
        start=z['minus']['start']['t'] if z['minus']['start'] else None
        lead=t0-start if t0 is not None and start is not None else None
        if lead is not None:leads.append(lead)
        ledger.append(dict(id=z['id'],coordinate=z['coordinate'],near_legal_stock=bool(first['near_landed']),
                           actual_native_stock_touch=h['ball'] if h else None,reward_stock=int(control),
                           reward_minus_plus=flags,strict_low_answer_minus_plus=opens,
                           actual_common_pulse_start_tick=start,first_real_stock_search_tick=t0,lead_vs_initial_search_ticks=lead,
                           paired_clipped_controls=[v['changed_commands'] for v in values],
                           blade_trajectory_difference_m=z['encoder_blade_trajectory_difference_m']))
    result=dict(pilot_sha256=_hash(t.PILOT),analysis_sha256=_hash(Path(__file__)),
                unchanged_stock_tape_sha256=_hash(t.earlier.ROOT/'frozen.json.gz'),archived_stock_exact_same=True,
                binary_signed_outcomes=report['directions'],first_own_paid_answer_stock_to_signed=dict(from_to),
                newly_answered_release_ids=gains,previously_answered_release_ids_lost_on_one_or_more_signs=physical_losses,
                signed_physical_labels=dict(opened),
                actual_cue_vs_initial_search_ticks=dict(all=leads,min=min(leads) if leads else None,max=max(leads) if leads else None),
                visible_attained_motion_max_between_kept_paired_clocks_m=dict(
                    min=float(min(motions)),median=float(np.median(motions)),max=float(max(motions))) if motions else None,
                count=len(ledger),ledger=ledger)
    _write(OUT,result);print('TT318 archived identical stock comparisons',dict(from_to),gains,physical_losses,flush=True)


if __name__=='__main__':
    pair_summary()
