"""Summarize complete paired forward-only optical games and paid costs."""
import argparse
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt75_report import totals
from .tt19_view_full_game import digest_json


def metrics(rows):
    result = totals(rows)
    result['later_offered'] = result['actual_legal_offers'] - result['first_offered']
    result['later_answered'] = result['answered_legal_offers'] - result['first_answered']
    return result


def compare(candidate, control, plan, out):
    new, old, protocol = _read(candidate), _read(control), _read(plan)
    rows = new['rows']
    if protocol['indices'] == [1, 25, 27, 29]:
        baseline = [old['rows'][i] for i in protocol['indices'][:len(rows)]]
        control_cards = [old['cards'][i] for i in protocol['indices'][:len(rows)]]
    else:
        baseline = old['rows'][:len(rows)]
        control_cards = old['cards'][:len(rows)]
    if new['cards'][:len(rows)] != control_cards:
        raise ValueError('Different physical streams')
    if len(baseline) != len(rows):
        raise ValueError('Missing paired complete games')
    contrasts = []
    for i, (a, b) in enumerate(zip(rows, baseline)):
        aa, bb = np.asarray(a['actions']), np.asarray(b['actions'])
        n = min(len(aa), len(bb))
        different = np.flatnonzero(np.any(aa[:n] != bb[:n], axis=1))
        tick = int(different[0]) if len(different) else None
        da, db = a['placements']['delivered'], b['placements']['delivered']
        first_a = bool(da and da[0]['near_landed'])
        first_b = bool(db and db[0]['near_landed'])
        fingerprints = []
        for delivered in (db, da):
            parts = {} if not delivered else {k: delivered[0].get(k)
                for k in ('far_contact', 'near_bounce', 'receive_line')}
            fingerprints.append(dict(combined=digest_json(parts),
                **{k: digest_json(v) for k, v in parts.items()}))
        matched = bool(da and db and db[0].get('near_bounce')
            and da[0].get('near_bounce') == db[0]['near_bounce']
            and da[0]['far_contact'] == db[0]['far_contact'])
        first_actions_changed = False
        if matched:
            start = db[0]['far_contact']['step']-1
            end = min(d['near_contact']['step'] if d['near_contact'] else len(row['actions'])
                for d, row in ((da[0], a), (db[0], b)))
            first_actions_changed = a['actions'][start:end] != b['actions'][start:end]
        same = None
        after = None
        if tick is not None:
            when = tick / 60
            same = digest_json([e for e in a['events'] if e['time'] <= when + 1.e-8]) == digest_json(
                [e for e in b['events'] if e['time'] <= when + 1.e-8])
            after = bool(db and db[0]['far_contact']['time'] <= when)
        contrasts.append(dict(index=protocol['indices'][i],
            control_returns=b['score']['learner'], candidate_returns=a['score']['learner'],
            control_first_answered=first_b, candidate_first_answered=first_a,
            first_different_command=tick, shared_exact_event_prefix=same,
            first_far_contact_precedes_divergence=after,
            real_incoming_fingerprints=dict(control=fingerprints[0], candidate=fingerprints[1]),
            exact_matched_first_offer=matched, first_offer_action_sequence_changed=first_actions_changed,
            same_incoming_first_offer_change=bool(first_a != first_b and same and after and matched)))
    observer = [r['forward_observer'] for r in rows]
    sensor_cpu = sum(r['camera_cpu_seconds'] + r['fit_cpu_seconds'] for r in observer)
    decisions = [d for r in observer for d in r['decisions']]
    windows = [d for d in decisions if d['prior'] is not None
        and d['prior'][4] < -.9 and -1.62 < d['prior'][1] < -.49 and d['prior'][2] > .77]
    search_starts = []
    for row in rows:
        by_tick = {d['tick']: d for d in row['forward_observer']['decisions']}
        search_starts.extend(by_tick[n['tick']] for n in row['searches'])
    delta = [r['candidate_returns'] - r['control_returns'] for r in contrasts]
    result = dict(schema='tt75_forward_only_comparison_v1',
        sources={str(p): _hash(p) for p in (candidate, control, plan)},
        report_source_sha256=_hash(Path(__file__)),
        assigned=len(protocol['practice']), completed=len(rows),
        candidate=metrics(rows), control=metrics(baseline),
        paired_game_deltas=delta, gains=sum(x > 0 for x in delta), losses=sum(x < 0 for x in delta),
        contrasts=contrasts, execution_segments=new.get('execution_segments'),
        control_execution_segments=old.get('execution_segments'),
        observer=dict(camera_calls=sum(r['camera_calls'] for r in observer),
            valid_stereo=sum(r['valid_stereo'] for r in observer),
            upgraded=sum(r['counts']['dense'] for r in observer),
            legacy=sum(r['counts']['legacy'] for r in observer), cpu_seconds=sensor_cpu,
            eligible_search_window_decisions=len(windows),
            upgraded_search_window_decisions=sum(d['forward_source']=='upgraded' for d in windows),
            actual_search_starts=len(search_starts),
            upgraded_actual_search_starts=sum(d['forward_source']=='upgraded' for d in search_starts),
            cpu_seconds_per_legal_offer=sensor_cpu / max(1, totals(rows)['actual_legal_offers'])),
        scope=protocol['scope'])
    if len(protocol['practice']) == 32:
        result['separately_assigned_blocks'] = [dict(name=name, assigned=stop-start,
            completed=len(rows[start:stop]), candidate=metrics(rows[start:stop]),
            control=metrics(baseline[start:stop]), paired_game_deltas=delta[start:stop])
            for name, start, stop in (('initial_screen8', 0, 8), ('confirmation24', 8, 32))]
        for block, start, stop in zip(result['separately_assigned_blocks'], (0, 8), (8, 32)):
            counts = {}
            for row in contrasts[start:stop]:
                if row['exact_matched_first_offer']:
                    key = f"{int(row['control_first_answered'])}_to_{int(row['candidate_first_answered'])}"
                    counts[key] = counts.get(key, 0)+1
            block['matched_first_offer_outcomes'] = counts
    _write(out, result)
    print({k: result[k] for k in ('completed', 'candidate', 'control', 'paired_game_deltas')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('control', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compare(args.candidate, args.control, args.plan, args.out)
