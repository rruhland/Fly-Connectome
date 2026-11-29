"""Summarize complete paired forward-only optical games and paid costs."""
import argparse
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt75_report import totals
from .tt19_view_full_game import digest_json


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
            same_incoming_first_offer_change=bool(first_a != first_b and same and after)))
    observer = [r['forward_observer'] for r in rows]
    sensor_cpu = sum(r['camera_cpu_seconds'] + r['fit_cpu_seconds'] for r in observer)
    delta = [r['candidate_returns'] - r['control_returns'] for r in contrasts]
    result = dict(schema='tt75_forward_only_comparison_v1',
        sources={str(p): _hash(p) for p in (candidate, control, plan)},
        assigned=len(protocol['practice']), completed=len(rows),
        candidate=totals(rows), control=totals(baseline),
        paired_game_deltas=delta, gains=sum(x > 0 for x in delta), losses=sum(x < 0 for x in delta),
        contrasts=contrasts, execution_segments=new.get('execution_segments'),
        observer=dict(camera_calls=sum(r['camera_calls'] for r in observer),
            valid_stereo=sum(r['valid_stereo'] for r in observer),
            upgraded=sum(r['counts']['dense'] for r in observer),
            legacy=sum(r['counts']['legacy'] for r in observer), cpu_seconds=sensor_cpu,
            cpu_seconds_per_legal_offer=sensor_cpu / max(1, totals(rows)['actual_legal_offers'])),
        scope=protocol['scope'])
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
