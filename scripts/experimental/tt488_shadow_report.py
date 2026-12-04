"""Actual return, retention, shadow cost and outcome grading; no policy update."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt488_shadow_course as study
from .tt4_transfer_trial import _read, _write, _hash
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes

ROOT = study.ROOT


def stats(points):
    outcomes = [v for p in points for v in rally_outcomes(p['events'])]
    first = next((r for r in outcomes), None)
    return dict(legal=sum(r['legal'] for r in outcomes), powered=sum(r['powered'] for r in outcomes),
        offers=len(outcomes), first=None if first is None else first['reward'],
        actual_points=len(points), near_planner_calls=sum(p.get('summary', {}).get('shadow_search_calls', 0) for p in points),
        expert_controls=sum(p.get('summary', {}).get('expert_actuated_controls', 0) for p in points))


def fingerprint(points):
    for p in points:
        for o in p['placements']['delivered']:
            if o['far_contact'] and o['near_bounce']:return arrival(p['events'], o)
    return None


def pair(a, b):
    def keyed(points):
        return {arrival(p['events'], o): r['legal'] for p in points
                for o, r in zip(p['placements']['delivered'], rally_outcomes(p['events']), strict=True)
                if o['far_contact'] and o['near_bounce']}
    x, y = keyed(a), keyed(b)
    common = x.keys() & y.keys()
    return dict(first_incoming_exact=fingerprint(a) is not None and fingerprint(a) == fingerprint(b),
        common_receipts=len(common), gained_identical_receipts=sum(not x[k] and y[k] for k in common),
        lost_identical_receipts=sum(x[k] and not y[k] for k in common))


def aggregate(rows):
    values = [r['legal'] for r in rows]
    first = sum(r['first'] is not None for r in rows)
    paid = sum(r['first'] == 1 for r in rows)
    offers = sum(r['offers'] for r in rows)
    return dict(starts=len(rows), legal=sum(values), powered=sum(r['powered'] for r in rows),
        median=float(np.median(values)), zero=values.count(0), at_least_five=sum(v >= 5 for v in values),
        maximum=max(values), first_paid=paid, first_opportunities=first,
        later_paid=sum(values)-paid, later_opportunities=offers-first,
        actual_points=sum(r['actual_points'] for r in rows), scores=values,
        near_planner_calls=sum(r['near_planner_calls'] for r in rows),
        expert_actuated_controls=sum(r['expert_controls'] for r in rows))


def runtime(points):
    controls = sum(len(d['actions']) for d in points)
    pupil = sum(d['summary']['pupil_cpu_s'] for d in points)
    return dict(native_controls=controls, pupil_cpu_s=pupil,
        pupil_ms_per_control=1000*pupil/controls,
        native_point_cpu_s=sum(d['summary']['cpu_s'] for d in points))


def main():
    p = _read(study.PLAN)
    result = dict(schema='tt488_actual_autonomous_shadow_learning_v1', protocol_sha256=_hash(study.PLAN),
        initial_checkpoint_sha256=_hash(ROOT/'bank-0.npz'), final_checkpoint_sha256=_hash(ROOT/'bank-3.npz'),
        training_blocks=[], fresh={}, retention={}, pairs={}, limitations=[
            'Unissued expert targets are not physical successes or reward labels.',
            'Fresh: new TT478 full win-carry streaks. Retention: original-court24 single points, not TT478 streaks.',
            'Final checkpoint fixed after third chronological block, not selected by exam score.'])
    for block in range(3):
        records = [_read(ROOT/f"train-{c['index']:02d}.json.gz") for c in p['practice'][block*8:(block+1)*8]]
        summaries = [d['summary'] for d in records]
        queries = [q for d in records for q in d['unissued_queries']]
        result['training_blocks'].append(dict(block=block+1, autonomous_legal=sum(r['legal'] for r in summaries),
            autonomous_powered=sum(r['powered'] for r in summaries), native_controls=sum(r['ticks'] for r in summaries),
            capped_windows=sum(r['censored'] for r in summaries), expert_actuated_controls=sum(r['expert_actuated_controls'] for r in summaries),
            unissued_labels=len(queries), query_step_cpu_s=sum(r['shadow_step_cpu_s'] for r in summaries),
            expert_engine_step_cpu_s=sum(r['shadow_total_cpu_s'] for r in summaries), native_point_cpu_s=sum(r['cpu_s'] for r in summaries),
            zero_residual_labels=sum(bool(np.max(np.abs(q['target_residual'])) < 1.e-9) for q in queries),
            source_update=_read(ROOT/f'update-{block+1}.json')))
    fresh = {r: [] for r in ('raw', 'initial', 'final')}
    fresh_pairs = []
    faults = {r: Counter() for r in fresh}
    for i, c in enumerate(p['assessment']):
        records = {r: _read(ROOT/f'fresh-{i:02d}-{r}.json.gz') for r in fresh}
        for role, d in records.items():
            if not d['complete']:raise ValueError('Do not report unfinished full streak as complete')
            study.streak.verify_stream(d, p, i)
            fresh[role].append(stats(d['points']))
            last = d['points'][-1]
            delivered = last['placements']['delivered']
            touched = bool(delivered and delivered[-1]['near_contact'])
            faults[role]['touched' if touched else 'untouched'] += 1
            faults[role][last['terminal'].get('reason', 'unknown')] += 1
        d = pair(records['initial']['points'], records['final']['points'])
        d.update(id=c['id'], before=records['initial']['returns'], after=records['final']['returns'])
        fresh_pairs.append(d)
    result['fresh'] = {r: aggregate(rows) for r, rows in fresh.items()}
    result['fresh_runtime'] = {role: runtime([
        _read(f) for f in sorted(ROOT.glob(f'fresh-point-*-{role}-*.json.gz'))]) for role in fresh}
    result['fresh_terminal_faults'] = {r: dict(v) for r, v in faults.items()}
    result['pairs']['fresh'] = fresh_pairs
    retention = {r: [] for r in ('raw', 'initial', 'final')}
    retained_pairs = []
    for v in p['retention']:
        a, b = (_read(Path(v['baselines'][r]['path'])) for r in ('raw', 'residual'))
        for r in ('raw', 'residual'):
            if _hash(Path(v['baselines'][r]['path'])) != v['baselines'][r]['sha256']:
                raise ValueError('Actual old retention baseline changed')
        c = _read(ROOT/f"retention-{v['index']:02d}-final.json.gz")
        for tag, d in zip(('raw', 'initial', 'final'), (a, b, c), strict=True):
            retention[tag].append(stats([d]))
        d = pair([b], [c]);d.update(id=v['card']['id'], before=stats([b])['legal'], after=c['summary']['legal'])
        retained_pairs.append(d)
    result['retention'] = {r: aggregate(rows) for r, rows in retention.items()}
    result['retention_final_runtime'] = runtime([
        _read(f) for f in sorted(ROOT.glob('retention-*-final.json.gz'))])
    result['pairs']['retention'] = retained_pairs
    for scope, pairs in result['pairs'].items():
        result[scope]['paired_change'] = dict(
            improved=sum(r['after'] > r['before'] for r in pairs),
            shortened=sum(r['after'] < r['before'] for r in pairs),
            tied=sum(r['after'] == r['before'] for r in pairs),
            strict_first_incoming_matches=sum(r['first_incoming_exact'] for r in pairs),
            actual_same_incoming_gains=sum(r['gained_identical_receipts'] for r in pairs),
            actual_same_incoming_losses=sum(r['lost_identical_receipts'] for r in pairs))
    if (ROOT/'validation-results.json').exists():result['separate_physical_validation'] = _read(ROOT/'validation-results.json')
    if (ROOT/'native-gain-witness.json').exists():result['selected_native_gain_verification'] = _read(ROOT/'native-gain-witness.json')
    clocks = {f.name: _read(f) for f in ROOT.glob('*-clock.json')}
    result['worker_clocks'] = clocks
    result['worker_cpu_s'] = sum(x['cpu_s'] for c in clocks.values() for x in c['segments'])
    result['worker_wall_s'] = sum(x['wall_s'] for c in clocks.values() for x in c['segments'])
    validation = result.get('separate_physical_validation', {}).get('rows', [])
    result['additional_validation_native_cpu_s'] = sum(r['patched']['cpu_s'] for r in validation)
    result['additional_validation_native_wall_s'] = sum(r['patched']['wall_s'] for r in validation)
    with np.load(ROOT/'bank-0.npz') as z:keys, targets = z['keys'].copy(), z['targets'].copy()
    with np.load(ROOT/'bank-3.npz') as z:
        result['old_labels_retained_bitwise'] = bool(np.array_equal(keys, z['keys'][:len(keys)]) and np.array_equal(targets, z['targets'][:len(targets)]))
    _write(ROOT/'results.json', result)
    print('fresh', result['fresh'])
    print('retention', result['retention'])


if __name__ == '__main__':main()
