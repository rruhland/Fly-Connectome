"""Grade actual frozen/direct and coached points; never changes a policy."""
from collections import Counter
from pathlib import Path

import numpy as np

from .tt480_transition_actor import ROOT, load
from .tt4_transfer_trial import _hash, _read, _write
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes


def grade(rows):
    s = [r['summary'] for r in rows]
    if not s:return None
    calls = sum(v.get('pupil_calls', 0) for v in s)
    decision = sum(v.get('pupil_cpu_s', 0.) or 0. for v in s)
    offered = sum(v['offers'] for v in s)
    openings = sum(v['opening'] is not None for v in s)
    first_paid = sum(v['opening'] == 1 for v in s)
    low = float(np.median([v['legal'] for v in s]))
    upper = float(np.median([np.inf if v['terminal']['kind'] == 'timeout' else v['legal'] for v in s]))
    return dict(points=len(s), legal=sum(v['legal'] for v in s),
        powered=sum(v['powered'] for v in s), median=float(np.median([v['legal'] for v in s])),
        maximum=max(v['legal'] for v in s), at_least_five=sum(v['legal'] >= 5 for v in s),
        zeros=sum(v['legal'] == 0 for v in s),
        legal_is_lower_bound=any(v['terminal']['kind'] == 'timeout' for v in s),
        median_range_given_censoring=[low, upper if np.isfinite(upper) else None],
        eligible_openings=sum(v['opening'] is not None for v in s),
        opening_pay=sum(v['opening'] == 1 for v in s),
        actual_deliveries=offered, later_opportunities=offered-openings,
        later_pay=sum(v['legal'] for v in s)-first_paid,
        terminal_counts=dict(Counter(v['terminal']['kind'] for v in s)),
        ticks=sum(v['ticks'] for v in s), cpu_s=sum(v['cpu_s'] for v in s),
        near_search_calls=sum(v.get('search_calls', v.get('near_effort', {}).get('search_calls', 0)) for v in s),
        mean_direct_decision_cpu_ms=1000*decision/calls if calls else None)


def compare(a, b):
    ra, rb = a['record'], b['record']
    def keyed(r):
        result = {}
        for offer, outcome in zip(r['placements']['delivered'], rally_outcomes(r['events']), strict=True):
            if offer['far_contact'] and offer['near_bounce']:
                result[arrival(r['events'], offer)] = outcome
        return result
    x, y = keyed(ra), keyed(rb)
    common = sorted(x.keys() & y.keys())
    delta = next((t for t, (u, v) in enumerate(zip(ra['actions'], rb['actions'])) if u != v), None)
    first = [next(iter(z), None) for z in (x, y)]
    return dict(legal_before=a['summary']['legal'], legal_after=b['summary']['legal'],
        exact_first_incoming=first[0] is not None and first[0] == first[1],
        first_actual_command_difference=delta,
        same_incoming_rescues=sum(not x[k]['legal'] and y[k]['legal'] for k in common),
        same_incoming_losses=sum(x[k]['legal'] and not y[k]['legal'] for k in common),
        common_actual_receipts=len(common),
        exact_action_tape=ra['actions'] == rb['actions'])


def main():
    p = _read(ROOT/'native.protocol.json')
    result = dict(schema='tt480_actual_native_learning_report_v1',
        initial_fit=_read(ROOT/'initial-fit.json'), native_protocol_sha256=_hash(ROOT/'native.protocol.json'),
        coaching=[], source=[], panels={}, complete=(ROOT/'exam-complete.json').exists(),
        warning='Source diagnostics and coached points are training/development. Only assigned fresh/retention are frozen native comparisons. TT463 is the sealed opponent; no TT478 transfer claim.')
    for f in sorted((ROOT/'practice').glob('*.json.gz')):
        d = _read(f)
        owner = d['record']['expert_owner']
        n = sum(all(owner[t:t+6]) for t in range(max(0, len(owner)-6)))
        result['coaching'].append(dict(file=str(f), id=d['id'], summary=d['summary'],
            actor_transition_labels=n, student_model_sha256=d['student_model_sha256']))
    for c in p['source_diagnostics']:
        cold, warm = ROOT/'source'/f"initial-{c['id']}.json.gz", ROOT/'exam'/f"source-final-{c['id']}.json.gz"
        if cold.exists():
            a = _read(cold)
            r = dict(id=c['id'], before=a['summary'])
            if warm.exists():
                b = _read(warm)
                r.update(after=b['summary'], comparison=compare(a, b))
            result['source'].append(r)
    for scope in ('fresh', 'retention'):
        by = {role: [] for role in ('direct', 'initial', 'final')}
        rows = []
        for c in p[scope]:
            paths = {r: ROOT/'exam'/f"{scope}-{c['id']}-{r}.json.gz" for r in by}
            if not all(f.exists() for f in paths.values()):continue
            tapes = {r: _read(f) for r, f in paths.items()}
            for r, d in tapes.items():by[r].append(d)
            rows.append(dict(id=c['id'], exposure=c['exposure'],
                initial_to_final=compare(tapes['initial'], tapes['final']),
                direct_to_final=compare(tapes['direct'], tapes['final'])))
        result['panels'][scope] = dict(metrics={k: grade(v) for k, v in by.items()}, rows=rows)
    if (ROOT/'block-1.npz').exists():
        initial, final = load(ROOT/'initial.npz'), load(ROOT/'block-1.npz')
        result['learning'] = dict(initial_actor_rows=initial['training_actor_rows'],
            final_actor_rows=final['training_actor_rows'], initial_inverse_rows=initial['training_inverse_rows'],
            final_inverse_rows=final['training_inverse_rows'],
            fixed_basis_exact=all(np.array_equal(initial[k][v], final[k][v])
                                 for k in ('actor', 'inverse') for v in ('center', 'scale', 'projection', 'offset')),
            actor_weight_change_norm=float(np.linalg.norm(final['actor']['coef']-initial['actor']['coef'])),
            inverse_weight_change_norm=float(np.linalg.norm(final['inverse']['coef']-initial['inverse']['coef'])))
    clocks = {}
    for f in ROOT.glob('*-worker-clock.json'):
        clocks[f.name] = _read(f)
    result['worker_clocks'] = clocks
    result['all_native_worker_cpu_s'] = sum(s['cpu_s'] for v in clocks.values() for s in v['segments'])
    result['all_native_worker_wall_s'] = sum(s['wall_s'] for v in clocks.values() for s in v['segments'])
    files = [f for scope in ('source', 'practice', 'exam') for f in (ROOT/scope).glob('*.json.gz')]
    result['actual_campaign_control_steps'] = sum(_read(f)['summary']['ticks'] for f in files)+_read(ROOT/'parity.json')['actual_control_ticks']
    if (ROOT/'gain-native-witness.json').exists():
        proof = _read(ROOT/'gain-native-witness.json')
        result['selected_gain_native_witness'] = dict(
            cpu_s=proof['cpu_seconds'], wall_s=proof['wall_seconds'],
            controls=sum(r['proof']['controls'] for r in proof['rows']),
            all_clear=all(r['proof']['clearance']['clear'] for r in proof['rows']),
            scores=[r['proof']['stats']['near'] for r in proof['rows']],
            independent_draw=False)
    _write(ROOT/'results.json', result)
    print('complete', result['complete'], 'source', [(r['id'], r['before']['legal'], r.get('after', {}).get('legal')) for r in result['source']])
    print({k: v['metrics'] for k, v in result['panels'].items()})


if __name__ == '__main__':main()
