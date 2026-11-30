"""Independent read-only TT221 exposure, mechanism and no-rewind audit."""
from collections import Counter
from gzip import decompress
from hashlib import sha256
import json

import numpy as np

from . import tt221_local_boundary as t
from .tt4_transfer_trial import _hash, _write


def main():
    p = t.checked()
    body = t.DATA.read_bytes()
    a = json.loads(decompress(body))
    trace = a['rows']
    model = t.reconstruct(trace)
    branches = {k: Counter() for k in model}
    motor, velocity_err, normalized_lengths, notices = [], [], [], []
    both_root, received, same_actions, same_returns, actual_distinct = 0, 0, 0, 0, 0
    by_role = Counter()
    for i, row in enumerate(trace):
        assert row['card'] == p['practice'][i]['card']
        by_role[row['role']] += 1
        x, y = row['arms']['reward'], row['arms']['signed']
        assert t.paired_class(x, y)
        same_actions += x['actions'] == y['actions']
        same_returns += x['score']['learner'] == y['score']['learner']
        if x['admitted'] is not None:
            received += 1
            time = x['admitted']['tick'] * t.MP.DT
            # The bounded circular receipts may drop different ancient images
            # once different numbers of post-action images have arrived.
            past = [[(ts, p) for ts, p in z.get('optical_lesson', {}).get('stereo', []) if time - .17 <= ts <= time]
                    for z in (x, y)]
            if past[0] and past[1]:
                assert past[0] == past[1]
                both_root += 1
        if x['actions'] != y['actions']:
            first = t.obs.first_delta(x['actions'], y['actions'])
            expected = x['admitted'] is not None and first >= x['admitted']['tick']
            assert expected and x['admitted']['option'] != y['admitted']['option']
            actual_distinct += 1
            notices.append(dict(release=row['card']['id'], first_command=first,
                                options=[z['admitted']['option'] for z in (x, y)],
                                scores=[z['score']['learner'] for z in (x, y)]))
        for arm, z in row['arms'].items():
            b = branches[arm]
            b['all_photos'] += z['optical_photos']
            b['summed_returns'] += z['score']['learner']
            normalized_lengths.append(len(z['actions']))
            r = z['receipt']
            if r is None:
                continue
            e = z['placements']['delivered'][r['leg']]
            effect = r['departure']
            issued = r['issued_tape']
            assert len(issued) == r['issued'] and bool(e['near_landed']) == r['paid']
            b['eligible_notes'] += 1
            b['paid_and_answered'] += r['paid'] and r['answered']
            b['issued_control_clocks'] += len(issued)
            b['visible_negative_or_zero'] += not r['paid'] and r['observed'] is not None
            if issued:
                assert all(not u['safe'] for u in issued)
                assert all(np.allclose(u['actual'], z['actions'][u['tick']], rtol=0., atol=1.e-13) for u in issued)
                d = np.array([np.array(u['actual']) - u['baseline_same_state'] for u in issued])[:, :5]
                b['actual_issued_branches'] += 1
                motor.append(float(np.sqrt(np.mean(d ** 2))))
            if r['answered']:
                after = z['placements']['delivered'][r['leg']+1]
                assert after['near_bounce'] and after['far_contact'] and r['paid']
            if effect is None:
                b['unobserved'] += 1
                continue
            assert effect['available'] <= len(z['actions']) * t.MP.DT + 1.e-7
            b['effect_'+r['kind']] += 1
            if r['kind'] == 'observed deflection':
                q = e['near_contact']
                if not q:
                    b['false_deflection'] += 1
                else:
                    stop = next((a for a in z['events'] if a['kind'] == 'separation'
                                 and a.get('collider') == 'learner_racket' and a['time'] >= q['time']), None)
                    if stop:
                        velocity_err.append(float(np.linalg.norm(np.array(effect['outgoing']) - stop['velocity'])))
    result = dict(protocol=_hash(t.PLAN), practice_sha256=sha256(body).hexdigest(),
                  closed_pairs=len(trace), complete=a['complete'], actual_different_trajectories=actual_distinct,
                  exact_same_commands=same_actions, same_total_legal=same_returns,
                  admissions=received, matched_precommand_raw_optical_histories=both_root,
                  practice_roles=dict(by_role), branches={k: dict(b) for k,b in branches.items()},
                  controls=dict(min_clocks=min(normalized_lengths), max_clocks=max(normalized_lengths),
                                actual_residual_rms_min=float(min(motor)), actual_residual_rms_max=float(max(motor))),
                  vision=dict(native_departure_pairwise_audit=len(velocity_err),
                              median_mps=float(np.median(velocity_err)) if velocity_err else None),
                  genuine_differing_points=notices, practice_metrics=t.practice_metrics(trace, model),
                  online_preferences={k: b.state()['best'] for k, b in model.items()})
    _write(t.ROOT / 'practice-audit.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
