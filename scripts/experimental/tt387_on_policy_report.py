"""Compare the closed-loop direct student with its on-policy data aggregate."""

from collections import Counter

import numpy as np

from . import tt387_on_policy_direct as d
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash, _read, _write


def score(r):
    return [r['score']['learner'], r['score']['opponent']]


def phase(r):
    candidate = r['tt386']
    if (candidate['candidate_rollouts'] or candidate['runtime_training_only_observer'] or
            r['planner'] or r['searches']):
        raise ValueError('Stock sidecar computation leaked into scored deployment')
    return {k: candidate[k] for k in ('controls', 'readouts', 'decisions_after_camera_cpu_s', 'nearest_distances')}


def pair(c, a, b):
    actual = [{o['leg']: o for o in r['placements']['delivered']} for r in (a, b)]
    native = [{o['leg']: o['tt381']['actual_arrival_sha256'] for o in r['tt278']} for r in (a, b)]
    paired = []
    for j, fingerprint in native[0].items():
        if fingerprint != native[1].get(j):
            continue
        items = [x[j] for x in actual]
        paired.append(dict(leg=j, arrival_sha256=fingerprint,
                           touched=[r['near_contact'] is not None for r in items],
                           paid=[bool(r['near_landed']) for r in items],
                           answered=[bool(r['near_landed'] and j+1 in offers)
                                     for r, offers in zip(items, actual, strict=True)]))
    return dict(id=c['id'], score=[score(a), score(b)], first_control_difference=first_diff(a, b),
                actual_matched_receipts=paired, direct_runtime=[phase(a), phase(b)],
                endings=[r['tt287']['physical_terminal'] for r in (a, b)])


def report():
    trained = _read(d.ROOT / 'dataset.json')
    base = d.direct.ROOT / 'mixed.json.gz'
    checkpoint = _read(d.PLAN)
    expected = checkpoint['reused_mixed']
    stock, after = (d.law.h.finished(v, len(expected)) for v in (base, d.HELD))
    if (stock['cards'] != after['cards'] or after['cards'] != d.law.seal()['full_active']['assessment'] or
            [v['id'] for v in after['cards']] != expected):
        raise ValueError('Physical scored comparison split changed')
    if (trained['policy_sha256'] != _hash(d.AGGREGATE) or
            any(r['tt386']['policy_sha256'] != trained['original_policy_sha256'] for r in stock['rows']) or
            any(r['tt386']['policy_sha256'] != trained['policy_sha256'] for r in after['rows'])):
        raise ValueError('Direct treatment/control did not use the prescribed datasets')
    rows = [pair(c, a, b) for c, a, b in zip(after['cards'], stock['rows'], after['rows'], strict=True)]
    scores = np.asarray([p['score'] for p in rows]); deltas = scores[:,1,0] - scores[:,0,0]
    outcomes = Counter()
    for p in rows:
        for r in p['actual_matched_receipts']:
            key = tuple(r['paid'])
            outcomes[{(True, True):'retained_paid', (False, False):'retained_miss',
                      (False, True):'new_legal', (True, False):'lost_legal'}[key]] += 1
            outcomes['new_answered'] += key == (False,True) and r['answered'][1]
    result = dict(protocol_sha256=_hash(d.PLAN), tape_sha256=[_hash(v) for v in (base,d.HELD)],
                  training=trained, own_and_far_totals=scores.sum(axis=0).tolist(),
                  own_medians=np.median(scores[:,:,0],axis=0).tolist(),
                  at_least_five=(scores[:,:,0]>=5).sum(axis=0).tolist(),
                  gains_losses_ties=[int(sum(deltas>0)),int(sum(deltas<0)),int(sum(deltas==0))],
                  delta_without_largest=int(deltas.sum() - deltas[np.argmax(np.abs(deltas))]),
                  exact_actual_receipt_outcomes=outcomes, rows=rows)
    _write(d.ROOT / 'results.json', result)
    print('TT387 direct → on-policy direct', result['own_and_far_totals'], result['own_medians'],
          result['exact_actual_receipt_outcomes'], flush=True)
    return result


if __name__ == '__main__':
    report()
